"""Training loop: split, metrics, loss rule, early stopping, logging, CLI.

All data is synthetic (tiny grids, small U, CPU). Where two runs or two code
paths are compared exactly, both run in this process on the CPU with the
same thread count, so equal inputs give equal bits.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from retrieval.encoders.base import EncoderOutput
from retrieval.encoders.dino import EncoderConfig
from retrieval.features.extract import cache_key
from retrieval.features.store import FeatureStore, FeatureWriter
from retrieval.heads import train as train_module
from retrieval.heads.banyan.model import BanyanConfig, BanyanHead
from retrieval.heads.flat import FlatConfig, FlatHead
from retrieval.heads.train import (
    BEST_CKPT,
    INIT_CKPT,
    METRICS,
    RUN_JSON,
    TrainConfig,
    build_head,
    epoch_permutation,
    gate_metrics,
    grad_norms,
    heldout_split,
    load_rows,
    main,
    mse_over,
    parse_args,
    per_position_mean_floor,
    prereg_record,
    reconstruction_loss,
    train,
)

# Keys that hold wall-clock measurements; everything else is deterministic.
TIMING_KEYS = {"imgs_per_s", "seconds"}


# --- helpers ----------------------------------------------------------------


def _leaves(n: int, grid: int, dim: int, seed: int = 0) -> torch.Tensor:
    """(n, grid, grid, dim) fp16, as held by the trainer."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, grid, grid, dim, generator=g).half()


class Output(NamedTuple):
    root: torch.Tensor
    leaves: torch.Tensor


class _Encoder(nn.Module):
    def __init__(self, cells: int, dim: int) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(cells, dim))
        self.bias = nn.Parameter(torch.zeros(dim))


class _Decoder(nn.Module):
    def __init__(self, cells: int, dim: int) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(cells, dim))
        self.bias = nn.Parameter(torch.zeros(cells, dim))


class StubHead(nn.Module):
    """A flat-style head (children `encoder`, `decoder`) that is not a
    BanyanHead. It records every batch it sees in training mode."""

    def __init__(self, grid: int, dim: int) -> None:
        super().__init__()
        self.grid, self.dim = grid, dim
        self.encoder = _Encoder(grid * grid, dim)
        self.decoder = _Decoder(grid * grid, dim)
        self.seen: list[torch.Tensor] = []

    def forward(self, patches: torch.Tensor) -> Output:
        if self.training:
            self.seen.append(patches)
        n = patches.shape[0]
        flat = patches.reshape(n, self.grid * self.grid, self.dim)
        root = (flat * torch.sigmoid(self.encoder.gate)).mean(1) + self.encoder.bias
        leaves = root[:, None, :] * torch.sigmoid(self.decoder.gate) + self.decoder.bias
        return Output(root, leaves.reshape(patches.shape))


class BlindHead(nn.Module):
    """Outputs one learned leaf grid for every image: it ignores the input."""

    def __init__(self, grid: int, dim: int) -> None:
        super().__init__()
        self.decoder = _Decoder(grid * grid, dim)
        self.grid, self.dim = grid, dim

    def forward(self, patches: torch.Tensor) -> Output:
        leaves = self.decoder.bias.reshape(1, self.grid, self.grid, self.dim)
        leaves = leaves.expand(patches.shape[0], -1, -1, -1)
        return Output(leaves.mean((1, 2)), leaves)


class ZeroHead(nn.Module):
    """Decodes every image to zeros; has one parameter so .eval() is used."""

    def __init__(self) -> None:
        super().__init__()
        self.decoder = nn.Linear(1, 1)

    def forward(self, patches: torch.Tensor) -> Output:
        return Output(patches[:, 0, 0], torch.zeros_like(patches))


def _config(**kwargs: Any) -> TrainConfig:
    base: dict[str, Any] = {
        "lr": 0.05,
        "seed": 0,
        "batch_size": 2,
        "eval_every": 4,
        "patience": 100,
        "lr_decay_step": None,
        "max_steps": 8,
        "log_every": 1,
        "diag_images": 2,
        "eval_batch_size": 3,
    }
    base.update(kwargs)
    return TrainConfig(**base)


def _records(out: Path, kind: str) -> list[dict[str, Any]]:
    lines = (out / METRICS).read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["kind"] == kind]


def _same_state(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# --- heldout_split ----------------------------------------------------------


def test_heldout_split_hand_checked() -> None:
    # Interleaved classes: positions of class 7 are 0, 2, 4; class 3: 1, 3, 5, 6.
    labels = np.array([7, 3, 7, 3, 7, 3, 3], dtype=np.int64)
    fit, val = heldout_split(labels, per_class=1, seed=5)

    # Same draws in the documented order: ascending class (3, then 7).
    rng = np.random.default_rng(5)
    want_val = sorted(
        [int(rng.choice([1, 3, 5, 6], 1)[0]), int(rng.choice([0, 2, 4], 1)[0])]
    )
    assert val.tolist() == want_val
    assert fit.tolist() == sorted(set(range(7)) - set(want_val))
    assert fit.dtype == val.dtype == np.int64
    assert sorted(labels[val].tolist()) == [3, 7]


def test_heldout_split_stratified_disjoint_covering() -> None:
    labels = np.repeat(np.arange(1, 11), np.arange(5, 15)).astype(np.int64)
    np.random.default_rng(0).shuffle(labels)
    fit, val = heldout_split(labels, per_class=3, seed=0)

    assert np.intersect1d(fit, val).size == 0
    np.testing.assert_array_equal(
        np.sort(np.concatenate([fit, val])), np.arange(labels.size)
    )
    assert np.all(np.diff(fit) > 0) and np.all(np.diff(val) > 0)
    classes, counts = np.unique(labels[val], return_counts=True)
    np.testing.assert_array_equal(classes, np.arange(1, 11))
    assert np.all(counts == 3)


def test_heldout_split_deterministic_in_seed() -> None:
    labels = np.repeat(np.arange(1, 21), 30).astype(np.int64)
    a = heldout_split(labels, 6, seed=0)
    b = heldout_split(labels, 6, seed=0)
    c = heldout_split(labels, 6, seed=1)
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.array_equal(a[1], c[1])


@pytest.mark.parametrize(
    "labels, per_class, match",
    [
        ([1, 1, 2, 2, 2], 2, r"<= 2 images.*\[1\]"),
        ([1, 1, 2, 2, 2], 0, "per_class must be >= 1"),
        ([], 1, "not empty"),
    ],
)
def test_heldout_split_rejects(labels: list[int], per_class: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        heldout_split(np.array(labels, dtype=np.int64), per_class, seed=0)


# --- epoch_permutation ------------------------------------------------------


def test_epoch_permutation_is_private_and_deterministic() -> None:
    torch.manual_seed(1)
    a = epoch_permutation(50, seed=3, epoch=2)
    after = torch.rand(1)
    torch.manual_seed(99)
    b = epoch_permutation(50, seed=3, epoch=2)

    assert torch.equal(a, b)  # independent of the global RNG
    torch.manual_seed(1)
    torch.rand(0)
    assert torch.equal(torch.rand(1), after)  # global RNG not consumed
    assert sorted(a.tolist()) == list(range(50))
    assert not torch.equal(a, epoch_permutation(50, seed=3, epoch=3))
    # (seed, epoch) pairs do not collide like seed + epoch would.
    assert not torch.equal(
        epoch_permutation(50, seed=0, epoch=1), epoch_permutation(50, seed=1, epoch=0)
    )


# --- metrics ----------------------------------------------------------------


def test_per_position_mean_floor_hand_computed() -> None:
    # Position (0, 0): fit 0, 2 -> mean 1; val 1, 3 -> errors 0, 4.
    # Position (0, 1): fit 4, 4 -> mean 4; val 4, 6 -> errors 0, 4.
    # Total 8 over 4 elements = 2.0.
    fit = torch.tensor([[[[0.0], [4.0]]], [[[2.0], [4.0]]]]).half()  # (2, 1, 2, 1)
    val = torch.tensor([[[[1.0], [4.0]]], [[[3.0], [6.0]]]]).half()
    # Grids must be square for heads, but the floor does not care.
    assert per_position_mean_floor(fit, val) == 2.0
    assert per_position_mean_floor(fit, val, batch_size=1) == 2.0


def test_per_position_mean_floor_is_per_position() -> None:
    # A global mean would give a nonzero error here; the per-position mean is exact.
    fit = torch.tensor([[[[0.0], [10.0]]]])
    assert per_position_mean_floor(fit, fit.clone()) == 0.0


def test_mse_over_hand_computed_with_unequal_batches() -> None:
    # Images 1, 2, 3 (G=1, U=1), decoded as 0: mean square = 14 / 3.
    # Batches of 2 then 1: a mean of batch means would give (2.5 + 9) / 2.
    leaves = torch.tensor([1.0, 2.0, 3.0]).reshape(3, 1, 1, 1).half()
    head = ZeroHead()
    head.train()
    # Batch means are float32, so compare at float32 precision.
    assert mse_over(head, leaves, batch_size=2) == pytest.approx(14 / 3, rel=1e-6)
    assert mse_over(head, leaves, batch_size=3) == pytest.approx(14 / 3, rel=1e-6)
    assert head.training  # mode restored


def test_mse_over_equals_full_mean_for_banyan() -> None:
    head = BanyanHead(BanyanConfig(dim=4, seed=2))
    leaves = _leaves(7, 3, 4)
    with torch.no_grad():
        full = F.mse_loss(head(leaves.float()).leaves, leaves.float()).item()
    for batch_size in (1, 3, 7, 50):
        assert mse_over(head, leaves, batch_size) == pytest.approx(full, rel=1e-6)


def test_grad_norms_hand_checked() -> None:
    head = StubHead(grid=2, dim=3)
    head.encoder.gate.grad = torch.ones(4, 3)  # 12 ones -> sqrt(12)
    head.encoder.bias.grad = torch.full((3,), 2.0)  # 3 x 4 -> total 24
    # Decoder has no gradients -> 0.0.
    assert grad_norms(head) == {
        "grad_norm/encoder": pytest.approx(24**0.5),
        "grad_norm/decoder": 0.0,
    }


def test_grad_norms_banyan_keys_and_values() -> None:
    head = BanyanHead(BanyanConfig(dim=4))
    x = _leaves(2, 3, 4).float()
    F.mse_loss(head(x).leaves, x).backward()
    norms = grad_norms(head)
    assert set(norms) == {"grad_norm/compose", "grad_norm/decompose"}
    want = torch.cat([p.grad.flatten() for p in head.compose.parameters()]).norm()
    assert norms["grad_norm/compose"] == pytest.approx(float(want), rel=1e-6)


def test_gate_metrics_hand_checked_banyan() -> None:
    head = BanyanHead(BanyanConfig(dim=4))
    with torch.no_grad():
        head.compose.comp_l.fill_(0.0)  # sigmoid 0.5 everywhere
        head.compose.comp_r.copy_(torch.tensor([20.0, -20.0, 0.0, 0.0]))
        head.compose.cb.copy_(torch.tensor([3.0, 4.0, 0.0, 0.0]))
    m = gate_metrics(head)

    gates = [
        "compose.comp_l",
        "compose.comp_r",
        "decompose.decomp_l",
        "decompose.decomp_r",
    ]
    biases = ["compose.cb", "decompose.lb", "decompose.rb"]
    assert set(m) == {
        f"gate/{g}/{s}" for g in gates for s in ("mean", "std", "sat_frac")
    } | {f"bias/{b}/norm" for b in biases}
    assert m["gate/compose.comp_l/mean"] == 0.5
    assert m["gate/compose.comp_l/std"] == 0.0
    assert m["gate/compose.comp_l/sat_frac"] == 0.0
    # sigmoid ~ [1, 0, 0.5, 0.5]: mean 0.5, two of four saturated,
    # unbiased std = sqrt((0.25 + 0.25 + 0 + 0) / 3) = sqrt(1 / 6).
    assert m["gate/compose.comp_r/mean"] == pytest.approx(0.5)
    assert m["gate/compose.comp_r/sat_frac"] == 0.5
    assert m["gate/compose.comp_r/std"] == pytest.approx((1 / 6) ** 0.5)
    assert m["bias/compose.cb/norm"] == 5.0
    assert m["bias/decompose.lb/norm"] == 0.0


def test_gate_metrics_flat_style_names() -> None:
    m = gate_metrics(StubHead(grid=2, dim=3))
    assert set(m) == {
        f"gate/{p}.gate/{s}"
        for p in ("encoder", "decoder")
        for s in ("mean", "std", "sat_frac")
    } | {"bias/encoder.bias/norm", "bias/decoder.bias/norm"}
    assert m["gate/decoder.gate/mean"] == 0.5


# --- loss rule --------------------------------------------------------------


def test_reconstruction_loss_rejects_model_targets_and_fp16() -> None:
    decoded = torch.zeros(1, 2, 2, 3, requires_grad=True)
    with pytest.raises(ValueError, match="frozen leaves"):
        reconstruction_loss(decoded, decoded * 2)
    with pytest.raises(ValueError, match="float32"):
        reconstruction_loss(decoded, torch.zeros(1, 2, 2, 3).half())


def test_train_target_is_the_frozen_cached_batch(tmp_path: Path, monkeypatch) -> None:
    # Spy on every MSE computed with gradients on: that is the training loss.
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    real = F.mse_loss

    def spy(
        input: torch.Tensor, target: torch.Tensor, *args: Any, **kw: Any
    ) -> torch.Tensor:
        if torch.is_grad_enabled():
            calls.append((input, target))
        return real(input, target, *args, **kw)

    monkeypatch.setattr(train_module.F, "mse_loss", spy)
    fit, val = _leaves(5, 2, 3, seed=1), _leaves(2, 2, 3, seed=2)
    head = StubHead(grid=2, dim=3)
    config = _config(batch_size=2, max_steps=6)
    train(head, fit, val, config, tmp_path)

    # Expected batches: epoch 0 rows [0:2], [2:4], [4:5]; epoch 1 the same.
    expected = []
    for epoch in range(2):
        order = epoch_permutation(5, config.seed, epoch)
        expected += [order[i : i + 2] for i in range(0, 5, 2)]
    assert len(calls) == len(head.seen) == config.max_steps
    for (decoded, target), seen, rows in zip(calls, head.seen, expected, strict=True):
        assert decoded.grad_fn is not None  # the head's output
        assert target.grad_fn is None and not target.requires_grad
        assert target.dtype == torch.float32
        assert torch.equal(target, seen)  # the head's own input
        assert torch.equal(target, fit[rows].float())  # bitwise the cached leaves


def test_grad_norms_are_read_between_backward_and_step(
    tmp_path: Path, monkeypatch
) -> None:
    # Adam does not change .grad, so the values alone cannot show the order;
    # record the calls instead. Every log step must read the gradient norms
    # after the backward pass and before the optimiser step.
    events: list[str] = []
    real_norms, real_step = train_module.grad_norms, torch.optim.Adam.step
    real_backward = torch.Tensor.backward

    def norms(head: nn.Module) -> dict[str, float]:
        events.append("norms")
        return real_norms(head)

    def step(self: torch.optim.Adam, *args: Any, **kw: Any) -> Any:
        events.append("step")
        return real_step(self, *args, **kw)

    def backward(self: torch.Tensor, *args: Any, **kw: Any) -> None:
        events.append("backward")
        real_backward(self, *args, **kw)

    monkeypatch.setattr(train_module, "grad_norms", norms)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    monkeypatch.setattr(torch.Tensor, "backward", backward)
    config = _config(max_steps=4, log_every=2, eval_every=100)
    train(StubHead(2, 3), _leaves(4, 2, 3), _leaves(2, 2, 3), config, tmp_path)

    per_step = ["backward", "step"]
    logged = ["backward", "norms", "step"]
    assert events == per_step + logged + per_step + logged


def test_train_loss_and_grad_norms_match_independent_step(tmp_path: Path) -> None:
    fit, val = _leaves(4, 3, 4, seed=1), _leaves(2, 3, 4, seed=2)
    config = _config(seed=7, max_steps=1, eval_every=1)
    train(BanyanHead(BanyanConfig(dim=4, seed=7)), fit, val, config, tmp_path)
    record = _records(tmp_path, "train")[0]

    head = BanyanHead(BanyanConfig(dim=4, seed=7))
    x = fit[epoch_permutation(4, 7, 0)[:2]].float()
    loss = F.mse_loss(head(x).leaves, x)
    loss.backward()
    want = grad_norms(head)

    assert record["step"] == 1
    assert record["loss"] == pytest.approx(loss.item(), rel=1e-6)
    for key, value in want.items():
        assert record[key] == pytest.approx(value, rel=1e-6)
    assert record["lr"] == config.lr


# --- training runs ----------------------------------------------------------


def test_smoke_single_image_tiny_grid(tmp_path: Path) -> None:
    # One image, G=4, U=8, ~50 steps at a high lr. Validation is the same
    # image (this is an overfitting smoke test, not a held-out measurement).
    image = _leaves(1, 4, 8, seed=3)
    head = BanyanHead(BanyanConfig(dim=8, seed=0))
    config = _config(lr=0.1, batch_size=1, max_steps=48, eval_every=8, log_every=1)
    summary = train(head, image, image.clone(), config, tmp_path)

    losses = [r["loss"] for r in _records(tmp_path, "train")]
    assert len(losses) == 48
    assert losses[-1] < 0.9 * losses[0]
    assert summary["best_val_mse"] < summary["untrained_val_mse"]
    assert summary["steps_run"] == 48 and summary["stop_reason"] == "max_steps"
    assert summary["final_val_mse"] == summary["best_val_mse"]

    init = torch.load(tmp_path / INIT_CKPT, weights_only=True)
    best = torch.load(tmp_path / BEST_CKPT, weights_only=True)
    assert set(init) == set(best) == {"state_dict", "step", "val_mse", "config"}
    assert init["step"] == 0 and best["step"] == summary["best_step"] > 0
    assert best["val_mse"] == summary["best_val_mse"]
    assert init["config"]["lr"] == 0.1
    untrained = BanyanHead(BanyanConfig(dim=8, seed=0)).state_dict()
    assert _same_state(init["state_dict"], untrained)
    assert _same_state(best["state_dict"], head.state_dict())
    assert not (tmp_path / (BEST_CKPT + ".tmp")).exists()

    vals = _records(tmp_path, "val")
    assert [r["step"] for r in vals] == [0, 8, 16, 24, 32, 40, 48]
    assert vals[0]["floor_val_mse"] == summary["floor_val_mse"] == 0.0
    for record in vals:
        assert {
            "level_mse/L0",
            "level_mse/L3",
            "up_norm/L3",
            "dedup_rate/overall",
        } <= set(record)
    # level_mse/L0 on the diagnostic images is the val MSE here (same image).
    assert vals[-1]["level_mse/L0"] == pytest.approx(vals[-1]["val_mse"], rel=1e-5)


def test_early_stop_after_exactly_patience_evaluations(tmp_path: Path) -> None:
    head = BanyanHead(BanyanConfig(dim=4))
    init = {k: v.clone() for k, v in head.state_dict().items()}
    config = _config(lr=0.0, eval_every=2, patience=3, max_steps=1000)
    summary = train(head, _leaves(4, 3, 4), _leaves(2, 3, 4, seed=5), config, tmp_path)

    vals = _records(tmp_path, "val")
    assert [r["step"] for r in vals] == [0, 2, 4, 6]
    assert [r["evals_since_best"] for r in vals] == [0, 1, 2, 3]
    assert summary["steps_run"] == 6 and summary["stop_reason"] == "patience"
    assert summary["best_step"] == 0
    assert _same_state(head.state_dict(), init)


def test_min_delta_counts_small_improvements_as_none(tmp_path: Path) -> None:
    # With a huge min_delta no improvement counts, even though lr > 0 helps.
    config = _config(lr=0.05, eval_every=1, patience=2, min_delta=1e9, max_steps=100)
    summary = train(
        StubHead(2, 3), _leaves(4, 2, 3), _leaves(2, 2, 3), config, tmp_path
    )
    assert summary["steps_run"] == 2 and summary["best_step"] == 0


def test_best_state_is_restored(tmp_path: Path) -> None:
    # Fit leaves are all +1 and val leaves all -1; the blind head starts at 0.
    # Training moves it toward +1, so val MSE only gets worse: the best state
    # is the initial one, and it must be what the head holds at the end.
    fit = torch.ones(3, 2, 2, 2).half()
    val = -torch.ones(2, 2, 2, 2).half()
    head = BlindHead(2, 2)
    config = _config(lr=0.1, eval_every=1, max_steps=10)
    summary = train(head, fit, val, config, tmp_path)

    assert summary["stop_reason"] == "max_steps" and summary["steps_run"] == 10
    assert summary["best_step"] == 0
    assert summary["untrained_val_mse"] == 1.0
    assert summary["final_val_mse"] == summary["best_val_mse"] == 1.0
    assert _records(tmp_path, "val")[-1]["val_mse"] > 1.0
    assert torch.equal(head.decoder.bias, torch.zeros(4, 2))


def test_lr_decays_exactly_once_at_the_given_step(tmp_path: Path) -> None:
    config = _config(lr=1.0, lr_decay_step=3, lr_decay_factor=0.5, max_steps=6)
    train(StubHead(2, 3), _leaves(4, 2, 3), _leaves(2, 2, 3), config, tmp_path / "a")
    lrs = [r["lr"] for r in _records(tmp_path / "a", "train")]
    assert lrs == [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]

    config = _config(lr=1.0, lr_decay_step=None, max_steps=6)
    train(StubHead(2, 3), _leaves(4, 2, 3), _leaves(2, 2, 3), config, tmp_path / "b")
    assert [r["lr"] for r in _records(tmp_path / "b", "train")] == [1.0] * 6


def _strip_timing(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k not in TIMING_KEYS} for r in records]


def test_same_seed_gives_identical_metrics(tmp_path: Path) -> None:
    fit, val = _leaves(5, 3, 4, seed=1), _leaves(3, 3, 4, seed=2)
    summaries, logs = [], []
    for name, seed in (("a", 4), ("b", 4), ("c", 5)):
        config = _config(seed=seed, max_steps=10, eval_every=5)
        head = BanyanHead(BanyanConfig(dim=4, seed=seed))
        summary = train(head, fit, val, config, tmp_path / name)
        summaries.append({k: v for k, v in summary.items() if k not in TIMING_KEYS})
        lines = (tmp_path / name / METRICS).read_text().splitlines()
        logs.append(_strip_timing([json.loads(line) for line in lines]))

    assert logs[0] == logs[1]
    assert summaries[0] == summaries[1]
    assert logs[0] != logs[2]


def test_generic_head_trains_without_banyan_metrics(tmp_path: Path) -> None:
    # Validation reuses fit images so that fitting must also lower val MSE.
    head = StubHead(grid=3, dim=4)
    fit = _leaves(6, 3, 4)
    config = _config(lr=0.05, max_steps=40, eval_every=10, log_every=10)
    summary = train(head, fit, fit[:3].clone(), config, tmp_path)

    train_records = _records(tmp_path, "train")
    assert {"grad_norm/encoder", "grad_norm/decoder", "gate/encoder.gate/mean"} <= set(
        train_records[0]
    )
    assert train_records[-1]["loss"] < train_records[0]["loss"]
    for record in _records(tmp_path, "val"):
        assert not any(
            key.startswith(("level_mse", "up_norm", "dedup")) for key in record
        )
    assert summary["best_val_mse"] < summary["untrained_val_mse"]


def test_train_refuses_existing_metrics(tmp_path: Path) -> None:
    (tmp_path / METRICS).write_text("")
    with pytest.raises(FileExistsError):
        train(StubHead(2, 3), _leaves(2, 2, 3), _leaves(1, 2, 3), _config(), tmp_path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": -1.0},
        {"seed": -1},
        {"batch_size": 0},
        {"patience": 0},
        {"lr_decay_step": 0},
        {"lr_decay_factor": 0.0},
        {"min_delta": -0.1},
    ],
)
def test_train_config_rejects(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _config(**kwargs)


# --- command line -----------------------------------------------------------

# Train classes 1-3 with 4 images each and eval classes 101-102 with 3 images
# each, interleaved, so eval rows are not a contiguous block.
LABELS = np.array(
    [1, 101, 2, 3, 102, 1, 2, 101, 3, 1, 102, 2, 3, 101, 1, 2, 102, 3], dtype=np.int64
)
GRID, DIM = 3, 4
CACHE = "cache"


def _fake_data_root(root: Path) -> Path:
    """CUB metadata files (no images) and a matching cache with the real key."""
    cub = root / "cub" / "CUB_200_2011"
    cub.mkdir(parents=True)
    ids = np.arange(1, len(LABELS) + 1, dtype=np.int64)
    (cub / "images.txt").write_text("".join(f"{i} img{i}.jpg\n" for i in ids))
    (cub / "image_class_labels.txt").write_text(
        "".join(f"{i} {c}\n" for i, c in zip(ids, LABELS, strict=True))
    )
    g = torch.Generator().manual_seed(0)
    n = len(LABELS)
    writer = FeatureWriter(
        root / CACHE, cache_key(EncoderConfig(source="final_norm", layer=None)), ids
    )
    writer.append(
        EncoderOutput(
            torch.randn(n, DIM, generator=g),
            torch.randn(n, GRID, GRID, DIM, generator=g),
        )
    )
    writer.close()
    return root


def _prereg(root: Path) -> Path:
    path = root / "prereg.md"
    path.write_text("pre-registration B (test)\n")
    return path


def _argv(root: Path, out: str, *extra: str) -> list[str]:
    return [
        "--head", "banyan", "--lr", "0.05", "--seed", "1",
        "--out", str(root / out), "--data-root", str(root),
        "--cache", str(root / CACHE), "--prereg", str(_prereg(root)),
        "--val-per-class", "1", "--batch-size", "2", "--eval-every", "2",
        "--log-every", "1", "--max-steps", "4", "--diag-images", "2",
        *extra,
    ]  # fmt: skip


def test_parse_args_defaults_and_rejects(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RETRIEVAL_DATA_ROOT", str(tmp_path))
    base = [
        "--head",
        "banyan",
        "--lr",
        "1e-2",
        "--seed",
        "0",
        "--out",
        "x",
        "--prereg",
        "p",
    ]
    run, config = parse_args(base)
    assert run.cache == tmp_path / "features" / "cub-dinov3-vits16-final_norm-256"
    assert (run.val_per_class, run.split_seed) == (6, 0)
    assert config == TrainConfig(lr=1e-2, seed=0)  # every other field at its default
    assert parse_args([*base, "--lr-decay-step", "0"])[1].lr_decay_step is None

    run, _ = parse_args(
        ["--head", "flat", "--lr", "1", "--seed", "0", "--out", "x", "--prereg", "p",
         "--flat-gate-init", "-0.2", "0.2"]
    )  # fmt: skip
    assert run.flat_gate_init == (-0.2, 0.2)

    for bad in (
        base[:-2],  # no --prereg
        [*base, "--batch-size", "0"],
        [*base, "--flat-gate-init", "0", "1"],  # banyan head
        ["--head", "flat", *base[2:]],  # flat without a gate init
    ):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_prereg_record_looks_for_the_hash(tmp_path: Path, monkeypatch) -> None:
    path = _prereg(tmp_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(train_module, "commit_messages", lambda: "chore: unrelated\n")
    assert prereg_record(path) == {
        "path": str(path),
        "sha256": digest,
        "registered": False,
    }
    monkeypatch.setattr(
        train_module,
        "commit_messages",
        lambda: f"chore: fix prereg B\n\nsha256 {digest}\n",
    )
    assert prereg_record(path)["registered"] is True


def test_commit_messages_reads_this_repository() -> None:
    assert isinstance(train_module.commit_messages(), str)


def test_main_refuses_unregistered_prereg(tmp_path: Path, monkeypatch) -> None:
    root = _fake_data_root(tmp_path)
    monkeypatch.setattr(train_module, "commit_messages", lambda: "")
    with pytest.raises(SystemExit, match="not in any commit message"):
        main(_argv(root, "run"))
    assert not (root / "run").exists()


def test_main_refuses_existing_run(tmp_path: Path) -> None:
    root = _fake_data_root(tmp_path)
    (root / "run").mkdir()
    (root / "run" / RUN_JSON).write_text("{}")
    with pytest.raises(FileExistsError):
        main(_argv(root, "run", "--allow-unregistered"))


@pytest.mark.parametrize("head", ["banyan", "flat"])
def test_main_end_to_end_reads_only_train_rows(
    tmp_path: Path, monkeypatch, head: str
) -> None:
    root = _fake_data_root(tmp_path)
    read_rows: list[int] = []
    real_read = FeatureStore.read

    def spy(self: FeatureStore, rows: np.ndarray) -> EncoderOutput:
        read_rows.extend(rows.tolist())
        return real_read(self, rows)

    monkeypatch.setattr(FeatureStore, "read", spy)
    monkeypatch.setattr(train_module, "commit_messages", lambda: "")
    argv = _argv(root, "run", "--allow-unregistered")
    if head == "flat":
        argv[argv.index("banyan")] = "flat"
        argv += ["--flat-gate-init", "-0.2", "0.2"]
    log = main(argv)

    train_rows = np.flatnonzero(LABELS <= 100)
    assert sorted(read_rows) == train_rows.tolist()  # every train row once, no eval row
    saved = json.loads((root / "run" / RUN_JSON).read_text())
    assert saved == json.loads(json.dumps(log))
    assert saved["prereg"]["registered"] is False
    assert saved["config"]["run"]["allow_unregistered"] is True
    assert saved["config"]["train"]["lr"] == 0.05
    split = saved["split"]
    assert (split["train_rows"], split["fit_images"], split["val_images"]) == (12, 9, 3)
    val_ids = np.array(split["val_image_ids"])
    # One validation image per train class; ids are CUB ids (row + 1).
    assert sorted(LABELS[val_ids - 1].tolist()) == [1, 2, 3]
    assert (
        split["val_image_ids_sha256"]
        == hashlib.sha256(val_ids.astype(np.int64).tobytes()).hexdigest()
    )
    assert saved["cache_manifest"]["grid"] == GRID
    params = 7 * DIM if head == "banyan" else 3 * GRID * GRID * DIM + DIM
    assert saved["head"] == {"name": head, "params": params}
    assert saved["config"]["run"]["flat_gate_init"] == (
        [-0.2, 0.2] if head == "flat" else None
    )
    # The last train row (17) is a fit row here, so a max over the val rows
    # alone would be smaller.
    assert train_rows.max() + 1 not in val_ids
    assert split["max_row_read"] == int(train_rows.max()) == 17
    assert saved["summary"]["steps_run"] == 4
    for name in saved["files"]:
        assert (root / "run" / name).exists()
    torch.load(root / "run" / BEST_CKPT, weights_only=True)


def test_load_rows_refuses_rows_outside_train_classes(tmp_path: Path) -> None:
    root = _fake_data_root(tmp_path)
    key = cache_key(EncoderConfig(source="final_norm", layer=None))
    store = FeatureStore(root / CACHE, key, np.arange(1, len(LABELS) + 1))
    train_rows = np.flatnonzero(LABELS <= 100)

    leaves = load_rows(store, train_rows[[0, 3, 5]], train_rows, chunk_size=2)
    assert leaves.dtype == torch.float16 and leaves.shape == (3, GRID, GRID, DIM)
    assert torch.equal(leaves.float(), store.read(train_rows[[0, 3, 5]]).patches)
    with pytest.raises(ValueError, match="outside the train classes"):
        load_rows(store, np.array([0, 1], dtype=np.int64), train_rows)


def test_build_head_banyan() -> None:
    head = build_head("banyan", grid=4, dim=6, seed=3, flat_gate_init=None)
    assert isinstance(head, BanyanHead)
    assert head.config == BanyanConfig(dim=6, k=2, seed=3)


def test_build_head_flat() -> None:
    # G != U, so swapping grid and dim changes the parameter shapes. The gate
    # range is unusual (all negative), so no default range can satisfy it.
    grid, dim = 3, 5
    head = build_head("flat", grid=grid, dim=dim, seed=2, flat_gate_init=(-0.7, -0.4))
    assert isinstance(head, FlatHead)
    assert head.config == FlatConfig(grid=grid, dim=dim, gate_init=(-0.7, -0.4), seed=2)
    assert sum(p.numel() for p in head.parameters()) == 3 * grid * grid * dim + dim
    assert head.encoder.gate.shape == head.decoder.gate.shape == (grid * grid, dim)
    for gate in (head.encoder.gate, head.decoder.gate):
        assert gate.min() >= -0.7 and gate.max() <= -0.4
    with pytest.raises(ValueError, match="flat_gate_init"):
        build_head("flat", grid=grid, dim=dim, seed=2, flat_gate_init=None)


def test_train_runs_a_real_flat_head(tmp_path: Path) -> None:
    head = build_head("flat", grid=3, dim=4, seed=0, flat_gate_init=(-0.2, 0.2))
    fit = _leaves(6, 3, 4)
    config = _config(lr=0.01, max_steps=6, eval_every=3, log_every=3)
    summary = train(head, fit, fit[:2].clone(), config, tmp_path)

    record = _records(tmp_path, "train")[0]
    assert record["grad_norm/encoder"] > 0 and record["grad_norm/decoder"] > 0
    assert {
        "gate/encoder.gate/mean",
        "gate/encoder.gate/std",
        "gate/encoder.gate/sat_frac",
        "bias/decoder.bias/norm",
    } <= set(record)
    assert summary["steps_run"] == 6
    for val in _records(tmp_path, "val"):
        assert not any(key.startswith("level_mse") for key in val)
