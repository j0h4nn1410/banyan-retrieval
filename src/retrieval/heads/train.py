"""Train a reconstruction head on cached patch grids, with full logging.

Run (one head, one lr, one seed):
    uv run python -m retrieval.heads.train --head banyan --lr 1e-2 --seed 0 \\
        --prereg docs/prereg/<file>.md --out ~/data/runs/<name>

The objective is fixed: the MSE between the head's decoded leaves (N, G, G, U)
and the frozen cached leaves, upcast to float32. One global forward and
backward per step. The target is never a model output, and there is no
per-level loss: per-level quantities are logged only, without gradients.

Data use: the head trains on train-class images only (classes 1-100). A fixed,
seeded, class-stratified subset of those images is held out as the validation
set; it drives early stopping and lr selection and is never trained on.
Eval-class images are never read.

Each run writes to --out:
    init.pt        the untrained state (the "untrained head" control)
    best.pt        the state with the lowest validation MSE (atomic writes)
    metrics.jsonl  one JSON object per line, "kind": "train" or "val"
    run.json       config, versions, data split, pre-registration, summary

run.json is written last, so a directory without it holds an unfinished run.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import random
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from retrieval.data.cub import dml_split, read_cub_meta
from retrieval.encoders.dino import EncoderConfig
from retrieval.eval.run import CACHE_NAME, run_info
from retrieval.features.extract import cache_key
from retrieval.features.store import FeatureStore
from retrieval.heads.banyan.model import BanyanConfig, BanyanHead
from retrieval.heads.banyan.trace import level_metrics, level_trace
from retrieval.heads.flat import FlatConfig, FlatHead

RUN_JSON = "run.json"
METRICS = "metrics.jsonl"
INIT_CKPT = "init.pt"
BEST_CKPT = "best.pt"

# Throughput is measured in steady state: the first steps include one-time
# costs (allocator warm-up, kernel selection) and are left out.
WARMUP_STEPS = 32

# Parameter-name suffixes that hold pre-sigmoid gates. Banyan: Compose
# (comp_l, comp_r) and Decompose (decomp_l, decomp_r). Flat: encoder.gate,
# decoder.gate. Every other parameter is an additive bias.
GATE_NAMES = frozenset({"comp_l", "comp_r", "decomp_l", "decomp_r", "gate"})

# A gate value sigma(theta) below LOW or above HIGH counts as saturated.
SATURATION = (0.05, 0.95)

# Rows read from the feature store per step when loading the training data.
READ_CHUNK = 256


# --- data split -------------------------------------------------------------


def heldout_split(
    labels: NDArray[np.int64], per_class: int, seed: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Split T train-class images into fit and validation, stratified by class.

    Exactly `per_class` images of every class go to validation, drawn without
    replacement with `np.random.default_rng(seed)`, class by class in
    ascending class order. The rest is the fit set.

    Args:
        labels: (T,) class of each train-class image.
        per_class: validation images per class, >= 1.
        seed: the split seed; the same seed gives the same split.

    Returns:
        (fit_positions, val_positions): sorted int64 positions into `labels`,
        disjoint, together covering 0..T-1.

    Raises:
        ValueError: if per_class < 1 or some class has <= per_class images
            (it would have no image left to fit on).
    """
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError(f"labels must be 1-D and not empty, got {labels.shape}")
    if per_class < 1:
        raise ValueError(f"per_class must be >= 1, got {per_class}")
    classes, counts = np.unique(labels, return_counts=True)
    too_small = classes[counts <= per_class]
    if too_small.size:
        raise ValueError(
            f"classes with <= {per_class} images cannot give {per_class} to "
            f"validation: {too_small.tolist()}"
        )
    rng = np.random.default_rng(seed)
    chosen = [
        rng.choice(np.flatnonzero(labels == c), size=per_class, replace=False)
        for c in classes
    ]
    val = np.sort(np.concatenate(chosen)).astype(np.int64)
    fit = np.setdiff1d(np.arange(labels.size, dtype=np.int64), val)
    return fit, val


def epoch_permutation(n: int, seed: int, epoch: int) -> torch.Tensor:
    """(n,) int64 order of the fit rows in one epoch.

    Drawn from a private torch.Generator seeded by (seed, epoch), so the
    order does not depend on, or change, the global RNG. Distinct
    (seed, epoch) pairs give distinct generator seeds.
    """
    state = np.random.SeedSequence([seed, epoch]).generate_state(1, dtype=np.uint64)
    generator = torch.Generator().manual_seed(int(state[0]))
    return torch.randperm(n, generator=generator)


# --- metrics ----------------------------------------------------------------


def _batches(n: int, batch_size: int) -> range:
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    return range(0, n, batch_size)


def per_position_mean_floor(
    fit_leaves: torch.Tensor, val_leaves: torch.Tensor, batch_size: int = 256
) -> float:
    """Val MSE of an image-blind decoder that outputs the per-position mean.

    The prediction for every validation image is the mean fit leaf at each
    grid position, (G, G, U). Reported for context only.

    Args:
        fit_leaves: (F, G, G, U), any float dtype.
        val_leaves: (V, G, G, U), any float dtype.
        batch_size: rows upcast at a time; sums run in float64.
    """
    if fit_leaves.shape[1:] != val_leaves.shape[1:]:
        raise ValueError(
            f"fit {tuple(fit_leaves.shape)} and val {tuple(val_leaves.shape)} "
            "differ in (G, G, U)"
        )
    if len(fit_leaves) == 0 or len(val_leaves) == 0:
        raise ValueError("fit_leaves and val_leaves must not be empty")
    total = torch.zeros(fit_leaves.shape[1:], dtype=torch.float64)
    for start in _batches(len(fit_leaves), batch_size):
        total += fit_leaves[start : start + batch_size].double().sum(0).cpu()
    mean = total / len(fit_leaves)
    squared = 0.0
    for start in _batches(len(val_leaves), batch_size):
        chunk = val_leaves[start : start + batch_size].double().cpu()
        squared += float((chunk - mean).pow(2).sum())
    return squared / val_leaves.numel()


@torch.no_grad()
def mse_over(
    head: nn.Module,
    leaves: torch.Tensor,
    batch_size: int,
    device: str | torch.device = "cpu",
) -> float:
    """Reconstruction MSE over ALL elements of a set of images.

    Each batch's mean is weighted by its number of elements, so the result
    is the mean over the whole set, also when the last batch is smaller. It
    is not the mean of the batch means. Runs in eval mode, without
    gradients; the head's train/eval mode is restored afterwards.

    Args:
        head: a module whose output has `.leaves` (B, G, G, U).
        leaves: (N, G, G, U), any float dtype; each batch is upcast to
            float32 on `device`.
        batch_size: images per forward pass.
    """
    if len(leaves) == 0:
        raise ValueError("leaves must not be empty")
    was_training = head.training
    head.eval()
    weighted, count = 0.0, 0
    try:
        for start in _batches(len(leaves), batch_size):
            target = leaves[start : start + batch_size].to(device).float()
            decoded = head(target).leaves
            weighted += F.mse_loss(decoded, target).item() * target.numel()
            count += target.numel()
    finally:
        head.train(was_training)
    return weighted / count


@torch.no_grad()
def grad_norms(head: nn.Module) -> dict[str, float]:
    """One gradient L2 norm per direct child module: "grad_norm/<child>".

    Call after backward and before the optimiser step. A child whose
    parameters have no gradient reports 0.0. Banyan: compose, decompose;
    flat: encoder, decoder.
    """
    norms: dict[str, float] = {}
    for name, child in head.named_children():
        squares = [
            p.grad.pow(2).sum() for p in child.parameters() if p.grad is not None
        ]
        norms[f"grad_norm/{name}"] = (
            float(torch.stack(squares).sum().sqrt()) if squares else 0.0
        )
    return norms


@torch.no_grad()
def gate_metrics(head: nn.Module) -> dict[str, float]:
    """Gate and bias statistics of every parameter, keyed by parameter name.

    A parameter whose name ends in a gate name (comp_l, comp_r, decomp_l,
    decomp_r, gate) holds pre-sigmoid gates theta; with s = sigmoid(theta):
        "gate/<name>/mean", "gate/<name>/std" (unbiased, as torch.std),
        "gate/<name>/sat_frac": share of values with s < 0.05 or s > 0.95.
    Every other parameter is a bias: "bias/<name>/norm", its L2 norm.
    """
    low, high = SATURATION
    metrics: dict[str, float] = {}
    for name, param in head.named_parameters():
        if name.rsplit(".", 1)[-1] in GATE_NAMES:
            s = torch.sigmoid(param.float())
            metrics[f"gate/{name}/mean"] = float(s.mean())
            metrics[f"gate/{name}/std"] = float(s.std())
            metrics[f"gate/{name}/sat_frac"] = float(
                ((s < low) | (s > high)).float().mean()
            )
        else:
            metrics[f"bias/{name}/norm"] = float(param.float().norm())
    return metrics


# --- training ---------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """Every setting of one training run; saved in run.json and checkpoints.

    lr: Adam learning rate.
    seed: seeds torch, numpy, random and the per-epoch fit order.
    batch_size: fit images per optimiser step.
    eval_every: optimiser steps between validations.
    patience: validations without improvement before stopping.
    min_delta: an improvement must lower the best val MSE by more than this.
    lr_decay_step: after this optimiser step, lr is multiplied by
        lr_decay_factor, once. None disables the decay.
    lr_decay_factor: the one-time lr multiplier.
    max_steps: hard cap on optimiser steps.
    log_every: optimiser steps between train records.
    diag_images: validation images (the first ones) used for the per-level
        diagnostics of a BanyanHead.
    eval_batch_size: images per forward pass when computing val MSE.
    device: "cpu" or "cuda".
    """

    lr: float
    seed: int
    batch_size: int = 8
    eval_every: int = 64
    patience: int = 32
    min_delta: float = 0.0
    lr_decay_step: int | None = 2048
    lr_decay_factor: float = 0.1
    max_steps: int = 20000
    log_every: int = 32
    diag_images: int = 64
    eval_batch_size: int = 64
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.lr < 0:
            raise ValueError(f"lr must be >= 0, got {self.lr}")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")
        if self.min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {self.min_delta}")
        if self.lr_decay_factor <= 0:
            raise ValueError(f"lr_decay_factor must be > 0, got {self.lr_decay_factor}")
        if self.lr_decay_step is not None and self.lr_decay_step < 1:
            raise ValueError(
                f"lr_decay_step must be >= 1 or None, got {self.lr_decay_step}"
            )
        for name in (
            "batch_size",
            "eval_every",
            "patience",
            "max_steps",
            "log_every",
            "diag_images",
            "eval_batch_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")


def seed_everything(seed: int) -> None:
    """Seed the global RNGs of random, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clone_state(head: nn.Module) -> dict[str, torch.Tensor]:
    """A detached CPU copy of the head's state_dict."""
    return {k: v.detach().to("cpu", copy=True) for k, v in head.state_dict().items()}


def save_checkpoint(
    path: Path,
    state: Mapping[str, torch.Tensor],
    step: int,
    val_mse: float,
    config: TrainConfig,
) -> None:
    """Write {"state_dict", "step", "val_mse", "config"} atomically.

    The file is written to `<path>.tmp` and renamed, so a crash never leaves
    a half-written checkpoint. Holds only tensors and plain Python values, so
    it loads with torch.load(weights_only=True).
    """
    payload = {
        "state_dict": dict(state),
        "step": int(step),
        "val_mse": float(val_mse),
        "config": dataclasses.asdict(config),
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def reconstruction_loss(decoded: torch.Tensor, frozen: torch.Tensor) -> torch.Tensor:
    """Mean squared error of decoded leaves vs the frozen input leaves.

    decoded: (B, G, G, U) float32, the head's output, with gradients.
    frozen: (B, G, G, U) float32, the cached leaves themselves. It must not
        carry gradients: a target produced by the model would be a moving
        target.
    """
    if frozen.requires_grad or frozen.grad_fn is not None:
        raise ValueError("the target must be the frozen leaves, not a model output")
    if frozen.dtype != torch.float32:
        raise ValueError(f"the target must be float32, got {frozen.dtype}")
    return F.mse_loss(decoded, frozen)


def _append(file: Any, record: Mapping[str, Any]) -> None:
    file.write(json.dumps(record) + "\n")
    file.flush()


def _diagnostics(
    head: nn.Module, val_leaves: torch.Tensor, config: TrainConfig
) -> dict[str, float]:
    """Per-level metrics on the first diag_images val images (Banyan only)."""
    if not isinstance(head, BanyanHead):
        return {}
    sample = val_leaves[: config.diag_images].to(config.device).float()
    with torch.no_grad():
        return level_metrics(level_trace(head, sample))


def train(
    head: nn.Module,
    fit_leaves: torch.Tensor,
    val_leaves: torch.Tensor,
    config: TrainConfig,
    out: Path,
) -> dict[str, Any]:
    """Train `head` to reconstruct frozen leaves; early stop on val MSE.

    The head must map a (B, G, G, U) float32 batch to an output with
    `.leaves` (B, G, G, U). Its direct children are logged separately.

    Args:
        head: the untrained head; trained in place and left in the best state.
        fit_leaves: (F, G, G, U), fp16 or float32, kept as given (on the
            CPU); each batch is upcast to float32 on the device before use.
        val_leaves: (V, G, G, U), same dtype rules; never trained on.
        config: all settings.
        out: directory for init.pt, best.pt and metrics.jsonl.

    Returns:
        Summary: untrained_val_mse, floor_val_mse, best_val_mse, best_step,
        steps_run, final_val_mse (full val set, best state),
        stop_reason ("patience" or "max_steps"), imgs_per_s (steady state,
        steps after the first WARMUP_STEPS; 0.0 if there were none), seconds.
    """
    if fit_leaves.shape[1:] != val_leaves.shape[1:]:
        raise ValueError(
            f"fit {tuple(fit_leaves.shape)} and val {tuple(val_leaves.shape)} "
            "differ in (G, G, U)"
        )
    out.mkdir(parents=True, exist_ok=True)
    if (out / METRICS).exists():
        raise FileExistsError(f"{out / METRICS} already exists")

    seed_everything(config.seed)
    device = torch.device(config.device)
    head.to(device)
    head.train()
    optimiser = torch.optim.Adam(head.parameters(), lr=config.lr)
    start_time = time.perf_counter()

    def val_mse() -> float:
        return mse_over(head, val_leaves, config.eval_batch_size, device)

    floor = per_position_mean_floor(fit_leaves, val_leaves)
    untrained = val_mse()
    init_state = clone_state(head)
    save_checkpoint(out / INIT_CKPT, init_state, 0, untrained, config)
    save_checkpoint(out / BEST_CKPT, init_state, 0, untrained, config)
    best_val, best_step, best_state = untrained, 0, init_state
    evals_since_best = 0

    step, epoch = 0, 0
    seen, train_seconds = 0, 0.0
    steady_imgs, steady_seconds = 0, 0.0
    stop_reason: str | None = None

    with open(out / METRICS, "w", encoding="utf-8") as log:
        _append(
            log,
            {
                "kind": "val",
                "step": 0,
                "epoch": 0,
                "val_mse": untrained,
                "floor_val_mse": floor,
                "best_val_mse": best_val,
                "evals_since_best": 0,
                **_diagnostics(head, val_leaves, config),
            },
        )
        while stop_reason is None:
            order = epoch_permutation(len(fit_leaves), config.seed, epoch)
            for begin in range(0, len(order), config.batch_size):
                rows = order[begin : begin + config.batch_size]
                t0 = time.perf_counter()
                batch = fit_leaves[rows].to(device).float()
                optimiser.zero_grad(set_to_none=True)
                loss = reconstruction_loss(head(batch).leaves, batch)
                loss.backward()
                step += 1
                logging = step % config.log_every == 0
                norms = grad_norms(head) if logging else {}
                lr_used = optimiser.param_groups[0]["lr"]
                optimiser.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                seen += len(rows)
                train_seconds += dt
                if step > WARMUP_STEPS:
                    steady_imgs += len(rows)
                    steady_seconds += dt
                if step == config.lr_decay_step:
                    for group in optimiser.param_groups:
                        group["lr"] *= config.lr_decay_factor

                if logging:
                    _append(
                        log,
                        {
                            "kind": "train",
                            "step": step,
                            "epoch": epoch,
                            "loss": loss.item(),
                            "lr": lr_used,
                            "imgs_per_s": seen / train_seconds,
                            **norms,
                            **gate_metrics(head),
                        },
                    )

                if step % config.eval_every == 0:
                    current = val_mse()
                    if current < best_val - config.min_delta:
                        best_val, best_step = current, step
                        best_state = clone_state(head)
                        save_checkpoint(
                            out / BEST_CKPT, best_state, step, current, config
                        )
                        evals_since_best = 0
                    else:
                        evals_since_best += 1
                    _append(
                        log,
                        {
                            "kind": "val",
                            "step": step,
                            "epoch": epoch,
                            "val_mse": current,
                            "best_val_mse": best_val,
                            "evals_since_best": evals_since_best,
                            **_diagnostics(head, val_leaves, config),
                        },
                    )
                    if evals_since_best >= config.patience:
                        stop_reason = "patience"
                        break
                if step >= config.max_steps:
                    stop_reason = "max_steps"
                    break
            epoch += 1

    head.load_state_dict(best_state)
    final = val_mse()
    return {
        "untrained_val_mse": untrained,
        "floor_val_mse": floor,
        "best_val_mse": best_val,
        "best_step": best_step,
        "steps_run": step,
        "epochs_started": epoch,
        "stop_reason": stop_reason,
        "final_val_mse": final,
        "imgs_per_s": steady_imgs / steady_seconds if steady_seconds else 0.0,
        "seconds": time.perf_counter() - start_time,
    }


# --- command line -----------------------------------------------------------


@dataclass(frozen=True)
class RunArgs:
    """Command-line settings outside TrainConfig; saved in run.json."""

    head: str
    out: Path
    data_root: Path
    cache: Path
    prereg: Path
    allow_unregistered: bool
    val_per_class: int
    split_seed: int
    flat_gate_init: tuple[float, float] | None


def parse_args(argv: Sequence[str] | None = None) -> tuple[RunArgs, TrainConfig]:
    defaults = TrainConfig(lr=0.0, seed=0)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--head", choices=["banyan", "flat"], required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="run directory, outside git"
    )
    parser.add_argument(
        "--prereg",
        type=Path,
        required=True,
        help="pre-registration file; its SHA-256 must be in a commit message",
    )
    parser.add_argument(
        "--allow-unregistered",
        action="store_true",
        help="train even if the pre-registration hash is not committed "
        "(smoke runs only; recorded in run.json)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=os.environ.get("RETRIEVAL_DATA_ROOT"),
        help="defaults to $RETRIEVAL_DATA_ROOT",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help=f"feature cache; defaults to <data-root>/features/{CACHE_NAME}",
    )
    parser.add_argument("--val-per-class", type=int, default=6)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="seed of the validation split; separate from --seed so that all "
        "runs share one validation set",
    )
    parser.add_argument(
        "--flat-gate-init",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        default=None,
        help="pre-sigmoid gate init range of the flat head",
    )
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--min-delta", type=float, default=defaults.min_delta)
    parser.add_argument(
        "--lr-decay-step",
        type=int,
        default=defaults.lr_decay_step,
        help="0 disables the decay",
    )
    parser.add_argument(
        "--lr-decay-factor", type=float, default=defaults.lr_decay_factor
    )
    parser.add_argument("--max-steps", type=int, default=defaults.max_steps)
    parser.add_argument("--log-every", type=int, default=defaults.log_every)
    parser.add_argument("--diag-images", type=int, default=defaults.diag_images)
    parser.add_argument("--eval-batch-size", type=int, default=defaults.eval_batch_size)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=defaults.device)
    args = parser.parse_args(argv)

    if args.data_root is None:
        parser.error("set RETRIEVAL_DATA_ROOT or pass --data-root")
    if args.cache is None:
        args.cache = args.data_root / "features" / CACHE_NAME
    if args.head == "flat" and args.flat_gate_init is None:
        parser.error("--head flat needs --flat-gate-init LO HI")
    if args.head != "flat" and args.flat_gate_init is not None:
        parser.error("--flat-gate-init applies only to --head flat")
    try:
        config = TrainConfig(
            lr=args.lr,
            seed=args.seed,
            batch_size=args.batch_size,
            eval_every=args.eval_every,
            patience=args.patience,
            min_delta=args.min_delta,
            lr_decay_step=args.lr_decay_step or None,
            lr_decay_factor=args.lr_decay_factor,
            max_steps=args.max_steps,
            log_every=args.log_every,
            diag_images=args.diag_images,
            eval_batch_size=args.eval_batch_size,
            device=args.device,
        )
    except ValueError as error:
        parser.error(str(error))
    run = RunArgs(
        head=args.head,
        out=args.out,
        data_root=args.data_root,
        cache=args.cache,
        prereg=args.prereg,
        allow_unregistered=args.allow_unregistered,
        val_per_class=args.val_per_class,
        split_seed=args.split_seed,
        flat_gate_init=(
            None if args.flat_gate_init is None else tuple(args.flat_gate_init)
        ),
    )
    return run, config


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def commit_messages() -> str:
    """All commit messages reachable from HEAD of this repository, or ""."""
    repo = Path(__file__).resolve().parents[3]
    try:
        return subprocess.run(
            ["git", "log", "--format=%B", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""


def prereg_record(path: Path) -> dict[str, Any]:
    """{"path", "sha256", "registered"} of a pre-registration file.

    The file is registered only if its SHA-256 hex digest appears in a commit
    message reachable from HEAD.
    """
    digest = sha256_file(path)
    return {
        "path": str(path),
        "sha256": digest,
        "registered": digest in commit_messages(),
    }


def build_head(
    name: str,
    grid: int,
    dim: int,
    seed: int,
    flat_gate_init: tuple[float, float] | None,
) -> nn.Module:
    """An untrained head for (N, G, G, U) leaves, G = grid, U = dim.

    "banyan": BanyanHead at k=2; it reads G from its input, so grid is unused.
    "flat": FlatHead with one gate per position; flat_gate_init is required
    (there is no default range).
    """
    if name == "banyan":
        return BanyanHead(BanyanConfig(dim=dim, k=2, seed=seed))
    if name == "flat":
        if flat_gate_init is None:
            raise ValueError("the flat head needs flat_gate_init (lo, hi)")
        return FlatHead(
            FlatConfig(grid=grid, dim=dim, gate_init=flat_gate_init, seed=seed)
        )
    raise ValueError(f"unknown head {name!r}")


def load_rows(
    store: FeatureStore,
    rows: NDArray[np.int64],
    allowed: NDArray[np.int64],
    chunk_size: int = READ_CHUNK,
) -> torch.Tensor:
    """Read cache rows as one fp16 tensor (len(rows), G, G, U), in chunks.

    The store returns float32 copies of fp16 values, so the round trip back
    to fp16 is exact.

    Raises:
        ValueError: if any row is not in `allowed` (the train-class rows);
            nothing is read then.
    """
    if not np.isin(rows, allowed).all():
        raise ValueError("refusing to read rows outside the train classes")
    parts = [
        store.read(rows[start : start + chunk_size]).patches.half()
        for start in _batches(len(rows), chunk_size)
    ]
    return torch.cat(parts)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    return value


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Train one head on the cached train-class grids and write run.json.

    Returns:
        The content of run.json.
    """
    run, config = parse_args(argv)
    if (run.out / RUN_JSON).exists():
        raise FileExistsError(f"a finished run already exists in {run.out}")
    prereg = prereg_record(run.prereg)
    if not prereg["registered"] and not run.allow_unregistered:
        raise SystemExit(
            f"pre-registration {run.prereg} (sha256 {prereg['sha256']}) is not "
            "in any commit message reachable from HEAD; commit its hash first, "
            "or pass --allow-unregistered for a smoke run"
        )

    meta = read_cub_meta(run.data_root / "cub" / "CUB_200_2011")
    key = cache_key(EncoderConfig(source="final_norm", layer=None))
    # Raises unless the manifest matches the key and the cache holds every
    # CubMeta id in CubMeta order, so cache row i = CubMeta position i.
    store = FeatureStore(run.cache, key, meta.image_ids)
    head = build_head(
        run.head,
        store.manifest.grid,
        store.manifest.dim,
        config.seed,
        run.flat_gate_init,
    )

    split = dml_split(meta.labels)
    train_rows = split.train_idx
    fit_local, val_local = heldout_split(
        meta.labels[train_rows], run.val_per_class, run.split_seed
    )
    fit_rows, val_rows = train_rows[fit_local], train_rows[val_local]
    fit_leaves = load_rows(store, fit_rows, train_rows)
    val_leaves = load_rows(store, val_rows, train_rows)
    # The largest cache row read, fit and val together. On CUB the train-class
    # rows are 0..5863, so a reader can check from run.json alone that no
    # eval-class row was read.
    max_row_read = int(max(fit_rows.max(), val_rows.max()))

    summary = train(head, fit_leaves, val_leaves, config, run.out)

    val_ids = meta.image_ids[val_rows].astype(np.int64)
    log = {
        "config": {
            "run": {k: _jsonable(v) for k, v in dataclasses.asdict(run).items()},
            "train": dataclasses.asdict(config),
        },
        "run_info": run_info(),
        "cache_manifest": dataclasses.asdict(store.manifest),
        "prereg": prereg,
        "split": {
            "train_rows": int(train_rows.size),
            "fit_images": int(fit_rows.size),
            "val_images": int(val_rows.size),
            "max_row_read": max_row_read,
            "val_per_class": run.val_per_class,
            "split_seed": run.split_seed,
            "seed": config.seed,
            "val_image_ids": val_ids.tolist(),
            "val_image_ids_sha256": hashlib.sha256(val_ids.tobytes()).hexdigest(),
        },
        "head": {
            "name": run.head,
            "params": sum(p.numel() for p in head.parameters()),
        },
        "summary": summary,
        "files": [INIT_CKPT, BEST_CKPT, METRICS, RUN_JSON],
    }
    (run.out / RUN_JSON).write_text(json.dumps(log, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {run.out}")
    return log


if __name__ == "__main__":
    main()
