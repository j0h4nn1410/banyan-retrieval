import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from retrieval.encoders.base import EncoderOutput
from retrieval.encoders.dino import EncoderConfig
from retrieval.encoders.transforms import TransformSpec
from retrieval.eval.cost import (
    COST_JSON,
    SCOPE_NOTES,
    CostConfig,
    check_report,
    count_params,
    head_param_counts,
    index_bytes,
    main,
    measure_all,
    parse_args,
    random_unit_rows,
    summarise,
    sync_for,
    time_calls,
    timing_row,
)
from retrieval.features.extract import cache_key
from retrieval.features.store import FeatureStore, FeatureWriter
from retrieval.pooling import POOLERS


class FakeDevice:
    """A device that runs work asynchronously, like CUDA.

    `launch` returns at once and costs LAUNCH seconds; the work itself takes
    WORK seconds and is only finished when `sync` is called.
    """

    LAUNCH = 0.1
    WORK = 3.0

    def __init__(self) -> None:
        self.now = 0.0
        self.pending = 0.0
        self.calls = 0
        self.syncs = 0

    def clock(self) -> float:
        return self.now

    def launch(self) -> None:
        self.calls += 1
        self.now += self.LAUNCH
        self.pending += self.WORK

    def sync(self) -> None:
        self.syncs += 1
        self.now += self.pending
        self.pending = 0.0


# --- parameters ---------------------------------------------------------


def test_count_params_hand_computed():
    # Linear(3, 2): 3*2 + 2 = 8. Linear(2, 4): 2*4 + 4 = 12.
    trainable = nn.Linear(3, 2)
    frozen = nn.Linear(2, 4)
    frozen.requires_grad_(False)
    model = nn.Sequential(trainable, frozen)

    assert count_params(model) == 20  # frozen parameters are counted
    assert count_params(model, trainable_only=True) == 8


def test_count_params_ignores_buffers():
    # BatchNorm1d(5): weight 5 + bias 5 = 10 parameters; running stats are buffers.
    assert count_params(nn.BatchNorm1d(5)) == 10


def test_count_params_none_is_zero():
    assert count_params(None) == 0


def test_head_param_counts_zero_for_training_free_methods():
    head = nn.Linear(3, 2)  # 8
    counts = head_param_counts(["mean", "banyan"], {"banyan": head})
    assert counts == {"mean": 0, "banyan": 8}
    assert head_param_counts(["cls", "mean"]) == {"cls": 0, "mean": 0}


# --- index size ---------------------------------------------------------


def test_index_bytes_hand_computed():
    # 5924 * 384 = 2_274_816 values; x 4 bytes (float32).
    assert index_bytes(5924, 384) == 9_099_264
    assert index_bytes(5924, 384, torch.float16) == 4_549_632
    assert index_bytes(10, 768) == 10 * 768 * 4
    assert index_bytes(0, 5) == 0


@pytest.mark.parametrize("rows, dim", [(-1, 4), (3, 0)])
def test_index_bytes_rejects_bad_sizes(rows, dim):
    with pytest.raises(ValueError, match="rows >= 0 and dim >= 1"):
        index_bytes(rows, dim)


# --- timer --------------------------------------------------------------


def test_time_calls_waits_for_the_device_before_reading_the_clock():
    device = FakeDevice()
    seconds = time_calls(
        device.launch, sync=device.sync, clock=device.clock, warmup=2, repeats=3
    )
    # launch 0.1 + work 3.0. Without the sync the clock would show 0.1.
    assert seconds == pytest.approx([3.1, 3.1, 3.1])


def test_time_calls_flushes_warmup_work_before_the_first_timed_call():
    device = FakeDevice()
    seconds = time_calls(
        device.launch, sync=device.sync, clock=device.clock, warmup=4, repeats=2
    )
    # Warm-up work (4 x 3.0 s) must not leak into the first measurement.
    assert seconds[0] == pytest.approx(3.1)


@pytest.mark.parametrize("warmup, repeats", [(0, 1), (3, 5), (10, 1)])
def test_time_calls_runs_warmup_plus_repeats(warmup, repeats):
    device = FakeDevice()
    seconds = time_calls(
        device.launch,
        sync=device.sync,
        clock=device.clock,
        warmup=warmup,
        repeats=repeats,
    )
    assert len(seconds) == repeats
    assert device.calls == warmup + repeats
    assert device.syncs == 1 + repeats  # after the warm-up, after each timed call


def test_time_calls_event_order():
    events: list[str] = []

    def clock() -> float:
        events.append("clock")
        return float(len(events))

    time_calls(
        lambda: events.append("fn"),
        sync=lambda: events.append("sync"),
        clock=clock,
        warmup=1,
        repeats=2,
    )
    assert events == [
        "fn",  # warm-up
        "sync",
        "clock",  # repeat 1: start, work, sync, stop
        "fn",
        "sync",
        "clock",
        "clock",  # repeat 2
        "fn",
        "sync",
        "clock",
    ]


@pytest.mark.parametrize("warmup, repeats", [(-1, 1), (0, 0)])
def test_time_calls_rejects_bad_counts(warmup, repeats):
    with pytest.raises(ValueError, match="warmup >= 0 and repeats >= 1"):
        time_calls(
            lambda: None,
            sync=lambda: None,
            clock=lambda: 0.0,
            warmup=warmup,
            repeats=repeats,
        )


def test_summarise_hand_computed():
    # Batch of 2; per call 0.1, 0.2, 0.3, 0.4 s -> per image 50, 100, 150, 200 ms.
    t = summarise([0.1, 0.2, 0.3, 0.4], batch=2, warmup=7)
    assert t.median_ms_per_image == pytest.approx(125.0)
    assert t.q25_ms_per_image == pytest.approx(87.5)  # inclusive quartiles
    assert t.q75_ms_per_image == pytest.approx(162.5)
    assert t.min_ms_per_image == pytest.approx(50.0)
    assert t.max_ms_per_image == pytest.approx(200.0)
    assert t.median_ms_per_batch == pytest.approx(250.0)
    assert (t.batch, t.warmup, t.repeats) == (2, 7, 4)


def test_summarise_median_is_robust_to_one_outlier():
    t = summarise([0.01, 0.01, 0.01, 5.0, 0.01], batch=1, warmup=0)
    assert t.median_ms_per_image == pytest.approx(10.0)
    assert t.max_ms_per_image == pytest.approx(5000.0)


def test_summarise_single_repeat():
    t = summarise([0.5], batch=5, warmup=0)
    assert t.median_ms_per_image == t.q25_ms_per_image == t.q75_ms_per_image == 100.0


def test_summarise_rejects_empty():
    with pytest.raises(ValueError, match="at least 1|>= 1 duration"):
        summarise([], batch=1, warmup=0)


def test_sync_for_cpu_is_a_no_op():
    assert sync_for("cpu")() is None


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_sync_for_cuda_waits_for_queued_kernels():
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    sync = sync_for("cuda")
    # Queue work and return at once; the stream is busy until sync returns.
    for _ in range(20):
        x = x @ x / 64
    assert not torch.cuda.default_stream().query()
    sync()
    assert torch.cuda.default_stream().query()


# --- inputs, rows, schema ------------------------------------------------


def test_random_unit_rows_are_unit_length_and_reproducible():
    a = random_unit_rows(5, 7, seed=3, device="cpu")
    b = random_unit_rows(5, 7, seed=3, device="cpu")
    c = random_unit_rows(5, 7, seed=4, device="cpu")
    assert a.shape == (5, 7) and a.dtype == torch.float32
    torch.testing.assert_close(a.norm(dim=1), torch.ones(5))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def _timing():
    return summarise([0.1, 0.2], batch=1, warmup=1)


def _report() -> dict:
    return {
        "config": {},
        "seed": 0,
        "run_info": {},
        "hardware": {},
        "cache_manifest": {},
        "scope": list(SCOPE_NOTES),
        "encoder_params": {"model_id": "m", "total": 1},
        "methods": {
            "mean": {
                "dim": 4,
                "head_params": 0,
                "index_rows": 3,
                "index_bytes": 48,
            }
        },
        "timings": [timing_row("pool", "mean", "cpu", _timing())],
        "seconds": 0.0,
    }


def test_timing_row_is_flat_and_json_serialisable():
    row = timing_row("search", "mean", "cpu", _timing(), gallery_rows=9, k=3)
    assert row["component"] == "search" and row["gallery_rows"] == 9
    assert row["median_ms_per_image"] == pytest.approx(150.0)
    json.dumps(row)


def test_check_report_accepts_complete_report():
    check_report(_report())


@pytest.mark.parametrize("key", ["hardware", "timings", "seed", "encoder_params"])
def test_check_report_rejects_missing_top_level_key(key):
    report = _report()
    del report[key]
    with pytest.raises(ValueError, match=key):
        check_report(report)


def test_check_report_rejects_incomplete_rows():
    report = _report()
    del report["methods"]["mean"]["index_bytes"]
    with pytest.raises(ValueError, match="index_bytes"):
        check_report(report)

    report = _report()
    del report["timings"][0]["median_ms_per_image"]
    with pytest.raises(ValueError, match="median_ms_per_image"):
        check_report(report)


def test_parse_args_defaults_and_data_root_env(monkeypatch, tmp_path):
    monkeypatch.setenv("RETRIEVAL_DATA_ROOT", str(tmp_path))
    config = parse_args(["--out", str(tmp_path / "o"), "--device", "cpu"])
    assert config.data_root == tmp_path
    assert config.cache == tmp_path / "features" / "cub-dinov3-vits16-final_norm-256"
    assert config.batches == (1, 64)
    assert config.methods == tuple(POOLERS)
    assert (config.gallery_rows, config.search_depth) == (5924, 60)

    override = parse_args(
        ["--out", "o", "--device", "cpu", "--data-root", "/elsewhere"]
    )
    assert override.data_root == Path("/elsewhere")


@pytest.mark.parametrize(
    "extra",
    [
        ["--batches", "1", "1"],
        ["--batches", "0"],
        ["--repeats", "0"],
        ["--warmup", "-1"],
    ],
)
def test_parse_args_rejects_bad_values(monkeypatch, tmp_path, extra):
    monkeypatch.setenv("RETRIEVAL_DATA_ROOT", str(tmp_path))
    with pytest.raises(SystemExit):
        parse_args(["--out", str(tmp_path), "--device", "cpu", *extra])


# --- measure_all on a tiny CPU setup -------------------------------------


class FakeEncoder:
    """Stands in for DinoEncoder: returns random cls (N, 4) and patches (N, 2, 2, 4)."""

    transform_spec = TransformSpec(size=32)

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, pixels: torch.Tensor) -> EncoderOutput:
        self.calls += 1
        n = pixels.shape[0]
        return EncoderOutput(torch.zeros(n, 4), torch.zeros(n, 2, 2, 4))


def _tiny_store(tmp_path: Path) -> FeatureStore:
    n = 6
    g = torch.Generator().manual_seed(0)
    key = cache_key(EncoderConfig(source="final_norm", layer=None))
    ids = np.arange(1, n + 1, dtype=np.int64)
    writer = FeatureWriter(tmp_path / "cache", key, ids)
    writer.append(
        EncoderOutput(
            torch.randn(n, 4, generator=g), torch.randn(n, 2, 2, 4, generator=g)
        )
    )
    writer.close()
    return FeatureStore(tmp_path / "cache", key, ids)


def test_measure_all_covers_every_stage_method_and_batch(tmp_path):
    config = CostConfig(
        out=tmp_path,
        data_root=tmp_path,
        cache=tmp_path,
        batches=(1, 3),
        device="cpu",
        warmup=1,
        repeats=2,
        gallery_rows=5,
        search_depth=2,
    )
    encoder = FakeEncoder()
    methods, rows = measure_all(
        config, encoder, _tiny_store(tmp_path), np.arange(6, dtype=np.int64)
    )

    n_methods = len(POOLERS)
    # encoder + pool + search, each per batch (device list is just ["cpu"]).
    assert len(rows) == 2 + n_methods * 2 + n_methods * 2
    assert encoder.calls == 2 * (1 + 2)  # (warmup + repeats) per batch size
    assert {r["component"] for r in rows} == {"encoder", "pool", "search"}
    assert {r["batch"] for r in rows} == {1, 3}
    assert all(r["repeats"] == 2 and r["warmup"] == 1 for r in rows)
    assert all(r["median_ms_per_image"] >= 0 for r in rows)

    assert methods["cls"]["dim"] == 4
    assert methods["cls_mean"]["dim"] == 8
    for entry in methods.values():
        assert entry["index_bytes"] == 5 * entry["dim"] * 4
    search = [r for r in rows if r["component"] == "search"]
    assert all(r["gallery_rows"] == 5 and r["k"] == 2 for r in search)


def test_measure_all_rejects_too_few_train_rows(tmp_path):
    config = CostConfig(
        out=tmp_path, data_root=tmp_path, cache=tmp_path, batches=(1, 8), device="cpu"
    )
    with pytest.raises(ValueError, match="need 8 train rows"):
        measure_all(
            config, FakeEncoder(), _tiny_store(tmp_path), np.arange(6, dtype=np.int64)
        )


# --- real weights and data -----------------------------------------------


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_main_on_real_cache_writes_complete_json(tmp_path):
    root = os.environ.get("RETRIEVAL_DATA_ROOT")
    if root is None or not (Path(root) / "features").exists():
        pytest.skip("RETRIEVAL_DATA_ROOT with a feature cache is not available")

    report = main(
        [
            "--out", str(tmp_path),
            "--warmup", "1",
            "--repeats", "2",
            "--batches", "1", "4",
            "--methods", "cls", "mean",
        ]
    )  # fmt: skip

    saved = json.loads((tmp_path / COST_JSON).read_text())
    check_report(saved)
    assert saved["encoder_params"]["total"] == 21_596_544
    assert saved["methods"]["mean"]["dim"] == 384
    assert saved["methods"]["mean"]["head_params"] == 0
    assert saved["hardware"]["gpu"]["name"]
    assert report["seed"] == 0
