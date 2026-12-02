"""Measure what each stage costs: parameters, embedding width, latency, index size.

Run:
    uv run python -m retrieval.eval.cost --out ~/data/results/cost

Writes cost.json to --out (last, so a directory without it holds an unfinished
run). No labels are read and no retrieval metric is computed.

What is timed, per stage and per batch size (ms per image = batch time / batch):
- encoder: DinoEncoder.encode on pixels that already sit on the device, fp32.
  Image decoding, resizing and the host-to-device copy are NOT included.
- pool: one pooler on a cached (cls, patches) batch that already sits on the
  device. Post-processing is not included.
- search: exact_search of a query batch against a gallery of random unit rows.

Poolers read cached features of train-class images only (first rows of the DML
train split). The gallery is random unit vectors: timing does not depend on
values, and the train split has fewer rows than the eval gallery.

Timing method: warm-up calls first (they absorb CUDA context set-up, kernel
selection and allocator growth), then repeated timed calls. Before every
clock read the device is synchronised, because CUDA kernels are queued
asynchronously and the CPU would otherwise stop the clock before the GPU is
done.
"""

import argparse
import dataclasses
import json
import os
import platform
import random
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from retrieval.data.cub import dml_split, read_cub_meta
from retrieval.encoders.base import Encoder, EncoderOutput
from retrieval.encoders.dino import DinoEncoder, EncoderConfig
from retrieval.eval.run import CACHE_NAME, run_info
from retrieval.features.extract import cache_key
from retrieval.features.store import FeatureStore
from retrieval.index.exact import exact_search
from retrieval.pooling import POOLERS, Pooler
from retrieval.postprocess import l2_normalise

COST_JSON = "cost.json"
DEFAULT_METHODS = tuple(POOLERS)
DEFAULT_BATCHES = (1, 64)
EVAL_GALLERY_ROWS = 5924
# Largest R + 1 on CUB (eval classes have 49-60 images): the search depth of the
# evaluation runner.
SEARCH_DEPTH = 60
SCOPE_NOTES = (
    (
        "encoder: fp32, pixels already on the device; excludes image decoding, "
        "resize and host-to-device copy"
    ),
    "pool: cached fp32 features already on the device; excludes post-processing",
    (
        "search: random unit-length gallery rows, float32; includes sorting and "
        "the copy of the result to the CPU"
    ),
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def count_params(module: nn.Module | None, trainable_only: bool = False) -> int:
    """Number of parameter values in `module`; 0 for None (training-free pool).

    Frozen parameters are counted unless `trainable_only` is True. Buffers
    (for example running statistics) are not parameters and are not counted.
    """
    if module is None:
        return 0
    return sum(
        p.numel() for p in module.parameters() if p.requires_grad or not trainable_only
    )


def head_param_counts(
    methods: Sequence[str], heads: Mapping[str, nn.Module] | None = None
) -> dict[str, int]:
    """method -> parameters of its head; 0 for a method without an nn.Module.

    Args:
        methods: method names.
        heads: method name -> trained head module, for later head runs.
    """
    heads = heads or {}
    return {name: count_params(heads.get(name)) for name in methods}


def index_bytes(rows: int, dim: int, dtype: torch.dtype = torch.float32) -> int:
    """Bytes of an exact index that stores `rows` vectors of width `dim`.

    Vectors only: no ids, no metadata, no graph or list structure.
    """
    if rows < 0 or dim < 1:
        raise ValueError(f"need rows >= 0 and dim >= 1, got rows={rows}, dim={dim}")
    return rows * dim * torch.empty((), dtype=dtype).element_size()


def time_calls(
    fn: Callable[[], object],
    *,
    sync: Callable[[], None],
    clock: Callable[[], float],
    warmup: int,
    repeats: int,
) -> list[float]:
    """Seconds per call of `fn`, after `warmup` untimed calls.

    Args:
        fn: the work to time; called `warmup + repeats` times.
        sync: blocks until queued device work is finished (a no-op on CPU).
            It runs after the warm-up and after every timed call, before the
            clock is read.
        clock: returns the time in seconds.
        warmup: untimed calls before timing, >= 0.
        repeats: timed calls, >= 1.

    Returns:
        `repeats` durations in seconds.
    """
    if warmup < 0 or repeats < 1:
        raise ValueError(f"need warmup >= 0 and repeats >= 1, got {warmup}, {repeats}")
    for _ in range(warmup):
        fn()
    sync()
    seconds: list[float] = []
    for _ in range(repeats):
        start = clock()
        fn()
        sync()
        seconds.append(clock() - start)
    return seconds


@dataclass(frozen=True)
class Timing:
    """Latency of one stage at one batch size. `*_ms_per_image` = batch time / batch."""

    batch: int
    warmup: int
    repeats: int
    median_ms_per_image: float
    q25_ms_per_image: float  # lower quartile
    q75_ms_per_image: float  # upper quartile
    min_ms_per_image: float
    max_ms_per_image: float
    median_ms_per_batch: float


def summarise(seconds: Sequence[float], batch: int, warmup: int) -> Timing:
    """Median and spread (quartiles, min, max) of per-call durations.

    Args:
        seconds: (repeats,) duration of each timed call, in seconds.
        batch: images per call.
        warmup: warm-up calls that were run (recorded only).
    """
    if len(seconds) < 1 or batch < 1:
        raise ValueError(
            f"need >= 1 duration and batch >= 1, got {len(seconds)}, {batch}"
        )
    per_image = [s * 1000.0 / batch for s in seconds]
    if len(per_image) >= 2:
        q25, _, q75 = statistics.quantiles(per_image, n=4, method="inclusive")
    else:
        q25 = q75 = per_image[0]
    return Timing(
        batch=batch,
        warmup=warmup,
        repeats=len(seconds),
        median_ms_per_image=statistics.median(per_image),
        q25_ms_per_image=q25,
        q75_ms_per_image=q75,
        min_ms_per_image=min(per_image),
        max_ms_per_image=max(per_image),
        median_ms_per_batch=statistics.median(seconds) * 1000.0,
    )


def measure(
    fn: Callable[[], object],
    *,
    batch: int,
    sync: Callable[[], None],
    warmup: int,
    repeats: int,
    clock: Callable[[], float] = time.perf_counter,
) -> Timing:
    """`time_calls` followed by `summarise`."""
    seconds = time_calls(fn, sync=sync, clock=clock, warmup=warmup, repeats=repeats)
    return summarise(seconds, batch, warmup)


def sync_for(device: str) -> Callable[[], None]:
    """A function that waits for all queued work on `device`; a no-op for CPU."""
    if torch.device(device).type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    return lambda: None


def timing_row(
    component: str, name: str, device: str, timing: Timing, **extra: Any
) -> dict[str, Any]:
    """One flat JSON row: which stage, which method, where, plus the Timing fields."""
    return {
        "component": component,
        "name": name,
        "device": device,
        **dataclasses.asdict(timing),
        **extra,
    }


REPORT_KEYS = (
    "config",
    "seed",
    "run_info",
    "hardware",
    "cache_manifest",
    "scope",
    "encoder_params",
    "methods",
    "timings",
    "seconds",
)
METHOD_KEYS = ("dim", "head_params", "index_rows", "index_bytes")
TIMING_KEYS = (
    "component",
    "name",
    "device",
    "batch",
    "warmup",
    "repeats",
    "median_ms_per_image",
    "q25_ms_per_image",
    "q75_ms_per_image",
    "min_ms_per_image",
    "max_ms_per_image",
    "median_ms_per_batch",
)


def check_report(report: Mapping[str, Any]) -> None:
    """Raise ValueError unless `report` has the keys of cost.json."""
    missing = [k for k in REPORT_KEYS if k not in report]
    if missing:
        raise ValueError(f"report lacks keys {missing}")
    for name, row in report["methods"].items():
        missing = [k for k in METHOD_KEYS if k not in row]
        if missing:
            raise ValueError(f"method {name!r} lacks keys {missing}")
    for row in report["timings"]:
        missing = [k for k in TIMING_KEYS if k not in row]
        if missing:
            raise ValueError(f"timing row {row.get('name')!r} lacks keys {missing}")


# ---------------------------------------------------------------------------
# Hardware and inputs
# ---------------------------------------------------------------------------


def cpu_model() -> str:
    """CPU model name from /proc/cpuinfo, else `platform.processor()`."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def hardware_info(device: str) -> dict[str, Any]:
    """GPU name, CPU model and CUDA version of this machine."""
    info: dict[str, Any] = {
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": None,
    }
    if torch.device(device).type == "cuda":
        index = torch.device(device).index or 0
        props = torch.cuda.get_device_properties(index)
        info["gpu"] = {
            "name": props.name,
            "capability": f"{props.major}.{props.minor}",
            "memory_bytes": props.total_memory,
        }
    return info


def random_unit_rows(rows: int, dim: int, seed: int, device: str) -> torch.Tensor:
    """(rows, dim) float32 random rows of length 1, on `device`; same seed, same rows."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, dim, generator=generator)
    return l2_normalise(x).to(device)


def to_device(output: EncoderOutput, device: str) -> EncoderOutput:
    return EncoderOutput(output.cls.to(device), output.patches.to(device))


def encoder_module(encoder: DinoEncoder) -> nn.Module:
    """The wrapped Hugging Face model (DinoEncoder has no public accessor)."""
    module: nn.Module = encoder._model
    return module


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CostConfig:
    """Everything one cost run depends on; saved in cost.json."""

    out: Path
    data_root: Path
    cache: Path
    methods: tuple[str, ...] = DEFAULT_METHODS
    batches: tuple[int, ...] = DEFAULT_BATCHES
    device: str = "cuda"
    warmup: int = 10
    repeats: int = 50
    gallery_rows: int = EVAL_GALLERY_ROWS
    search_depth: int = SEARCH_DEPTH
    seed: int = 0


def parse_args(argv: Sequence[str] | None = None) -> CostConfig:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, required=True, help="results directory, outside git"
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
    parser.add_argument(
        "--methods", nargs="+", choices=sorted(POOLERS), default=DEFAULT_METHODS
    )
    parser.add_argument("--batches", nargs="+", type=int, default=DEFAULT_BATCHES)
    parser.add_argument("--device", default=CostConfig.device)
    parser.add_argument("--warmup", type=int, default=CostConfig.warmup)
    parser.add_argument("--repeats", type=int, default=CostConfig.repeats)
    parser.add_argument("--gallery-rows", type=int, default=EVAL_GALLERY_ROWS)
    parser.add_argument("--search-depth", type=int, default=SEARCH_DEPTH)
    parser.add_argument("--seed", type=int, default=CostConfig.seed)
    args = parser.parse_args(argv)
    if args.data_root is None:
        parser.error("set RETRIEVAL_DATA_ROOT or pass --data-root")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("need --warmup >= 0 and --repeats >= 1")
    if any(b < 1 for b in args.batches) or len(set(args.batches)) != len(args.batches):
        parser.error(f"--batches must be distinct and >= 1, got {args.batches}")
    if len(set(args.methods)) != len(args.methods):
        parser.error(f"--methods has duplicates: {args.methods}")
    if not 1 <= args.search_depth <= args.gallery_rows:
        parser.error("need 1 <= --search-depth <= --gallery-rows")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        parser.error("--device is cuda but CUDA is not available")
    if args.cache is None:
        args.cache = args.data_root / "features" / CACHE_NAME
    args.methods = tuple(args.methods)
    args.batches = tuple(args.batches)
    return CostConfig(**vars(args))


def _timing_devices(device: str) -> list[str]:
    """Devices for pool and search: the run device, plus the CPU."""
    return [device] if torch.device(device).type == "cpu" else [device, "cpu"]


def measure_all(
    config: CostConfig,
    encoder: Encoder,
    store: FeatureStore,
    train_rows: np.ndarray,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Time the encoder, every pooler and search at every batch size.

    Args:
        config: the run settings.
        encoder: the loaded backbone, on `config.device`.
        store: the feature cache.
        train_rows: (T,) cache rows of train-class images; pooler inputs are
            its first `max(batches)` rows.

    Returns:
        (method -> {"dim", ...}, list of timing rows)
    """
    rows: list[dict[str, Any]] = []
    size = encoder.transform_spec.size
    max_batch = max(config.batches)
    if train_rows.size < max_batch:
        raise ValueError(f"need {max_batch} train rows, have {train_rows.size}")
    cached = store.read(train_rows[:max_batch])

    # Encoder.
    sync = sync_for(config.device)
    generator = torch.Generator().manual_seed(config.seed)
    for batch in config.batches:
        pixels = torch.randn(batch, 3, size, size, generator=generator).to(
            config.device
        )
        timing = measure(
            partial(encoder.encode, pixels),
            batch=batch,
            sync=sync,
            warmup=config.warmup,
            repeats=config.repeats,
        )
        rows.append(timing_row("encoder", "dino", config.device, timing))
        print(f"encoder  batch {batch:3d}: {timing.median_ms_per_image:8.3f} ms/image")

    # Poolers and search, on each device.
    dims: dict[str, int] = {}
    for device in _timing_devices(config.device):
        sync = sync_for(device)
        for name in config.methods:
            pooler: Pooler = POOLERS[name]
            for batch in config.batches:
                output = to_device(
                    EncoderOutput(cached.cls[:batch], cached.patches[:batch]), device
                )
                dims[name] = int(pooler(output).shape[1])
                timing = measure(
                    partial(pooler, output),
                    batch=batch,
                    sync=sync,
                    warmup=config.warmup,
                    repeats=config.repeats,
                )
                rows.append(timing_row("pool", name, device, timing))
                print(
                    f"pool {name:9s} {device:5s} batch {batch:3d}: "
                    f"{timing.median_ms_per_image:8.4f} ms/image"
                )

            gallery = random_unit_rows(
                config.gallery_rows, dims[name], config.seed, device
            )
            for batch in config.batches:
                queries = random_unit_rows(batch, dims[name], config.seed + 1, device)
                timing = measure(
                    partial(exact_search, queries, gallery, config.search_depth),
                    batch=batch,
                    sync=sync,
                    warmup=config.warmup,
                    repeats=config.repeats,
                )
                rows.append(
                    timing_row(
                        "search",
                        name,
                        device,
                        timing,
                        gallery_rows=config.gallery_rows,
                        dim=dims[name],
                        k=config.search_depth,
                    )
                )
                print(
                    f"search {name:9s} {device:5s} batch {batch:3d}: "
                    f"{timing.median_ms_per_image:8.4f} ms/image"
                )
    methods = {
        name: {
            "dim": dims[name],
            "index_rows": config.gallery_rows,
            "index_bytes": index_bytes(config.gallery_rows, dims[name]),
        }
        for name in config.methods
    }
    return methods, rows


def main(
    argv: Sequence[str] | None = None,
    heads: Mapping[str, nn.Module] | None = None,
) -> dict[str, Any]:
    """Measure all costs, save cost.json, return its content.

    Args:
        argv: command-line arguments (default: sys.argv).
        heads: method name -> trained head module whose parameters are counted;
            methods without an entry count 0.
    """
    config = parse_args(argv)
    if (config.out / COST_JSON).exists():
        raise FileExistsError(f"a finished run already exists in {config.out}")

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    start = time.perf_counter()

    meta = read_cub_meta(config.data_root / "cub" / "CUB_200_2011")
    enc_config = EncoderConfig(source="final_norm", layer=None, device=config.device)
    store = FeatureStore(config.cache, cache_key(enc_config), meta.image_ids)
    train_rows = dml_split(meta.labels).train_idx

    encoder = DinoEncoder(enc_config)
    methods, rows = measure_all(config, encoder, store, train_rows)
    head_params = head_param_counts(config.methods, heads)
    for name in methods:
        methods[name]["head_params"] = head_params[name]

    report = {
        "config": dataclasses.asdict(config),
        "seed": config.seed,
        "run_info": run_info(),
        "hardware": hardware_info(config.device),
        "cache_manifest": dataclasses.asdict(store.manifest),
        "scope": list(SCOPE_NOTES),
        "encoder_params": {
            "model_id": enc_config.model_id,
            "total": count_params(encoder_module(encoder)),
        },
        "methods": methods,
        "timings": rows,
        "seconds": round(time.perf_counter() - start, 1),
    }
    check_report(report)

    config.out.mkdir(parents=True, exist_ok=True)
    (config.out / COST_JSON).write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {config.out / COST_JSON}")
    return report


if __name__ == "__main__":
    main()
