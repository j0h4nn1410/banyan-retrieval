"""Run the training-free retrieval table: pool cached features, evaluate, save.

Run:
    uv run python -m retrieval.eval.run --out ~/data/runs/table1-a
    uv run python -m retrieval.eval.run --out ~/data/runs/table1-b \\
        --compare-with ~/data/runs/table1-a

Each run writes two files to --out:
    per_query.npz  "<method>.<metric>" -> (Q,) array, one value per eval query
    run.json       config, versions, validity checks and the summary table

run.json is written last, so a directory without it holds an unfinished run.

The table is printed only when every validity check passes. The rerun check
compares two runs, so it needs a second run with --compare-with; a first run
never prints the table.
"""

import argparse
import dataclasses
import json
import os
import platform
import random
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from retrieval.data.cub import dml_split, read_cub_meta
from retrieval.encoders.dino import EncoderConfig
from retrieval.eval.evaluate import KS, QueryMetrics, evaluate
from retrieval.eval.metrics import count_relevant
from retrieval.features.extract import cache_key
from retrieval.features.store import FeatureStore
from retrieval.pooling import POOLERS, Pooler

DEFAULT_METHODS = ("cls", "mean", "binomial", "cls_mean")
CACHE_NAME = "cub-dinov3-vits16-final_norm-256"
RUN_JSON = "run.json"
PER_QUERY = "per_query.npz"

# Not used here. Recorded with every run so that the paired statistics, which
# read these per-query arrays later, use seeds fixed before any result existed.
BOOTSTRAP_SEEDS = {"query": 0, "class_cluster": 1}

# Every method's R@1 must exceed this multiple of the random-ranking R@1. A
# floor that catches broken code, not a target.
CHANCE_FACTOR = 2.0

Status = Literal["pass", "fail", "pending"]


@dataclass(frozen=True)
class Expected:
    """Dataset facts that the validity checks compare against."""

    train_rows: int
    eval_rows: int
    r_min: int  # smallest relevant-gallery count over eval queries
    r_max: int


# DML split of CUB-200-2011: classes 1-100 train, 101-200 eval. Eval classes
# have 49-60 images, so R (same-class gallery images per query) is 48-59.
CUB_EXPECTED = Expected(train_rows=5864, eval_rows=5924, r_min=48, r_max=59)


@dataclass(frozen=True)
class MethodResult:
    """One method's embedding width D and its per-query metrics."""

    dim: int
    metrics: QueryMetrics


@dataclass(frozen=True)
class Check:
    status: Status
    detail: str


def pool_all(
    store: FeatureStore, poolers: Mapping[str, Pooler], chunk_size: int
) -> dict[str, torch.Tensor]:
    """Pool every cached row with every pooler, reading each chunk once.

    Reading (fp16 -> fp32 copy of the patch grids) is the slow part, so each
    chunk is read once and handed to all poolers.

    Args:
        store: the feature cache, N rows.
        poolers: method name -> Pooler.
        chunk_size: rows read per step; bounds memory to about
            chunk_size * G * G * U * 4 bytes.

    Returns:
        method name -> (N, D) float32; row i belongs to cache row i.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    parts: dict[str, list[torch.Tensor]] = {name: [] for name in poolers}
    for start in range(0, len(store), chunk_size):
        rows = np.arange(start, min(start + chunk_size, len(store)), dtype=np.int64)
        output = store.read(rows)
        for name, pooler in poolers.items():
            parts[name].append(pooler(output))
    return {name: torch.cat(chunks) for name, chunks in parts.items()}


def evaluate_methods(
    pooled: Mapping[str, torch.Tensor],
    train_idx: NDArray[np.int64],
    eval_idx: NDArray[np.int64],
    eval_labels: NDArray[np.int64],
) -> dict[str, MethodResult]:
    """Split each method's embeddings by position and evaluate the eval rows.

    Args:
        pooled: method name -> (N, D) float32, row i = cache row i.
        train_idx: (T,) cache rows of train-class images; used only to fit
            the post-processing.
        eval_idx: (Q,) cache rows of eval-class images; queries and gallery.
        eval_labels: (Q,) labels of the eval rows, in eval_idx order.
    """
    train_rows = torch.from_numpy(train_idx)
    eval_rows = torch.from_numpy(eval_idx)
    return {
        name: MethodResult(
            dim=x.shape[1],
            metrics=evaluate(x[train_rows], x[eval_rows], eval_labels),
        )
        for name, x in pooled.items()
    }


def chance_r_at_1(labels: NDArray[np.int64]) -> float:
    """R@1 (as a fraction) of a uniformly random ranking.

    Each query's first result is a uniform draw from the other Q - 1 images,
    so its hit probability is R / (Q - 1). R@1 is the mean over queries.

    Args:
        labels: (Q,) labels of the images that are both queries and gallery.
    """
    r = count_relevant(labels, labels, query_in_gallery=True)
    return float(r.mean() / (labels.size - 1))


def summary(results: Mapping[str, MethodResult]) -> dict[str, dict[str, float]]:
    """method -> {"dim", "r_at_<k>" for each k, "map_at_r"}, metrics in percent."""
    table: dict[str, dict[str, float]] = {}
    for name, result in results.items():
        m = result.metrics
        row: dict[str, float] = {"dim": result.dim}
        for k, hits in m.hit_at.items():
            row[f"r_at_{k}"] = 100 * float(hits.mean())
        row["map_at_r"] = 100 * float(m.ap_at_r.mean())
        table[name] = row
    return table


def per_query_arrays(
    results: Mapping[str, MethodResult],
) -> dict[str, NDArray[Any]]:
    """Flatten the per-query metrics to "<method>.<metric>" -> (Q,) array.

    Metrics: hit_at_<k> (bool), ap_at_r (float64), r (int64).
    """
    arrays: dict[str, NDArray[Any]] = {}
    for name, result in results.items():
        m = result.metrics
        for k, hits in m.hit_at.items():
            arrays[f"{name}.hit_at_{k}"] = hits
        arrays[f"{name}.ap_at_r"] = m.ap_at_r
        arrays[f"{name}.r"] = m.r
    return arrays


def diff_runs(a: Path, b: Path) -> dict[str, int]:
    """Compare two per_query.npz files exactly.

    Returns:
        method -> number of queries where any of its arrays differ.

    Raises:
        ValueError: if the files do not hold the same arrays with the same shapes.
    """
    with np.load(a) as file_a, np.load(b) as file_b:
        if set(file_a.files) != set(file_b.files):
            raise ValueError(
                f"{a} and {b} hold different arrays: "
                f"{sorted(set(file_a.files) ^ set(file_b.files))}"
            )
        differing: dict[str, NDArray[np.bool_]] = {}
        for key in sorted(file_a.files):
            x, y = file_a[key], file_b[key]
            if x.shape != y.shape:
                raise ValueError(f"{key}: shape {x.shape} in {a}, {y.shape} in {b}")
            method = key.rsplit(".", 1)[0]
            mask = x != y
            differing[method] = differing.get(method, mask) | mask
    return {method: int(mask.sum()) for method, mask in differing.items()}


def validity_checks(
    train_labels: NDArray[np.int64],
    eval_labels: NDArray[np.int64],
    results: Mapping[str, MethodResult],
    expected: Expected,
) -> dict[str, Check]:
    """The checks that one run can decide by itself.

    Cache identity (opening the store) and the rerun comparison are added by
    the caller. Finite values, unit-length rows and "every query finds itself"
    are enforced inside `evaluate`, which raises instead of returning.
    """
    checks: dict[str, Check] = {}

    overlap = np.intersect1d(train_labels, eval_labels)
    rows_ok = (train_labels.size, eval_labels.size) == (
        expected.train_rows,
        expected.eval_rows,
    )
    checks["V2"] = Check(
        "pass" if rows_ok and overlap.size == 0 else "fail",
        f"train {train_labels.size} rows (expected {expected.train_rows}), "
        f"eval {eval_labels.size} rows (expected {expected.eval_rows}), "
        f"classes in both: {overlap.tolist()}",
    )

    checks["V3"] = Check(
        "pass",
        "structural: evaluate() fits mean and std on its x_train argument "
        "only, and x_train holds train-class rows only (V2)",
    )

    self_not_first = {n: r.metrics.self_not_first for n, r in results.items()}
    checks["V4"] = Check(
        "pass",
        "evaluate() returned, so every input was finite and every "
        "post-processed row had length 1",
    )
    checks["V5"] = Check(
        "pass",
        "evaluate() returned, so every query was in its own results; "
        f"queries whose rank 1 is not themselves: {self_not_first}",
    )

    # R from the class sizes, computed independently of count_relevant.
    classes, sizes = np.unique(eval_labels, return_counts=True)
    expected_r = (sizes - 1)[np.searchsorted(classes, eval_labels)]
    bad_r = [
        name
        for name, result in results.items()
        if not np.array_equal(result.metrics.r, expected_r)
    ]
    r_min, r_max = int(expected_r.min()), int(expected_r.max())
    r_in_range = expected.r_min <= r_min and r_max <= expected.r_max
    checks["V6"] = Check(
        "pass" if not bad_r and r_in_range else "fail",
        f"R in [{r_min}, {r_max}] (expected within [{expected.r_min}, "
        f"{expected.r_max}]); methods whose R differs from the class sizes: {bad_r}",
    )

    floor = CHANCE_FACTOR * chance_r_at_1(eval_labels)
    below = [
        name
        for name, result in results.items()
        if float(result.metrics.hit_at[1].mean()) <= floor
    ]
    # Only pass/fail and the names are reported, not the R@1 values.
    checks["V7"] = Check(
        "pass" if not below else "fail",
        f"floor R@1 > {100 * floor:.2f}% ({CHANCE_FACTOR:g} x chance); "
        f"methods at or below it: {below}",
    )
    return checks


DIRTY_PATHS_SHOWN = 20


def git_state(repo: Path) -> dict[str, Any]:
    """Commit and working-tree state of the git repository at repo.

    Returns:
        git_commit: HEAD hash, or None.
        git_dirty: True when the working tree differs from HEAD in any way:
            modified, staged or deleted tracked files, or untracked files that
            .gitignore does not cover. Then the commit alone does not
            reproduce the code that ran. None when the state is unknown.
        git_dirty_paths: the first DIRTY_PATHS_SHOWN paths from
            `git status --porcelain` (empty when clean), or None when unknown.

    git missing or repo not a git repository: all three are None.
    """

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    if status is None:
        return {"git_commit": None, "git_dirty": None, "git_dirty_paths": None}
    # Porcelain lines are "XY path"; the path starts at column 3.
    paths = [line[3:] for line in status.splitlines()]
    return {
        "git_commit": None if commit is None else commit.strip(),
        "git_dirty": bool(paths),
        "git_dirty_paths": paths[:DIRTY_PATHS_SHOWN],
    }


def run_info() -> dict[str, Any]:
    """Code version, library versions and hardware of this run."""
    repo = Path(__file__).resolve().parents[3]
    return {
        **git_state(repo),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
    }


@dataclass(frozen=True)
class RunConfig:
    """Everything one evaluation run depends on; saved in run.json."""

    out: Path
    data_root: Path
    cache: Path
    methods: tuple[str, ...] = DEFAULT_METHODS
    chunk_size: int = 256
    seed: int = 0
    compare_with: Path | None = None


def parse_args(argv: Sequence[str] | None = None) -> RunConfig:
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
    parser.add_argument("--chunk-size", type=int, default=RunConfig.chunk_size)
    parser.add_argument("--seed", type=int, default=RunConfig.seed)
    parser.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help="an earlier run directory; its per-query arrays must be identical",
    )
    args = parser.parse_args(argv)
    if args.data_root is None:
        parser.error("set RETRIEVAL_DATA_ROOT or pass --data-root")
    if args.chunk_size < 1:
        parser.error(f"--chunk-size must be >= 1, got {args.chunk_size}")
    if len(set(args.methods)) != len(args.methods):
        parser.error(f"--methods has duplicates: {args.methods}")
    if args.cache is None:
        args.cache = args.data_root / "features" / CACHE_NAME
    args.methods = tuple(args.methods)
    return RunConfig(**vars(args))


def print_report(
    checks: Mapping[str, Check], table: Mapping[str, Mapping[str, float]]
) -> None:
    for name, check in checks.items():
        print(f"{name} {check.status.upper():7s} {check.detail}")
    if any(check.status != "pass" for check in checks.values()):
        print("table not printed: not every validity check passed")
        return
    cols = [f"r_at_{k}" for k in KS] + ["map_at_r"]
    print(f"\n{'method':10s} {'D':>4s} " + " ".join(f"{c:>8s}" for c in cols))
    for name, row in table.items():
        values = " ".join(f"{row[c]:8.1f}" for c in cols)
        print(f"{name:10s} {int(row['dim']):4d} {values}")


def main(
    argv: Sequence[str] | None = None, expected: Expected = CUB_EXPECTED
) -> dict[str, Any]:
    """Run every method, check validity, save run.json + per_query.npz.

    Returns:
        The content of run.json.
    """
    config = parse_args(argv)
    if (config.out / RUN_JSON).exists():
        raise FileExistsError(f"a finished run already exists in {config.out}")
    if (
        config.compare_with is not None
        and not (config.compare_with / PER_QUERY).exists()
    ):
        raise FileNotFoundError(f"no {PER_QUERY} in {config.compare_with}")

    # Nothing here is random; seeds are set and logged as for every run.
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    start = time.perf_counter()

    meta = read_cub_meta(config.data_root / "cub" / "CUB_200_2011")
    key = cache_key(EncoderConfig(source="final_norm", layer=None))
    # Raises unless the manifest matches the key and the cache holds every
    # CubMeta id in CubMeta order, so cache row i = CubMeta position i.
    store = FeatureStore(config.cache, key, meta.image_ids)
    checks: dict[str, Check] = {
        "V1": Check(
            "pass",
            f"cache opened with key {dataclasses.asdict(key)} and all "
            f"{len(store)} ids in CubMeta order",
        )
    }

    split = dml_split(meta.labels)
    pooled = pool_all(
        store, {name: POOLERS[name] for name in config.methods}, config.chunk_size
    )
    eval_labels = meta.labels[split.eval_idx]
    results = evaluate_methods(pooled, split.train_idx, split.eval_idx, eval_labels)
    checks |= validity_checks(
        meta.labels[split.train_idx], eval_labels, results, expected
    )

    config.out.mkdir(parents=True, exist_ok=True)
    np.savez(config.out / PER_QUERY, allow_pickle=False, **per_query_arrays(results))

    if config.compare_with is None:
        checks["V8"] = Check("pending", "rerun with --compare-with <this run>")
    else:
        differing = diff_runs(config.compare_with / PER_QUERY, config.out / PER_QUERY)
        checks["V8"] = Check(
            "pass" if not any(differing.values()) else "fail",
            f"queries differing from {config.compare_with}: {differing}",
        )

    table = summary(results)
    log = {
        "config": dataclasses.asdict(config),
        "run_info": run_info(),
        "cache_manifest": dataclasses.asdict(store.manifest),
        "bootstrap_seeds": BOOTSTRAP_SEEDS,
        "chance_r_at_1": 100 * chance_r_at_1(eval_labels),
        "checks": {name: dataclasses.asdict(c) for name, c in checks.items()},
        "table": table,
        "seconds": round(time.perf_counter() - start, 1),
    }
    (config.out / RUN_JSON).write_text(json.dumps(log, indent=2, default=str))

    print_report(checks, table)
    print(f"wrote {config.out / PER_QUERY} and {config.out / RUN_JSON}")
    return log


if __name__ == "__main__":
    main()
