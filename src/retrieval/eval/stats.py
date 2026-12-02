"""Paired statistics between retrieval methods, from one run's per-query arrays.

Run:
    uv run python -m retrieval.eval.stats --run ~/data/runs/table1-b \\
        --out ~/data/runs/table1-b/stats.json

Every comparison is A - B on the same queries, in percentage points:
    McNemar      exact two-sided test on paired hit@1 (the decision test)
    query CI     bootstrap over queries, 95% percentile CI for delta mAP@R
    class CI     bootstrap over eval classes (all queries of each drawn class),
                 95% percentile CI for delta R@1 and delta mAP@R; queries of one
                 class search for the same images, so they are not independent
    Holm         family-wise correction over the secondary comparisons only

The run must be finished and every validity check in its run.json must pass;
otherwise nothing is computed.
"""

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from retrieval.data.cub import dml_split, read_cub_meta
from retrieval.eval.metrics import count_relevant
from retrieval.eval.run import BOOTSTRAP_SEEDS, PER_QUERY, RUN_JSON, run_info

ALPHA = 0.05
N_RESAMPLES = 10_000
CI_PERCENTILES = (2.5, 97.5)  # 95% percentile interval, numpy's linear method
REQUIRED_CHECKS = tuple(f"V{i}" for i in range(1, 9))


@dataclass(frozen=True)
class Comparison:
    id: str
    a: str
    b: str
    role: Literal["primary", "secondary"]


COMPARISONS = (
    Comparison("C1", "binomial", "mean", "primary"),
    Comparison("C2", "cls", "mean", "secondary"),
    Comparison("C3", "cls_mean", "cls", "secondary"),
)

# The strongest of these (highest eval R@1) is the control a trained head
# must beat later.
STRONGEST_CANDIDATES = ("mean", "binomial")


def discordant_counts(
    hits_a: NDArray[np.bool_], hits_b: NDArray[np.bool_]
) -> tuple[int, int]:
    """Count the queries where exactly one method hits.

    Args:
        hits_a: (Q,) bool, hit@1 of method A per query.
        hits_b: (Q,) bool, hit@1 of method B on the same queries.

    Returns:
        (b, c): b = queries with A hit and B miss, c = A miss and B hit.

    Raises:
        ValueError: if an input is not a 1-D bool array or the shapes differ.
    """
    for name, hits in (("hits_a", hits_a), ("hits_b", hits_b)):
        if hits.ndim != 1:
            raise ValueError(f"{name} has {hits.ndim} dimensions, expected 1")
        if hits.dtype != np.bool_:
            raise ValueError(f"{name} has dtype {hits.dtype}, expected bool")
    if hits_a.shape != hits_b.shape:
        raise ValueError(f"shapes differ: hits_a {hits_a.shape}, hits_b {hits_b.shape}")
    return int((hits_a & ~hits_b).sum()), int((~hits_a & hits_b).sum())


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts.

    Under the null hypothesis each of the n = b + c discordant queries favours
    A or B with probability 1/2, so min(b, c) is a Binomial(n, 1/2) tail:

        p = min(1, 2 * sum_{i=0}^{min(b, c)} C(n, i) / 2^n),  p = 1 if n = 0.

    The sum stays in Python integers; only the final division rounds.
    """
    if b < 0 or c < 0:
        raise ValueError(f"b and c must be >= 0, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    # C(n, i + 1) = C(n, i) * (n - i) / (i + 1), exact in integers; much faster
    # than calling math.comb once per term when n is in the thousands.
    tail, term = 0, 1
    for i in range(min(b, c) + 1):
        tail += term
        term = term * (n - i) // (i + 1)
    return min(1.0, 2 * tail / 2**n)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in input order.

    Sort ascending; the j-th smallest (j = 1..m) becomes
    min(1, (m - j + 1) * p_(j)), then a running maximum keeps the adjusted
    values in the same order as the raw ones. A comparison is significant at
    level alpha when its adjusted p < alpha, which is the step-down rule:
    test p_(1) against alpha / m, and continue only while each test rejects.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if np.any((p < 0) | (p > 1)):
        raise ValueError(f"p-values must be in [0, 1], got {list(p_values)}")
    m = p.size
    order = np.argsort(p, kind="stable")
    scaled = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adjusted = np.empty(m)
    adjusted[order] = np.maximum.accumulate(scaled)
    return [float(x) for x in adjusted]


def bootstrap_means(
    values: NDArray[np.float64],
    groups: NDArray[Any],
    n_resamples: int,
    seed: int,
) -> NDArray[np.float64]:
    """Resample groups of queries with replacement; mean of each resample.

    Each resample draws n_groups groups with replacement (one
    ``rng.integers(0, n_groups, size=n_groups)`` call, rng =
    ``numpy.random.default_rng(seed)``) and includes every query of each
    drawn group, as often as the group was drawn. Its value is the mean over
    all included queries, so large groups weigh more than small ones.
    With groups = arange(Q) this is the ordinary bootstrap over queries.

    Args:
        values: (M, Q) per-query values, e.g. paired differences of M metrics.
            All M rows use the same resamples.
        groups: (Q,) group id of each query (any sortable type).
        n_resamples: number of resamples S.
        seed: seed of the generator, created fresh for this call.

    Returns:
        (S, M) float64, the mean of each metric in each resample.
    """
    if values.ndim != 2:
        raise ValueError(f"values has {values.ndim} dimensions, expected 2")
    if groups.shape != (values.shape[1],):
        raise ValueError(
            f"groups has {groups.size} entries, expected {values.shape[1]} (Q)"
        )
    if values.shape[1] == 0:
        raise ValueError("no queries to resample")
    if not np.isfinite(values).all():
        raise ValueError("values has non-finite entries")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    _, unit = np.unique(groups, return_inverse=True)
    n_units = int(unit.max()) + 1
    sizes = np.bincount(unit, minlength=n_units).astype(np.float64)
    sums = np.stack(
        [np.bincount(unit, weights=row, minlength=n_units) for row in values], axis=1
    )  # (n_units, M)

    rng = np.random.default_rng(seed)
    means = np.empty((n_resamples, values.shape[0]))
    for s in range(n_resamples):
        drawn = np.bincount(rng.integers(0, n_units, size=n_units), minlength=n_units)
        means[s] = (drawn @ sums) / (drawn @ sizes)
    return means


def percentile_ci(samples: NDArray[np.float64]) -> tuple[float, float]:
    """95% percentile interval of bootstrap samples (S,): 2.5th and 97.5th."""
    if samples.ndim != 1:
        raise ValueError(f"samples has {samples.ndim} dimensions, expected 1")
    if samples.size == 0:
        raise ValueError("samples is empty")
    lo, hi = np.percentile(samples, CI_PERCENTILES)
    return float(lo), float(hi)


def excludes_zero(ci: tuple[float, float]) -> bool:
    """True if the closed interval [lo, hi] does not contain 0."""
    return ci[0] > 0 or ci[1] < 0


@dataclass(frozen=True)
class PairedResult:
    """One comparison A - B. Percentages and differences in percentage points.

    b_count: queries with A hit@1 and B miss; c_count: the reverse.
    p: exact two-sided McNemar p-value from b_count and c_count.
    The point estimates use all queries, not the mean of the resamples.
    """

    r1_a: float
    r1_b: float
    delta_r1: float
    b_count: int
    c_count: int
    p: float
    map_a: float
    map_b: float
    delta_map: float
    map_query_ci: tuple[float, float]
    r1_class_ci: tuple[float, float]
    map_class_ci: tuple[float, float]


def compare(
    hits_a: NDArray[np.bool_],
    hits_b: NDArray[np.bool_],
    ap_a: NDArray[np.float64],
    ap_b: NDArray[np.float64],
    labels: NDArray[np.int64],
    n_resamples: int = N_RESAMPLES,
    seeds: Mapping[str, int] = BOOTSTRAP_SEEDS,
) -> PairedResult:
    """McNemar test and both bootstraps for one pair of methods.

    The query bootstrap (seed ``seeds["query"]``) gives the CI of delta
    mAP@R. The class bootstrap (seed ``seeds["class_cluster"]``) resamples
    the classes in ``labels`` and gives the CIs of delta R@1 and delta mAP@R
    from the same resamples.

    Args:
        hits_a, hits_b: (Q,) bool, hit@1 per query.
        ap_a, ap_b: (Q,) float, AP@R per query in [0, 1].
        labels: (Q,) class label of each query.
    """
    b, c = discordant_counts(hits_a, hits_b)
    q = hits_a.shape[0]
    for name, ap in (("ap_a", ap_a), ("ap_b", ap_b)):
        if ap.shape != (q,):
            raise ValueError(f"{name} has shape {ap.shape}, expected ({q},)")
    if labels.shape != (q,):
        raise ValueError(f"labels has {labels.size} entries, expected {q}")

    d_hit = 100 * (hits_a.astype(np.float64) - hits_b.astype(np.float64))
    d_ap = 100 * (ap_a.astype(np.float64) - ap_b.astype(np.float64))

    by_query = bootstrap_means(
        d_ap[None, :], np.arange(q), n_resamples, seed=seeds["query"]
    )
    by_class = bootstrap_means(
        np.stack([d_hit, d_ap]), labels, n_resamples, seed=seeds["class_cluster"]
    )
    return PairedResult(
        r1_a=100 * float(hits_a.mean()),
        r1_b=100 * float(hits_b.mean()),
        delta_r1=float(d_hit.mean()),
        b_count=b,
        c_count=c,
        p=mcnemar_exact(b, c),
        map_a=100 * float(ap_a.mean()),
        map_b=100 * float(ap_b.mean()),
        delta_map=float(d_ap.mean()),
        map_query_ci=percentile_ci(by_query[:, 0]),
        r1_class_ci=percentile_ci(by_class[:, 0]),
        map_class_ci=percentile_ci(by_class[:, 1]),
    )


@dataclass(frozen=True)
class Verdict:
    """What one comparison allows the write-up to say.

    robust_to_class_correlation: None unless significant; False when the
        class-bootstrap CI of delta R@1 contains 0.
    map_significant_query / _class: the mAP@R CI of that bootstrap excludes 0.
    opposite_directions: delta R@1 and delta mAP@R have opposite signs; both
        are reported and no combined verdict is made.
    """

    significant: bool
    statement: str
    robust_to_class_correlation: bool | None
    map_significant_query: bool
    map_significant_class: bool
    opposite_directions: bool


def decide(
    a: str,
    b: str,
    p: float,
    delta_r1: float,
    r1_class_ci: tuple[float, float],
    delta_map: float,
    map_query_ci: tuple[float, float],
    map_class_ci: tuple[float, float],
    alpha: float = ALPHA,
) -> Verdict:
    """Apply the decision rules to one comparison A - B.

    Args:
        p: the p-value to test against alpha: the raw McNemar p for the
            primary comparison, the Holm-adjusted p for a secondary one.
    """
    significant = p < alpha
    robust: bool | None = None
    if significant:
        direction = "higher" if delta_r1 > 0 else "lower"
        statement = f"{a} gives a {direction} R@1 than {b} on the CUB eval classes."
        robust = excludes_zero(r1_class_ci)
        if not robust:
            statement += (
                " (significant per query, but not robust to class-level correlation)"
            )
    else:
        statement = f"No difference in R@1 was detected at alpha = {alpha:g}."
    return Verdict(
        significant=significant,
        statement=statement,
        robust_to_class_correlation=robust,
        map_significant_query=excludes_zero(map_query_ci),
        map_significant_class=excludes_zero(map_class_ci),
        opposite_directions=delta_r1 * delta_map < 0,
    )


def strongest(hit_counts: Mapping[str, int]) -> list[str]:
    """Names with the most hit@1 queries; all of them on a tie, in input order."""
    best = max(hit_counts.values())
    return [name for name, count in hit_counts.items() if count == best]


def paired_stats(
    arrays: Mapping[str, NDArray[Any]],
    labels: NDArray[np.int64],
    comparisons: Sequence[Comparison] = COMPARISONS,
    n_resamples: int = N_RESAMPLES,
) -> dict[str, Any]:
    """Every comparison, Holm over the secondary ones, verdicts, strongest pool.

    Args:
        arrays: "<method>.hit_at_1" (Q,) bool and "<method>.ap_at_r" (Q,)
            float for every method in ``comparisons`` (per_query.npz content).
        labels: (Q,) class label of each query, in the same order.

    Returns:
        {"comparisons": id -> numbers and verdict, "strongest_baseline": [...]}.
        The primary comparison is tested at alpha with its raw p ("p_holm" is
        None); secondary ones with their Holm-adjusted p.
    """
    methods = {m for c in comparisons for m in (c.a, c.b)} | set(STRONGEST_CANDIDATES)
    needed = sorted(f"{m}.{k}" for m in methods for k in ("ap_at_r", "hit_at_1"))
    missing = [key for key in needed if key not in arrays]
    if missing:
        raise ValueError(f"missing per-query arrays: {missing}")

    results = {
        c.id: compare(
            arrays[f"{c.a}.hit_at_1"],
            arrays[f"{c.b}.hit_at_1"],
            arrays[f"{c.a}.ap_at_r"],
            arrays[f"{c.b}.ap_at_r"],
            labels,
            n_resamples,
        )
        for c in comparisons
    }
    secondary = [c.id for c in comparisons if c.role == "secondary"]
    p_holm = dict(
        zip(
            secondary,
            holm_adjust([results[cid].p for cid in secondary]),
            strict=True,
        )
    )

    out: dict[str, Any] = {}
    for c in comparisons:
        r = results[c.id]
        adjusted = p_holm.get(c.id)
        verdict = decide(
            c.a,
            c.b,
            r.p if adjusted is None else adjusted,
            r.delta_r1,
            r.r1_class_ci,
            r.delta_map,
            r.map_query_ci,
            r.map_class_ci,
        )
        out[c.id] = {
            "a": c.a,
            "b": c.b,
            "role": c.role,
            **asdict(r),
            "p_holm": adjusted,
            "verdict": asdict(verdict),
        }
    hit_counts = {m: int(arrays[f"{m}.hit_at_1"].sum()) for m in STRONGEST_CANDIDATES}
    return {"comparisons": out, "strongest_baseline": strongest(hit_counts)}


def cub_eval_labels(data_root: Path) -> NDArray[np.int64]:
    """(E,) class labels of the eval-class images, in CubMeta order.

    Eval position i of a run is entry i here, the order the runner uses.
    """
    meta = read_cub_meta(data_root / "cub" / "CUB_200_2011")
    return meta.labels[dml_split(meta.labels).eval_idx]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_run(run_log: Mapping[str, Any]) -> None:
    """Raise unless every validity check passed and the seeds are the fixed ones."""
    checks = run_log.get("checks", {})
    not_passed = [
        name for name in REQUIRED_CHECKS if checks.get(name, {}).get("status") != "pass"
    ]
    if not_passed:
        raise ValueError(
            f"validity checks not passed: {not_passed}; statistics are computed "
            "only on a run whose checks all pass"
        )
    if run_log.get("bootstrap_seeds") != BOOTSTRAP_SEEDS:
        raise ValueError(
            f"bootstrap seeds in run.json {run_log.get('bootstrap_seeds')} differ "
            f"from the fixed seeds {BOOTSTRAP_SEEDS}"
        )


def check_labels(arrays: Mapping[str, NDArray[Any]], labels: NDArray[np.int64]) -> None:
    """Raise unless labels (Q,) fit every per-query array and its stored R."""
    q = {arr.shape[0] for arr in arrays.values()}
    if len(q) != 1:
        raise ValueError(f"per-query arrays have different lengths: {sorted(q)}")
    (n_queries,) = q
    if labels.shape != (n_queries,):
        raise ValueError(f"{labels.size} eval labels but {n_queries} queries")
    r = count_relevant(labels, labels, query_in_gallery=True)
    bad = [k for k in arrays if k.endswith(".r") and not np.array_equal(arrays[k], r)]
    if bad:
        raise ValueError(f"R from the CUB labels differs from the stored R in {bad}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="run directory")
    parser.add_argument("--out", type=Path, required=True, help="stats JSON to write")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="where CUB metadata lives; defaults to the data root in run.json",
    )
    return parser.parse_args(argv)


def print_table(comparisons: Mapping[str, Mapping[str, Any]]) -> None:
    def ci(pair: Sequence[float]) -> str:
        return f"[{pair[0]:.2f}, {pair[1]:.2f}]"

    print("ID  A vs B             dR@1   b    c    p          p_holm     R@1 class CI"
          "      dmAP   query CI          class CI")  # fmt: skip
    for cid, r in comparisons.items():
        holm = "-" if r["p_holm"] is None else f"{r['p_holm']:.4g}"
        print(
            f"{cid:3s} {r['a'] + ' vs ' + r['b']:18s} {r['delta_r1']:6.2f} "
            f"{r['b_count']:4d} {r['c_count']:4d} {r['p']:<10.4g} {holm:10s} "
            f"{ci(r['r1_class_ci']):17s} {r['delta_map']:6.2f} "
            f"{ci(r['map_query_ci']):17s} {ci(r['map_class_ci'])}"
        )


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Read a finished run, compute the paired statistics, write the JSON.

    Returns:
        The content of the written JSON file.
    """
    args = parse_args(argv)
    if not (args.run / RUN_JSON).exists():
        raise FileNotFoundError(f"no {RUN_JSON} in {args.run}: unfinished run")
    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists")
    run_log = json.loads((args.run / RUN_JSON).read_text())
    check_run(run_log)

    data_root = args.data_root or Path(run_log["config"]["data_root"])
    with np.load(args.run / PER_QUERY) as file:
        arrays = {key: file[key] for key in file.files}
    labels = cub_eval_labels(data_root)
    check_labels(arrays, labels)

    result = paired_stats(arrays, labels)
    log = {
        "config": {
            "run": str(args.run),
            "out": str(args.out),
            "data_root": str(data_root),
            "n_resamples": N_RESAMPLES,
            "alpha": ALPHA,
            "ci_percentiles": list(CI_PERCENTILES),
            "bootstrap_seeds": BOOTSTRAP_SEEDS,
            "comparisons": [asdict(c) for c in COMPARISONS],
        },
        "run_info": run_info(),
        "inputs": {
            "run_json_sha256": _sha256(args.run / RUN_JSON),
            "per_query_sha256": _sha256(args.run / PER_QUERY),
            "run_git_commit": run_log.get("run_info", {}).get("git_commit"),
            "n_queries": int(labels.size),
            "n_classes": int(np.unique(labels).size),
        },
        **result,
    }
    text = json.dumps(log, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)

    print_table(result["comparisons"])
    print(f"strongest of {list(STRONGEST_CANDIDATES)}: {result['strongest_baseline']}")
    print(f"wrote {args.out}")
    saved: dict[str, Any] = json.loads(text)
    return saved


if __name__ == "__main__":
    main()
