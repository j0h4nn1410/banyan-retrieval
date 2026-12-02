import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from retrieval.eval.run import BOOTSTRAP_SEEDS, PER_QUERY, RUN_JSON
from retrieval.eval.run import main as run_main
from retrieval.eval.stats import (
    COMPARISONS,
    N_RESAMPLES,
    bootstrap_means,
    compare,
    cub_eval_labels,
    decide,
    discordant_counts,
    holm_adjust,
    main,
    mcnemar_exact,
    paired_stats,
    percentile_ci,
    strongest,
)
from tests.eval.test_run import FAKE_EXPECTED
from tests.eval.test_run import _fake_data_root as _fake_run_root

# --- McNemar -----------------------------------------------------------------


@pytest.mark.parametrize(
    "b, c, p",
    [
        # n = 5: 2 * C(5, 0) / 2^5 = 2 / 32
        (0, 5, 0.0625),
        (5, 0, 0.0625),
        # n = 6: 2 * 1 / 64
        (0, 6, 0.03125),
        # n = 10: 2 * (C(10, 0) + C(10, 1)) / 2^10 = 2 * 11 / 1024
        (1, 9, 0.021484375),
        (9, 1, 0.021484375),
        # n = 12: 2 * (1 + 12 + 66) / 4096 = 158 / 4096
        (2, 10, 0.03857421875),
        # b = c: the doubled tail sum exceeds 1, so p is capped at 1.
        (3, 3, 1.0),
        (2, 2, 1.0),
        # n = 1: 2 * 1 / 2 = 1
        (0, 1, 1.0),
        # n = 0: no discordant query, p = 1 by definition.
        (0, 0, 1.0),
    ],
)
def test_mcnemar_exact_hand_computed(b, c, p):
    assert mcnemar_exact(b, c) == p


def test_mcnemar_exact_large_n_does_not_overflow():
    # n = 5,924 as on CUB: 2^n is far beyond float range, so the sum must be
    # kept in integers until the final division.
    p = mcnemar_exact(2900, 3024)
    assert 0.0 < p < 1.0
    assert p == mcnemar_exact(3024, 2900)
    assert mcnemar_exact(2962, 2962) == 1.0
    # Normal approximation with continuity correction: z = 123 / sqrt(5924)
    # = 1.598, two-sided p = 0.110. The exact value is close to it.
    assert p == pytest.approx(0.110, abs=0.005)
    # The integer recurrence for the binomial coefficients matches math.comb.
    tail = sum(math.comb(5924, i) for i in range(2901))
    assert p == min(1.0, 2 * tail / 2**5924)


def test_mcnemar_exact_rejects_negative_counts():
    with pytest.raises(ValueError, match=r"b and c must be >= 0"):
        mcnemar_exact(-1, 3)


def test_discordant_counts_hand_computed():
    hits_a = np.array([True, True, False, False, True])
    hits_b = np.array([True, False, True, False, False])
    # b: A hit, B miss at queries 1 and 4. c: A miss, B hit at query 2.
    assert discordant_counts(hits_a, hits_b) == (2, 1)


@pytest.mark.parametrize(
    "hits_a, hits_b, message",
    [
        (np.array([True, False]), np.array([True]), r"shapes differ"),
        (np.array([1, 0]), np.array([True, False]), r"hits_a has dtype int64"),
        (np.array([True, False]), np.array([1.0, 0.0]), r"hits_b has dtype float64"),
        (np.ones((2, 2), dtype=bool), np.ones((2, 2), dtype=bool), r"expected 1"),
    ],
)
def test_discordant_counts_rejects(hits_a, hits_b, message):
    with pytest.raises(ValueError, match=message):
        discordant_counts(hits_a, hits_b)


# --- Holm --------------------------------------------------------------------


def test_holm_adjust_three_p_values_hand_computed():
    # Sorted: 0.01 (x3 = 0.03), 0.03 (x2 = 0.06), 0.04 (x1 = 0.04, raised to
    # 0.06 so the adjusted values never decrease). Back in input order:
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_adjust_two_p_values():
    # adj(1) = min(1, 2 * p(1)), adj(2) = max(adj(1), p(2)), in input order.
    assert holm_adjust([0.03, 0.01]) == pytest.approx([0.03, 0.02])
    # Both below alpha: p(1) < 0.025, then p(2) < 0.05.
    assert holm_adjust([0.02, 0.04]) == pytest.approx([0.04, 0.04])
    # p(1) >= 0.025: neither is significant, although p(2) < 0.05.
    assert holm_adjust([0.03, 0.04]) == pytest.approx([0.06, 0.06])
    # Capped at 1.
    assert holm_adjust([0.6, 0.9]) == [1.0, 1.0]
    assert holm_adjust([]) == []


def test_holm_adjust_rejects_p_outside_unit_interval():
    with pytest.raises(ValueError, match=r"p-values must be in \[0, 1\]"):
        holm_adjust([0.5, 1.5])


# --- Bootstrap ---------------------------------------------------------------


def test_percentile_ci_uses_2_5_and_97_5_percentiles():
    # Linear interpolation over 0..100: the 2.5th percentile is 2.5.
    samples = np.random.default_rng(0).permutation(np.arange(101.0))
    assert percentile_ci(samples) == (2.5, 97.5)
    # Over 0..10 the positions are 0.25 and 9.75.
    assert percentile_ci(np.arange(11.0)) == (0.25, 9.75)


def test_percentile_ci_rejects_bad_shape():
    with pytest.raises(ValueError, match=r"samples has 2 dimensions"):
        percentile_ci(np.zeros((3, 2)))
    with pytest.raises(ValueError, match=r"samples is empty"):
        percentile_ci(np.zeros(0))


def test_bootstrap_means_is_deterministic_per_seed():
    values = np.random.default_rng(5).normal(size=(2, 30))
    groups = np.arange(30)
    first = bootstrap_means(values, groups, n_resamples=50, seed=0)
    again = bootstrap_means(values, groups, n_resamples=50, seed=0)
    other = bootstrap_means(values, groups, n_resamples=50, seed=1)

    assert first.shape == (50, 2)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_bootstrap_means_query_level_draws():
    # One rng.integers(0, Q, size=Q) call per resample, in order, from
    # default_rng(seed); each resample's mean is over the drawn queries.
    values = np.random.default_rng(5).normal(size=40)
    rng = np.random.default_rng(7)
    want = [values[rng.integers(0, 40, size=40)].mean() for _ in range(20)]

    got = bootstrap_means(values[None, :], np.arange(40), n_resamples=20, seed=7)

    np.testing.assert_allclose(got[:, 0], want, rtol=1e-12)


def test_bootstrap_means_class_cluster_keeps_classes_whole():
    # Class 7 has 1 query (value 1), class 9 has 3 queries (value 0). Two
    # classes are drawn per resample, so the only possible means are:
    # {7, 7} -> 1, {9, 9} -> 0, {7, 9} -> 1 / (1 + 3) = 0.25.
    # Resampling single queries would also give 0.5 and 0.75; averaging the
    # two class means instead of the queries would give 0.5 for {7, 9}.
    values = np.array([[0.0, 1.0, 0.0, 0.0]])
    labels = np.array([9, 7, 9, 9])

    means = bootstrap_means(values, labels, n_resamples=200, seed=3)

    assert set(np.unique(means).tolist()) == {0.0, 0.25, 1.0}


def test_bootstrap_ci_of_constant_shift_is_that_shift():
    values = np.full((1, 25), 2.5)
    labels = np.repeat(np.arange(5), 5)
    for groups in (np.arange(25), labels):
        means = bootstrap_means(values, groups, n_resamples=100, seed=0)
        assert percentile_ci(means[:, 0]) == (2.5, 2.5)


@pytest.mark.parametrize(
    "values, groups, n_resamples, message",
    [
        (np.zeros((1, 4)), np.arange(3), 10, r"groups has 3 entries"),
        (np.zeros(4), np.arange(4), 10, r"values has 1 dimensions"),
        (np.array([[0.0, np.nan]]), np.arange(2), 10, r"non-finite"),
        (np.zeros((1, 4)), np.arange(4), 0, r"n_resamples must be >= 1"),
        (np.zeros((1, 0)), np.arange(0), 10, r"no queries"),
    ],
)
def test_bootstrap_means_rejects(values, groups, n_resamples, message):
    with pytest.raises(ValueError, match=message):
        bootstrap_means(values, groups, n_resamples=n_resamples, seed=0)


# --- One comparison ----------------------------------------------------------


def _toy_pair() -> dict[str, np.ndarray]:
    # 8 queries in 2 classes of 4.
    return {
        "hits_a": np.array([1, 1, 1, 0, 1, 0, 1, 1], dtype=bool),
        "hits_b": np.array([1, 0, 0, 0, 1, 1, 0, 1], dtype=bool),
        "ap_a": np.array([0.5, 0.25, 0.75, 0.0, 1.0, 0.0, 0.5, 0.5]),
        "ap_b": np.array([0.25, 0.25, 0.5, 0.0, 0.75, 0.5, 0.25, 0.5]),
        "labels": np.array([101, 101, 101, 101, 102, 102, 102, 102]),
    }


def test_compare_hand_computed():
    toy = _toy_pair()
    result = compare(**toy, n_resamples=300)

    # R@1: A 6/8 = 75%, B 4/8 = 50%. b = queries 1, 2, 6 -> 3; c = query 5.
    assert result.r1_a == 75.0
    assert result.r1_b == 50.0
    assert result.delta_r1 == 25.0
    assert (result.b_count, result.c_count) == (3, 1)
    # n = 4: 2 * (1 + 4) / 16
    assert result.p == 0.625
    # AP differences: 0.25, 0, 0.25, 0, 0.25, -0.5, 0.25, 0 -> sum 0.5, mean
    # 0.0625 -> 6.25 pt.
    assert result.delta_map == pytest.approx(6.25)
    assert result.map_a == pytest.approx(43.75)
    assert result.map_b == pytest.approx(37.5)


def test_compare_uses_the_fixed_seeds_and_groups():
    toy = _toy_pair()
    result = compare(**toy, n_resamples=300)

    d_hit = 100 * (toy["hits_a"].astype(float) - toy["hits_b"].astype(float))
    d_ap = 100 * (toy["ap_a"] - toy["ap_b"])
    by_query = bootstrap_means(
        d_ap[None, :], np.arange(8), 300, seed=BOOTSTRAP_SEEDS["query"]
    )
    by_class = bootstrap_means(
        np.stack([d_hit, d_ap]),
        toy["labels"],
        300,
        seed=BOOTSTRAP_SEEDS["class_cluster"],
    )

    assert BOOTSTRAP_SEEDS == {"query": 0, "class_cluster": 1}
    assert result.map_query_ci == percentile_ci(by_query[:, 0])
    assert result.r1_class_ci == percentile_ci(by_class[:, 0])
    assert result.map_class_ci == percentile_ci(by_class[:, 1])


def test_compare_rejects_mismatched_inputs():
    toy = _toy_pair()
    toy["labels"] = toy["labels"][:7]
    with pytest.raises(ValueError, match=r"labels has 7 entries, expected 8"):
        compare(**toy, n_resamples=10)
    toy = _toy_pair()
    toy["ap_b"] = toy["ap_b"][:7]
    with pytest.raises(ValueError, match=r"ap_b has shape \(7,\), expected \(8,\)"):
        compare(**toy, n_resamples=10)


# --- Decision rules ----------------------------------------------------------

CI_POS = (0.5, 3.0)
CI_NEG = (-3.0, -0.5)
CI_ZERO = (-0.1, 3.0)


def _decide(**overrides):
    args = {
        "a": "binomial",
        "b": "mean",
        "p": 0.01,
        "delta_r1": 2.0,
        "r1_class_ci": CI_POS,
        "delta_map": 1.0,
        "map_query_ci": CI_POS,
        "map_class_ci": CI_POS,
    }
    return decide(**(args | overrides))


def test_decide_significant_higher_and_lower():
    up = _decide()
    assert up.significant
    assert up.statement == (
        "binomial gives a higher R@1 than mean on the CUB eval classes."
    )
    down = _decide(delta_r1=-2.0, r1_class_ci=CI_NEG)
    assert down.significant
    assert down.statement == (
        "binomial gives a lower R@1 than mean on the CUB eval classes."
    )


def test_decide_not_significant_at_alpha():
    # p equal to alpha is not significant (the rule is p < 0.05).
    verdict = _decide(p=0.05)
    assert not verdict.significant
    assert verdict.statement == "No difference in R@1 was detected at alpha = 0.05."
    assert verdict.robust_to_class_correlation is None


def test_decide_robustness_label():
    robust = _decide()
    assert robust.robust_to_class_correlation is True
    assert "not robust" not in robust.statement

    fragile = _decide(r1_class_ci=CI_ZERO)
    assert fragile.robust_to_class_correlation is False
    assert fragile.statement.endswith(
        "(significant per query, but not robust to class-level correlation)"
    )
    # A CI that ends exactly at 0 contains 0.
    assert _decide(r1_class_ci=(0.0, 1.0)).robust_to_class_correlation is False


def test_decide_map_significance_per_bootstrap():
    verdict = _decide(map_query_ci=CI_NEG, map_class_ci=CI_ZERO, delta_map=-1.0)
    assert verdict.map_significant_query
    assert not verdict.map_significant_class
    # R@1 up, mAP@R down: both are reported, no combined verdict.
    assert verdict.opposite_directions
    assert not _decide().opposite_directions
    assert not _decide(delta_map=0.0).opposite_directions


def test_strongest_baseline():
    assert strongest({"mean": 3, "binomial": 5}) == ["binomial"]
    assert strongest({"mean": 5, "binomial": 3}) == ["mean"]
    # Equal hit@1 counts: both are recorded.
    assert strongest({"mean": 5, "binomial": 5}) == ["mean", "binomial"]


# --- All comparisons together ------------------------------------------------

Q = 24
TOY_LABELS = np.repeat(np.array([101, 102, 103, 104]), 6)


def _hits(*positions: int) -> np.ndarray:
    hits = np.zeros(Q, dtype=bool)
    hits[list(positions)] = True
    return hits


def _toy_arrays() -> dict[str, np.ndarray]:
    """Per-query arrays of 4 methods, built so the McNemar counts are known.

    C1 binomial vs mean: b = 0, c = 6 -> p = 0.03125.
    C2 cls vs mean: b = 0, c = 6 -> p = 0.03125.
    C3 cls_mean vs cls: b = 10, c = 2 -> p = 0.03857421875.
    """
    hits = {
        "mean": _hits(*range(8)),
        "binomial": _hits(0, 1),
        "cls": _hits(0, 1),
        "cls_mean": _hits(*range(2, 12)),
    }
    ap_rng = np.random.default_rng(11)
    arrays: dict[str, np.ndarray] = {}
    for name, h in hits.items():
        arrays[f"{name}.hit_at_1"] = h
        arrays[f"{name}.ap_at_r"] = ap_rng.uniform(size=Q)
        arrays[f"{name}.r"] = np.full(Q, 5, dtype=np.int64)
    return arrays


def test_paired_stats_primary_raw_and_secondaries_holm():
    out = paired_stats(_toy_arrays(), TOY_LABELS, n_resamples=200)
    c1, c2, c3 = (out["comparisons"][cid] for cid in ("C1", "C2", "C3"))

    assert (c1["a"], c1["b"], c1["role"]) == ("binomial", "mean", "primary")
    assert (c1["b_count"], c1["c_count"], c1["p"]) == (0, 6, 0.03125)
    # The primary comparison is tested at alpha without correction.
    assert c1["p_holm"] is None
    assert c1["verdict"]["significant"]
    assert c1["verdict"]["statement"].startswith("binomial gives a lower R@1")

    # Holm over C2 and C3 only: 2 * 0.03125 = 0.0625, max(0.0625, 0.0386).
    assert c2["p"] == 0.03125
    assert c3["p"] == 0.03857421875
    assert c2["p_holm"] == 0.0625
    assert c3["p_holm"] == 0.0625
    assert not c2["verdict"]["significant"]
    assert not c3["verdict"]["significant"]

    assert out["strongest_baseline"] == ["mean"]


def test_paired_stats_fresh_generator_per_comparison():
    # C2 and C3 get the same per-query AP differences (exact in binary), so a
    # fresh generator per comparison gives them identical CIs. A generator
    # shared across comparisons would not.
    arrays = _toy_arrays()
    d = np.random.default_rng(2).integers(-8, 9, size=Q) / 8
    for name in ("mean", "binomial", "cls", "cls_mean"):
        arrays[f"{name}.hit_at_1"] = _hits(0, 1)
    arrays["mean.ap_at_r"] = np.zeros(Q)
    arrays["cls.ap_at_r"] = d
    arrays["cls_mean.ap_at_r"] = 2 * d

    out = paired_stats(arrays, TOY_LABELS, n_resamples=200)
    c2, c3 = out["comparisons"]["C2"], out["comparisons"]["C3"]

    assert c2["map_query_ci"] == c3["map_query_ci"]
    assert c2["map_class_ci"] == c3["map_class_ci"]
    assert c2["map_query_ci"][0] < c2["map_query_ci"][1]


def test_paired_stats_rejects_missing_method():
    arrays = {k: v for k, v in _toy_arrays().items() if not k.startswith("cls.")}
    with pytest.raises(ValueError, match=r"missing per-query arrays: \['cls.ap_at_r'"):
        paired_stats(arrays, TOY_LABELS, n_resamples=10)


# --- CLI ---------------------------------------------------------------------

PASSED = {f"V{i}": {"status": "pass", "detail": ""} for i in range(1, 9)}


def _fake_cub(root: Path, eval_labels: np.ndarray) -> None:
    """CUB metadata files only. Train classes 1 and 2 come first."""
    cub = root / "cub" / "CUB_200_2011"
    cub.mkdir(parents=True)
    labels = np.concatenate([[1, 2, 1], eval_labels])
    ids = range(1, len(labels) + 1)
    (cub / "images.txt").write_text("".join(f"{i} img{i}.jpg\n" for i in ids))
    (cub / "image_class_labels.txt").write_text(
        "".join(f"{i} {c}\n" for i, c in zip(ids, labels, strict=True))
    )


def _fake_run(root: Path, **run_json_overrides) -> Path:
    run = root / "run"
    run.mkdir()
    np.savez(run / PER_QUERY, allow_pickle=False, **_toy_arrays())
    log = {
        "config": {"data_root": str(root)},
        "run_info": {"git_commit": "0" * 40},
        "bootstrap_seeds": dict(BOOTSTRAP_SEEDS),
        "checks": PASSED,
    } | run_json_overrides
    (run / RUN_JSON).write_text(json.dumps(log))
    return run


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_main_end_to_end(tmp_path, capsys):
    _fake_cub(tmp_path, TOY_LABELS)
    run = _fake_run(tmp_path)
    out = tmp_path / "stats.json"

    log = main(["--run", str(run), "--out", str(out)])

    saved = json.loads(out.read_text())
    assert saved == json.loads(json.dumps(log))
    config = saved["config"]
    assert config["bootstrap_seeds"] == {"query": 0, "class_cluster": 1}
    assert config["n_resamples"] == N_RESAMPLES == 10_000
    assert config["alpha"] == 0.05
    assert config["ci_percentiles"] == [2.5, 97.5]
    assert config["data_root"] == str(tmp_path)
    assert [c["id"] for c in config["comparisons"]] == ["C1", "C2", "C3"]
    assert saved["inputs"] == {
        "run_json_sha256": _sha256(run / RUN_JSON),
        "per_query_sha256": _sha256(run / PER_QUERY),
        "run_git_commit": "0" * 40,
        "n_queries": Q,
        "n_classes": 4,
    }
    assert "git_commit" in saved["run_info"]

    want = paired_stats(_toy_arrays(), TOY_LABELS, n_resamples=N_RESAMPLES)
    assert saved["comparisons"] == json.loads(json.dumps(want["comparisons"]))
    assert saved["strongest_baseline"] == ["mean"]
    assert "C1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "case, error, message",
    [
        ("pending_check", ValueError, r"validity checks not passed: \['V8'\]"),
        ("missing_check", ValueError, r"validity checks not passed: \['V8'\]"),
        ("other_seeds", ValueError, r"bootstrap seeds in run.json"),
        ("label_count", ValueError, r"5 eval labels but 24 queries"),
        ("r_mismatch", ValueError, r"R from the CUB labels differs"),
        ("out_exists", FileExistsError, r"already exists"),
        ("no_run_json", FileNotFoundError, r"unfinished run"),
    ],
)
def test_main_refuses(tmp_path, case, error, message):
    labels = TOY_LABELS
    overrides: dict = {}
    if case == "pending_check":
        overrides["checks"] = PASSED | {"V8": {"status": "pending", "detail": ""}}
    elif case == "missing_check":
        overrides["checks"] = {k: v for k, v in PASSED.items() if k != "V8"}
    elif case == "other_seeds":
        overrides["bootstrap_seeds"] = {"query": 1, "class_cluster": 0}
    elif case == "label_count":
        labels = TOY_LABELS[:5]
    elif case == "r_mismatch":
        # Same count, but one class has 7 images and another 5.
        labels = TOY_LABELS.copy()
        labels[6] = 101
    _fake_cub(tmp_path, labels)
    run = _fake_run(tmp_path, **overrides)
    out = tmp_path / "stats.json"
    if case == "out_exists":
        out.write_text("{}")
    if case == "no_run_json":
        (run / RUN_JSON).unlink()

    with pytest.raises(error, match=message):
        main(["--run", str(run), "--out", str(out)])


def test_main_on_a_real_runner_output(tmp_path):
    # The runner's own files (fake features, perfect retrieval), run twice so
    # the rerun check passes. Every method hits every query: b = c = 0.
    root = _fake_run_root(tmp_path)
    common = ["--data-root", str(root), "--cache", str(root / "cache")]
    run_main(["--out", str(root / "a"), *common], expected=FAKE_EXPECTED)
    run_main(
        ["--out", str(root / "b"), *common, "--compare-with", str(root / "a")],
        expected=FAKE_EXPECTED,
    )

    log = main(["--run", str(root / "b"), "--out", str(tmp_path / "s.json")])

    for comparison in COMPARISONS:
        result = log["comparisons"][comparison.id]
        assert (result["b_count"], result["c_count"], result["p"]) == (0, 0, 1.0)
        assert result["r1_class_ci"] == [0.0, 0.0]
    assert log["inputs"]["n_queries"] == 12
    assert log["inputs"]["n_classes"] == 3


# --- Real CUB metadata (no features, no metrics) -----------------------------


@pytest.mark.slow
def test_cub_eval_labels_on_real_metadata():
    data_root = os.environ.get("RETRIEVAL_DATA_ROOT")
    if data_root is None:
        pytest.skip("RETRIEVAL_DATA_ROOT is not set")
    labels = cub_eval_labels(Path(data_root))
    assert labels.shape == (5924,)
    assert np.array_equal(np.unique(labels), np.arange(101, 201))
    # Eval rows are contiguous in CubMeta order, so labels never decrease.
    assert np.all(np.diff(labels) >= 0)
