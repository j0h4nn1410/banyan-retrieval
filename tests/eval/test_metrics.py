"""Tests for retrieval.eval.metrics. Expected values are worked out manually."""

import numpy as np
import pytest

from retrieval.eval.metrics import (
    ap_at_r,
    count_relevant,
    drop_self,
    hit_at_k,
)

# Two queries: query 0 is species 0, query 1 is species 1.
# Each row is the species labels of the retrieved images, best match first.
QUERY_LABELS = np.array([0, 1])
RANKED = np.array(
    [
        [1, 0, 1, 0],  # query 0: first species-0 image is at rank 2
        [0, 0, 0, 1],  # query 1: first species-1 image is at rank 4
    ]
)


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1, [False, False]),  # neither rank-1 image matches
        (2, [True, False]),  # query 0 hits at rank 2
        (3, [True, False]),
        (4, [True, True]),  # query 1 hits at rank 4
    ],
)
def test_hit_at_k_toy(k, expected):
    np.testing.assert_array_equal(hit_at_k(RANKED, QUERY_LABELS, k), expected)


def test_recall_at_k_is_mean_of_hits():
    assert hit_at_k(RANKED, QUERY_LABELS, 2).mean() == 0.5


def test_hit_at_k_returns_one_bool_per_query():
    out = hit_at_k(RANKED, QUERY_LABELS, 1)
    assert out.shape == (2,)
    assert out.dtype == bool


@pytest.mark.parametrize("k", [0, 5])
def test_hit_at_k_rejects_bad_k(k):
    with pytest.raises(ValueError, match="k must"):
        hit_at_k(RANKED, QUERY_LABELS, k)


def test_hit_at_k_rejects_mismatched_query_count():
    with pytest.raises(ValueError, match="entries"):
        hit_at_k(RANKED, np.array([0, 1, 2]), 1)


def test_hit_at_k_rejects_1d_ranked_labels():
    with pytest.raises(ValueError, match="dimensions"):
        hit_at_k(np.array([1, 0, 1, 0]), np.array([0]), 1)


def test_hit_at_k_rejects_2d_query_labels():
    with pytest.raises(ValueError, match="dimensions"):
        hit_at_k(np.array([[0, 1, 1, 1]]), np.array([[0, 1]]), 1)


def test_count_relevant_rejects_non_1d_query_labels():
    with pytest.raises(ValueError, match=r"query_labels has \d+ dimensions"):
        count_relevant(np.array([[0, 1, 3]]), np.array([1, 0, 3, 0, 0, 1, 2, 1]), True)


def test_count_relevant_reject_non_1d_gallery_labels():
    with pytest.raises(ValueError, match=r"gallery_labels has \d+ dimensions"):
        count_relevant(
            np.array([1, 0, 3]),
            np.array([[1, 2, 2, 0, 1, 0, 1], [0, 0, 3, 1, 3, 2, 2]]),
            True,
        )


@pytest.mark.parametrize(
    ("query", "gallery", "in_gallery"),
    [
        # label 2: 1 in gallery - 1 (self) = 0
        ([0, 0, 2], [0, 0, 2], True),
        # label 9 above every gallery label
        ([9], [0, 1], False),
        # label 1 in a gap between 0 and 2
        ([1], [0, 2], False),
    ],
)
def test_count_relevant_rejects_query_with_no_relevant_items(
    query, gallery, in_gallery
):
    with pytest.raises(ValueError, match="no relevant items"):
        count_relevant(
            np.array(query, dtype=np.int64),
            np.array(gallery, dtype=np.int64),
            in_gallery,
        )


@pytest.mark.parametrize(
    ("query", "gallery", "in_gallery", "expected"),
    [
        # label 0: 3 in gallery - 1 (self) = 2; label 1: 2 - 1 = 1
        ([0, 0, 0, 1, 1], [0, 0, 0, 1, 1], True, [2, 2, 2, 1, 1]),
        # queries are separate images, nothing to subtract: 3 and 2
        ([0, 0, 0, 1, 1], [0, 0, 0, 1, 1], False, [3, 3, 3, 2, 2]),
        # label 1: 2 matches; label 0: 3 matches
        ([1, 0], [0, 0, 0, 1, 1], False, [2, 3]),
        # -1 from the gallery matches no query, hence ignored
        ([0, 1], [0, 0, 1, 1, -1, -1, -1], False, [2, 2]),
    ],
)
def test_count_relevant_toy(query, gallery, in_gallery, expected):
    out = count_relevant(
        np.array(query, dtype=np.int64), np.array(gallery, dtype=np.int64), in_gallery
    )
    np.testing.assert_array_equal(out, expected)


def test_count_relevant_returns_one_int_per_query():
    out = count_relevant(
        np.array([1, 0, 2], dtype=np.int64),
        np.array([0, 0, 1, 2, 2, 2], dtype=np.int64),
        False,
    )
    assert out.shape == (3,)
    assert out.dtype == np.int64


def _i64(x):
    return np.array(x, dtype=np.int64)


@pytest.mark.parametrize(
    ("ranked", "query_ids", "expected"),
    [
        # a: row 0: self (0) at rank 1 -> [3, 4].
        #    row 1: self (1) at rank 2, an exact duplicate (2) tied with it and sorted
        #           first -> remove only the 1, keep order -> [2, 4].
        #    row 2: id 2 absent -> drop last (0) -> [3, 4].
        ([[0, 3, 4], [2, 1, 4], [3, 4, 0]], [0, 1, 2], [[3, 4], [2, 4], [3, 4]]),
        # b: self (5) at the last rank -> [7, 8].
        ([[7, 8, 5]], [5], [[7, 8]]),
        # c: smallest valid input, K+1 = 2 -> K = 1; self (5) last -> [6].
        ([[6, 5]], [5], [[6]]),
        # d: self (5) absent, K = 1 -> drop last (7) -> [6].
        ([[6, 7]], [5], [[6]]),
    ],
)
def test_drop_self_toy(ranked, query_ids, expected):
    out = drop_self(_i64(ranked), _i64(query_ids))
    np.testing.assert_array_equal(out, _i64(expected))


@pytest.mark.parametrize(
    ("ranked", "query_ids", "match"),
    [
        ([0, 1, 2], [0], r"ranked_idx has \d+ dimensions"),
        ([[0, 1]], [[0]], r"query_ids has \d+ dimensions"),
    ],
)
def test_drop_self_rejects_bad_dimensions(ranked, query_ids, match):
    with pytest.raises(ValueError, match=match):
        drop_self(_i64(ranked), _i64(query_ids))


def test_drop_self_rejects_mismatched_query_count():
    # 2 rows in ranked, 3 query ids.
    with pytest.raises(ValueError, match="entries"):
        drop_self(_i64([[0, 1], [2, 3]]), _i64([0, 1, 2]))


def test_drop_self_rejects_too_few_columns():
    # 1 column: removing one would leave K = 0.
    with pytest.raises(ValueError, match="at least 2 columns"):
        drop_self(_i64([[0], [1]]), _i64([0, 1]))


def test_drop_self_returns_q_by_k_int():
    # Case a: Q = 3 rows, K + 1 = 3 columns -> (3, 2).
    out = drop_self(_i64([[0, 3, 4], [2, 1, 4], [3, 4, 0]]), _i64([0, 1, 2]))
    assert out.shape == (3, 2)
    assert out.dtype == np.int64


def test_drop_self_does_not_modify_input():
    # Case a includes a self-absent row, where in-place edits are most tempting.
    ranked = _i64([[0, 3, 4], [2, 1, 4], [3, 4, 0]])
    before = ranked.copy()
    drop_self(ranked, _i64([0, 1, 2]))
    np.testing.assert_array_equal(ranked, before)


@pytest.mark.parametrize(
    ("ranked", "query", "r", "expected"),
    [
        # a: R = 3, top 3 = [0, 1, 0] -> rel [1, 0, 1].
        #    P(1) = 1/1, P(3) = 2/3 -> (1 + 2/3) / 3 = 5/9. The 0 at rank 4 is after R:
        #    ignored. Without the rank mask: 29/36. Dividing by hits: 5/6.
        ([0, 1, 0, 0, 1], 0, 3, 5 / 9),
        # b: R = 2, top 2 = [1, 1] -> rel [1, 1]. (1/1 + 2/2) / 2 = 1 (perfect).
        ([1, 1, 0], 1, 2, 1.0),
        # c: R = 2, top 2 = [0, 1], query 2 -> rel [0, 0] -> 0. The 2s at ranks 3-4
        #    are after R, so hit@4 is True but AP@R is 0. Without the mask: 5/12.
        ([0, 1, 2, 2], 2, 2, 0.0),
        # d: R = 1, rank 1 is a hit -> 1/1 / 1 = 1 (same as hit@1).
        ([3, 0], 3, 1, 1.0),
        # e: R = 3, rel [1, 1, 0]. P(1) = 1, P(2) = 2/2 -> (1 + 1) / 3 = 2/3.
        ([0, 0, 1], 0, 3, 2 / 3),
        # f: R = 3, rel [0, 1, 1]. P(2) = 1/2, P(3) = 2/3 -> (1/2 + 2/3) / 3 = 7/18.
        #    Same hits as e in a worse order; R-precision gives 2/3 for both.
        ([1, 0, 0], 0, 3, 7 / 18),
        # g: R = 3, rel [0, 0, 1]. P(3) = 1/3 -> (1/3) / 3 = 1/9. Dividing by hits: 1/3.
        ([1, 1, 0], 0, 3, 1 / 9),
    ],
)
def test_ap_at_r_toy(ranked, query, r, expected):
    out = ap_at_r(_i64([ranked]), _i64([query]), _i64([r]))
    np.testing.assert_allclose(out, [expected])


def test_ap_at_r_varying_r_per_row():
    # Row 0: R = 3, rel [1, 0, 1] in the window -> (1 + 2/3) / 3 = 5/9.
    # Row 1: R = 2, rel [1, 1] -> (1 + 1) / 2 = 1.
    # Row 2: R = 1, rel [1] -> 1/1 / 1 = 1. Without the rank mask: 2.1 (above 1).
    out = ap_at_r(
        _i64([[0, 1, 0, 0, 1], [1, 1, 0, 0, 0], [2, 0, 1, 2, 2]]),
        _i64([0, 1, 2]),
        _i64([3, 2, 1]),
    )
    np.testing.assert_allclose(out, [5 / 9, 1.0, 1.0])


def test_ap_at_r_returns_one_float_per_query():
    # Q = 3 rows -> shape (3,), float64.
    out = ap_at_r(
        _i64([[0, 1, 0, 0, 1], [1, 1, 0, 0, 0], [2, 0, 1, 2, 2]]),
        _i64([0, 1, 2]),
        _i64([3, 2, 1]),
    )
    assert out.shape == (3,)
    assert out.dtype == np.float64


@pytest.mark.parametrize(
    ("ranked", "query", "r", "match"),
    [
        ([0, 1, 0], [0], [1], r"ranked_labels has \d+ dimensions"),
        ([[0, 1, 0]], [[0]], [1], r"query_labels has \d+ dimensions"),
        ([[0, 1, 0]], [0], [[1]], r"r_counts has \d+ dimensions"),
    ],
)
def test_ap_at_r_rejects_bad_dimensions(ranked, query, r, match):
    with pytest.raises(ValueError, match=match):
        ap_at_r(_i64(ranked), _i64(query), _i64(r))


@pytest.mark.parametrize(
    ("query", "r", "match"),
    [
        # 2 rows in ranked, 3 query labels.
        ([0, 1, 0], [1, 1], r"query_labels has \d+ entries"),
        # 2 rows in ranked, 3 r_counts.
        ([0, 1], [1, 1, 1], r"r_counts has \d+ entries"),
    ],
)
def test_ap_at_r_rejects_mismatched_query_count(query, r, match):
    with pytest.raises(ValueError, match=match):
        ap_at_r(_i64([[0, 1], [1, 0]]), _i64(query), _i64(r))


def test_ap_at_r_rejects_r_below_one():
    # Query 1 has R = 0: AP@R would divide by zero.
    with pytest.raises(ValueError, match=r"r_counts must be >= 1.*\[1\]"):
        ap_at_r(_i64([[0, 1], [1, 0]]), _i64([0, 1]), _i64([1, 0]))


def test_ap_at_r_rejects_too_few_columns():
    # K = 2 columns but R = 3: the top-R window does not fit.
    with pytest.raises(ValueError, match=r"largest R is \d+"):
        ap_at_r(_i64([[0, 1]]), _i64([0]), _i64([3]))


def test_map_at_r_end_to_end():
    # Gallery labels: 5 images, class 0 has 3, class 1 has 2. Every image is a query.
    gallery = _i64([0, 0, 0, 1, 1])
    query_ids = _i64([0, 1, 2, 3, 4])
    ranked_idx = _i64([[0, 1, 3], [1, 3, 2], [2, 0, 1], [3, 4, 0], [0, 4, 3]])

    # R = class size minus the query itself: [2, 2, 2, 1, 1].
    r = count_relevant(gallery, gallery, True)
    # Self removed: [[1, 3], [3, 2], [0, 1], [4, 0], [0, 3]].
    kept = drop_self(ranked_idx, query_ids)
    # Labels of the kept ids: [[0, 1], [1, 0], [0, 0], [1, 0], [0, 1]].
    labels = gallery[kept]

    out = ap_at_r(labels, gallery, r)
    # q0: rel [1, 0] -> 1/1 / 2 = 1/2.   q1: rel [0, 1] -> (1/2) / 2 = 1/4.
    # q2: rel [1, 1] -> (1 + 1) / 2 = 1. q3: R = 1, rel [1] -> 1.
    # q4: R = 1, rel [0] -> 0 (the hit at rank 2 is after R).
    np.testing.assert_allclose(out, [1 / 2, 1 / 4, 1.0, 1.0, 0.0])
    # mAP@R = (0.5 + 0.25 + 1 + 1 + 0) / 5 = 0.55.
    np.testing.assert_allclose(out.mean(), 0.55)
