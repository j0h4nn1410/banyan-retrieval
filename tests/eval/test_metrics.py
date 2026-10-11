"""Tests for retrieval.eval.metrics. Expected values are worked out manually."""

import numpy as np
import pytest

from retrieval.eval.metrics import count_relevant, hit_at_k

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
