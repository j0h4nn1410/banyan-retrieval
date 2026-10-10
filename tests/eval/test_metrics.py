"""Tests for retrieval.eval.metrics. Expected values are worked out manually."""

import numpy as np
import pytest

from retrieval.eval.metrics import hit_at_k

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
    with pytest.raises(ValueError):
        hit_at_k(RANKED, np.array([0, 1, 2]), 1)


def test_hit_at_k_rejects_1d_ranked_labels():
    with pytest.raises(ValueError, match="dimensions"):
        hit_at_k(np.array([1, 0, 1, 0]), np.array([0]), 1)


def test_hit_at_k_rejects_2d_query_labels():
    with pytest.raises(ValueError, match="dimensions"):
        hit_at_k(np.array([[0, 1, 1, 1]]), np.array([[0, 1]]), 1)
