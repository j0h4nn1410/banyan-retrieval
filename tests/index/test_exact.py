import numpy as np
import pytest
import torch

from retrieval.index.exact import exact_search


def _unit_rows(n: int, d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    return x / x.norm(dim=1, keepdim=True)


def test_exact_search_hand_computed() -> None:
    gallery = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [-1.0, 0.0]])
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    # query 0 scores: [1.0, 0.0, 0.6, -1.0] -> order 0, 2, 1, 3
    # query 1 scores: [0.0, 1.0, 0.8, 0.0]  -> order 1, 2, 0, 3
    #   (positions 0 and 3 tie at 0.0: the lower position, 0, comes first)
    ranked = exact_search(queries, gallery, k=4)
    assert isinstance(ranked, np.ndarray)
    assert ranked.dtype == np.int64
    np.testing.assert_array_equal(ranked, [[0, 2, 1, 3], [1, 2, 0, 3]])


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        # equal scores: the lower gallery position comes first
        ([0.5, 0.9, 0.7, 0.9, 0.5, 0.9], [1, 3, 5, 2, 0, 4]),
        # 5,000 equal scores: the first 10 positions, in order
        ([1.0] * 5000, list(range(10))),
    ],
    ids=["mixed_scores", "many_ties"],
)
def test_exact_search_ties_keep_gallery_order(
    scores: list[float], expected: list[int]
) -> None:
    # D = 1 and query [[1.0]], so each score equals the gallery value exactly
    gallery = torch.tensor(scores).reshape(-1, 1)
    queries = torch.tensor([[1.0]])
    ranked = exact_search(queries, gallery, k=len(expected))
    np.testing.assert_array_equal(ranked, [expected])


def test_exact_search_matches_numpy_argsort() -> None:
    queries = _unit_rows(20, 8, seed=0)
    gallery = _unit_rows(50, 8, seed=1)
    ranked = exact_search(queries, gallery, k=10)

    scores = queries.numpy().astype(np.float64) @ gallery.numpy().astype(np.float64).T
    expected = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    assert ranked.shape == (20, 10)
    np.testing.assert_array_equal(ranked, expected)


def test_exact_search_query_finds_itself_first() -> None:
    x = _unit_rows(30, 16, seed=2)
    ranked = exact_search(x, x, k=5)
    np.testing.assert_array_equal(ranked[:, 0], np.arange(30))


@pytest.mark.parametrize(
    ("queries", "gallery", "k", "match"),
    [
        (torch.ones(3), torch.ones(4, 3), 1, r"queries has 1 dimensions"),
        (torch.ones(2, 3), torch.ones(4, 3, 1), 1, r"gallery has 3 dimensions"),
        (
            torch.ones(2, 3, dtype=torch.float64),
            torch.ones(4, 3),
            1,
            r"queries must be float32, got torch.float64",
        ),
        (
            torch.ones(2, 3),
            torch.ones(4, 3, dtype=torch.float16),
            1,
            r"gallery must be float32, got torch.float16",
        ),
        (
            torch.ones(2, 3),
            torch.ones(4, 5),
            1,
            r"queries have width 3 but gallery has width 5",
        ),
        (torch.ones(2, 3), torch.ones(4, 3), 0, r"k must be in \[1, 4\], got 0"),
        (torch.ones(2, 3), torch.ones(4, 3), 5, r"k must be in \[1, 4\], got 5"),
    ],
    ids=[
        "queries_1d",
        "gallery_3d",
        "queries_float64",
        "gallery_float16",
        "width_mismatch",
        "k_zero",
        "k_above_n",
    ],
)
def test_exact_search_rejects(
    queries: torch.Tensor, gallery: torch.Tensor, k: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        exact_search(queries, gallery, k)
