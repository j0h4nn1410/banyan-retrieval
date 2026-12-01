"""Exact nearest-neighbour search by dot product."""

import numpy as np
import torch
from numpy.typing import NDArray


def _check_rows(x: torch.Tensor, name: str) -> None:
    """Raise ValueError unless x is a 2-D float32 tensor."""
    if x.ndim != 2:
        raise ValueError(f"{name} has {x.ndim} dimensions, expected 2")

    if x.dtype != torch.float32:
        raise ValueError(f"{name} must be float32, got {x.dtype}")


def exact_search(
    queries: torch.Tensor, gallery: torch.Tensor, k: int
) -> NDArray[np.int64]:
    """Return the k best gallery positions for each query, best first.

    Every query is scored against every gallery row by dot product. With
    L2-normalised rows, the dot product is the cosine similarity. Rows are
    ranked with a stable sort, so when two scores are equal, the lower
    gallery position comes first. ``torch.topk`` is not used because it does
    not guarantee an order for equal scores.

    Args:
        queries: (Q, D) float32, L2-normalised rows.
        gallery: (N, D) float32, L2-normalised rows.
        k: number of results per query, 1 <= k <= N.

    Returns:
        (Q, k) int64 NumPy array of gallery positions (row numbers).

    Raises:
        ValueError: if an input is not 2-D float32, the widths differ, or k is
            out of range.
    """
    _check_rows(queries, "queries")
    _check_rows(gallery, "gallery")

    if queries.shape[1] != gallery.shape[1]:
        raise ValueError(
            f"queries have width {queries.shape[1]} "
            f"but gallery has width {gallery.shape[1]}"
        )

    n = gallery.shape[0]
    if k < 1 or k > n:
        raise ValueError(f"k must be in [1, {n}], got {k}")

    # (Q, D) @ (D, N) -> (Q, N): scores[i, j] = similarity of query i and row j.
    scores = queries @ gallery.T

    # Stable: equal scores keep gallery order, so ties are reproducible.
    order = torch.sort(scores, dim=1, descending=True, stable=True).indices

    # Everything after the search (labels, metrics) is NumPy. NumPy reads
    # only CPU memory, hence .cpu(). Sort indices are already int64.
    return order[:, :k].cpu().numpy()
