"""Retrieval metrics calculated from ranked label lists.

Every function returns one value per query, so that the
paired statistics (McNemar on hit@1, bootstrap over queries)
can be computed later. Average the result yourself to get the
headline number.
"""

import numpy as np
from numpy.typing import NDArray


def hit_at_k(
    ranked_labels: NDArray[np.int64], query_labels: NDArray[np.int64], k: int
) -> NDArray[np.bool_]:
    """Whether each query's label appears in its top-k retrieved labels.

    Recall@K in the deep-metric-learning sense is ``hit_at_k(...).mean()``.
    Note: this is a hit rate, not information-retrieval recall.

    Args:
        ranked_labels: (Q, K') labels of retrieved gallery items, best first.
        query_labels: (Q,) label of each query.
        k: number of top results to check, 1 <= k <= K'.

    Returns:
        (Q,) bool, True where a matching label is in the top k.

    Raises:
        ValueError: if an input has the wrong number of dimensions, Q differs
        between inputs, or k is out of range
    """
    if query_labels.ndim != 1:
        raise ValueError(f"query_labels has {query_labels.ndim} dimensions, expected 1")

    if ranked_labels.ndim != 2:
        raise ValueError(
            f"ranked_labels has {ranked_labels.ndim} dimensions, expected 2"
        )

    if ranked_labels.shape[0] != query_labels.shape[0]:
        raise ValueError(
            f"ranked_labels has {ranked_labels.shape[0]} rows but "
            f"query_labels has {query_labels.shape[0]} entries"
        )

    if k < 1 or k > ranked_labels.shape[1]:
        raise ValueError(f"k must be in [1, {ranked_labels.shape[1]}], got {k}")

    top = ranked_labels[:, :k]

    return (top == query_labels[:, None]).any(axis=1)
