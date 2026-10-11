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
            between inputs, or k is out of range.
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


def count_relevant(
    query_labels: NDArray[np.int64],
    gallery_labels: NDArray[np.int64],
    query_in_gallery: bool,
) -> NDArray[np.int64]:
    """Returns the number of gallery items sharing each query's label (R for AP@R).

    Args:
        query_labels: (Q,) label of each query.
        gallery_labels: (N,) label of each image in the gallery.
        query_in_gallery: bool, True if each query is also in the gallery; its own
            match is then subtracted.

    Returns:
        (Q,) consisting of the counts of relevant images from gallery for each query.

    Raises:
        ValueError: if an input is not 1-D or any query has no relevant gallery item.
    """

    if query_labels.ndim != 1:
        raise ValueError(f"query_labels has {query_labels.ndim} dimensions, expected 1")

    if gallery_labels.ndim != 1:
        raise ValueError(
            f"gallery_labels has {gallery_labels.ndim} dimensions, expected 1"
        )

    unique_labels, label_counts = np.unique(gallery_labels, return_counts=True)
    freq_labels = dict(zip(unique_labels, label_counts))

    count_list = []
    for query_label in query_labels:
        count_list.append(freq_labels.get(query_label, 0))

    counts = np.array(count_list, dtype=np.int64)
    if query_in_gallery:
        counts = counts - 1

    invalid_count_indices = np.flatnonzero(counts < 1)

    if invalid_count_indices.size != 0:
        raise ValueError(
            f"Query indices {invalid_count_indices.tolist()} have no relevant items in the gallery"
        )

    return counts
