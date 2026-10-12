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


def drop_self(
    ranked_idx: NDArray[np.int64],
    query_ids: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Removes each query's own gallery id from its ranked results.

    Self is removed by id, wherever it sits in the row. If a row does not
    contain self (e.g. approximate search missed it), its last entry, the
    weakest match, is dropped instead, so every row keeps exactly K results.

    Each row of ranked_idx is assumed to contain no repeated ids. The search
    guarantees this, so it is not checked.

    Args:
        ranked_idx: (Q, K+1) gallery ids of the retrieved items, best first.
        query_ids: (Q,) gallery id of each query.

    Returns:
        (Q, K) int64 gallery ids with self removed, ranks in original order.

    Raises:
        ValueError: if an input has the wrong number of dimensions, Q differs
            between inputs, or ranked_idx has fewer than 2 columns.
    """
    if ranked_idx.ndim != 2:
        raise ValueError(f"ranked_idx has {ranked_idx.ndim} dimensions, expected 2")

    if query_ids.ndim != 1:
        raise ValueError(f"query_ids has {query_ids.ndim} dimensions, expected 1")

    if ranked_idx.shape[0] != query_ids.shape[0]:
        raise ValueError(
            f"ranked_idx has {ranked_idx.shape[0]} rows but "
            f"query_ids has {query_ids.shape[0]} entries"
        )

    if ranked_idx.shape[1] < 2:
        raise ValueError(
            f"ranked_idx must have at least 2 columns, got {ranked_idx.shape[1]}"
        )

    # (Q, K+1) bool, new array so writing into it never touches ranked_idx.
    is_self = ranked_idx == query_ids[:, None]
    # Rows without self lose their last entry, so every row loses exactly one.
    is_self[~is_self.any(axis=1), -1] = True

    # Boolean indexing flattens row by row; the reshape needs one drop per row.
    kept = ranked_idx[~is_self]
    return kept.reshape(ranked_idx.shape[0], ranked_idx.shape[1] - 1)
