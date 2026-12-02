"""Per-query retrieval metrics for one embedding method.

The eval set is searched against itself: every eval image is a query, and the
gallery is the other eval images.
"""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from retrieval.eval.metrics import ap_at_r, count_relevant, drop_self, hit_at_k
from retrieval.index.exact import exact_search
from retrieval.postprocess import fit_standardiser, postprocess

KS = (1, 2, 4, 8)

# float32 rounding moves a row length by ~1e-7; a degenerate row has length 0.
UNIT_TOL = 1e-5


@dataclass(frozen=True)
class QueryMetrics:
    """Per-query results of one method; Q = number of eval images.

    hit_at: k -> (Q,) bool, True where a relevant image is in the top k.
    ap_at_r: (Q,) float64, AP@R per query.
    r: (Q,) int64, relevant gallery images per query (query excluded).
    self_not_first: number of queries whose rank-1 result is not the query
        itself (expected 0; a duplicate image can push self to rank 2).
    """

    hit_at: dict[int, NDArray[np.bool_]]
    ap_at_r: NDArray[np.float64]
    r: NDArray[np.int64]
    self_not_first: int


def evaluate(
    x_train: torch.Tensor,
    x_eval: torch.Tensor,
    eval_labels: NDArray[np.int64],
    ks: tuple[int, ...] = KS,
) -> QueryMetrics:
    """Post-process, search the eval set against itself, and score each query.

    Args:
        x_train: (N_train, D) float32 embeddings of train-class images. Used
            only to fit the standardiser.
        x_eval: (Q, D) float32 embeddings of eval-class images.
        eval_labels: (Q,) class label of each eval image.
        ks: cutoffs for hit@k.

    Returns:
        QueryMetrics with one value per query.

    Raises:
        ValueError: if the labels are not 1-D or do not match x_eval, an input
            has NaN or inf, a post-processed row does not have length 1, or a
            query is missing from its own results.
    """
    if eval_labels.ndim != 1:
        raise ValueError(f"eval_labels has {eval_labels.ndim} dimensions, expected 1")

    if x_eval.shape[0] != eval_labels.shape[0]:
        raise ValueError(
            f"x_eval has {x_eval.shape[0]} rows but eval_labels has "
            f"{eval_labels.shape[0]} entries"
        )

    # One NaN would spread through the mean and std into every row.
    for name, x in (("x_train", x_train), ("x_eval", x_eval)):
        if not torch.isfinite(x).all():
            raise ValueError(f"{name} has non-finite values")

    # Fit on train rows only. Eval rows must never reach the statistics.
    stats = fit_standardiser(x_train)
    y = postprocess(x_eval, stats)

    # A row equal to the train mean standardises to zero and stays zero after
    # L2. It would score 0 against everything and get an arbitrary ranking.
    lengths = y.norm(dim=1)
    bad = torch.nonzero((lengths - 1).abs() > UNIT_TOL).flatten().tolist()
    if bad:
        raise ValueError(f"post-processed rows {bad} do not have length 1")

    # +1 because each query also finds itself, which is dropped below.
    r = count_relevant(eval_labels, eval_labels, query_in_gallery=True)
    depth = max(int(r.max()), max(ks)) + 1
    ranked = exact_search(y, y, k=depth)

    # Query i is eval position i, so its own id is i.
    query_ids = np.arange(eval_labels.shape[0], dtype=np.int64)
    is_self = ranked == query_ids[:, None]

    # drop_self quietly drops the last column when self is absent. With exact
    # search that cannot happen unless something upstream is wrong.
    missing = np.flatnonzero(~is_self.any(axis=1)).tolist()
    if missing:
        raise ValueError(f"queries {missing} are not in their own top {depth}")

    # Not an error: a duplicate image ties with the query, and the stable sort
    # puts the lower position first.
    self_not_first = int((~is_self[:, 0]).sum())

    ranked_labels = eval_labels[drop_self(ranked, query_ids)]

    return QueryMetrics(
        hit_at={k: hit_at_k(ranked_labels, eval_labels, k) for k in ks},
        ap_at_r=ap_at_r(ranked_labels, eval_labels, r),
        r=r,
        self_not_first=self_not_first,
    )
