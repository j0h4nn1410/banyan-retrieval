import math

import numpy as np
import pytest
import torch

from retrieval.eval.evaluate import evaluate
from retrieval.eval.metrics import ap_at_r, count_relevant, drop_self, hit_at_k
from retrieval.index.exact import exact_search
from retrieval.postprocess import fit_standardiser, postprocess

# Mean 0 and population std 1 in both dimensions, so standardising with these
# statistics leaves the eval rows unchanged.
IDENTITY_TRAIN = torch.tensor([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]])

TOY_DEGREES = [0, 10, 100, 90, 160, 200]
TOY_LABELS = [0, 0, 0, 1, 1, 1]


def _circle(degrees: list[float]) -> torch.Tensor:
    """Points on a circle of radius 2; length does not matter after L2."""
    rad = [math.radians(d) for d in degrees]
    return 2.0 * torch.tensor([[math.cos(a), math.sin(a)] for a in rad])


def test_evaluate_hand_computed():
    # Ranking is by angle gap. R = 2 per query, so only 2 results count.
    # Query 3 (90 deg, label 1): nearest are 2 (100 deg, label 0) then
    # 4 (160 deg, label 1) -> rel 0, 1 -> hit@1 0, hit@2 1, AP@R 1/2 * 1/2.
    labels = np.array(TOY_LABELS, dtype=np.int64)
    m = evaluate(IDENTITY_TRAIN, _circle(TOY_DEGREES), labels, ks=(1, 2))

    np.testing.assert_array_equal(m.r, [2, 2, 2, 2, 2, 2])
    np.testing.assert_array_equal(m.hit_at[1], [1, 1, 0, 0, 1, 1])
    np.testing.assert_array_equal(m.hit_at[2], [1, 1, 0, 1, 1, 1])
    np.testing.assert_allclose(m.ap_at_r, [0.5, 0.5, 0.0, 0.25, 0.5, 0.5])
    assert m.self_not_first == 0


def test_evaluate_matches_manual_pipeline():
    # Train and eval have different means and scales, so statistics fitted
    # on eval rows (or on both) would give a different ranking.
    g = torch.Generator().manual_seed(0)
    x_train = torch.randn(30, 8, generator=g) * 3 + 1
    x_eval = torch.randn(40, 8, generator=g) * 2 - 1
    labels = np.repeat(np.arange(4, dtype=np.int64), 10)

    m = evaluate(x_train, x_eval, labels)

    # 4 classes of 10 -> R = 9 -> depth 10.
    y = postprocess(x_eval, fit_standardiser(x_train))
    ids = np.arange(40, dtype=np.int64)
    ranked_labels = labels[drop_self(exact_search(y, y, k=10), ids)]
    r = count_relevant(labels, labels, query_in_gallery=True)

    assert set(m.hit_at) == {1, 2, 4, 8}
    for k in (1, 2, 4, 8):
        np.testing.assert_array_equal(m.hit_at[k], hit_at_k(ranked_labels, labels, k))
    np.testing.assert_array_equal(m.ap_at_r, ap_at_r(ranked_labels, labels, r))
    np.testing.assert_array_equal(m.r, r)


def test_evaluate_counts_self_not_first():
    # Rows 0 and 1 are identical but have different labels. Query 1 ties with
    # row 0; the lower position comes first, so self is at rank 2. After self
    # is removed, row 0 (label 0) is at rank 1: no hit for query 1 (label 1).
    x_eval = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.2]])
    labels = np.array([0, 1, 0, 1], dtype=np.int64)

    m = evaluate(IDENTITY_TRAIN, x_eval, labels, ks=(1,))

    assert m.self_not_first == 1
    np.testing.assert_array_equal(m.hit_at[1], [0, 0, 0, 0])


@pytest.mark.parametrize(
    "case, match",
    [
        ("labels_2d", r"eval_labels has 2 dimensions"),
        ("length_mismatch", r"x_eval has 6 rows but eval_labels has 5"),
        ("nan_in_train", r"x_train has non-finite"),
        ("inf_in_eval", r"x_eval has non-finite"),
    ],
)
def test_evaluate_rejects_bad_inputs(case, match):
    x_train = IDENTITY_TRAIN.clone()
    x_eval = _circle(TOY_DEGREES)
    labels = np.array(TOY_LABELS, dtype=np.int64)
    if case == "labels_2d":
        labels = labels[:, None]
    elif case == "length_mismatch":
        labels = labels[:5]
    elif case == "nan_in_train":
        x_train[0, 0] = float("nan")
    elif case == "inf_in_eval":
        x_eval[2, 1] = float("inf")

    with pytest.raises(ValueError, match=match):
        evaluate(x_train, x_eval, labels, ks=(1,))


def test_evaluate_rejects_zero_length_row():
    # Row 3 equals the train mean, so it standardises to the zero vector and
    # stays zero after L2 normalisation.
    x_eval = _circle(TOY_DEGREES)
    x_eval[3] = 0.0
    labels = np.array(TOY_LABELS, dtype=np.int64)

    with pytest.raises(ValueError, match=r"rows \[3\] do not have length 1"):
        evaluate(IDENTITY_TRAIN, x_eval, labels, ks=(1,))


def test_evaluate_rejects_missing_self():
    # R = 1 -> depth 2. Rows 0, 1, 2 are identical, so query 2 ties with rows
    # 0 and 1, which come first: its top 2 is [0, 1] and self is missing.
    x_eval = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    labels = np.array([0, 0, 1, 1], dtype=np.int64)

    with pytest.raises(ValueError, match=r"queries \[2\] are not in their own top 2"):
        evaluate(IDENTITY_TRAIN, x_eval, labels, ks=(1,))
