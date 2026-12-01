import pytest
import torch

from retrieval.postprocess import (
    Standardiser,
    fit_standardiser,
    l2_normalise,
    postprocess,
    standardise,
)


def test_fit_standardiser_hand_computed() -> None:
    # column 0: values 1 and 3 -> mean 2; population std sqrt((1 + 1) / 2) = 1
    #   (the sample std, dividing by N - 1, would be sqrt(2) = 1.414)
    # column 1: constant 10 -> mean 10; std 0, raised to the floor 1e-6
    x_train = torch.tensor([[1.0, 10.0], [3.0, 10.0]])
    stats = fit_standardiser(x_train)
    assert torch.equal(stats.mean, torch.tensor([2.0, 10.0]))
    assert torch.equal(stats.std, torch.tensor([1.0, 1e-6]))


def test_standardise_hand_computed() -> None:
    # (3 - 2) / 0.5 = 2 and (18 - 10) / 4 = 2
    stats = Standardiser(mean=torch.tensor([2.0, 10.0]), std=torch.tensor([0.5, 4.0]))
    x = torch.tensor([[3.0, 18.0]])
    assert torch.equal(standardise(x, stats), torch.tensor([[2.0, 2.0]]))


def test_standardise_constant_dimension_gives_zero() -> None:
    # column 1 is constant: (10 - 10) / 1e-6 = 0. Without the floor: 0 / 0 = nan
    x_train = torch.tensor([[1.0, 10.0], [3.0, 10.0]])
    z = standardise(x_train, fit_standardiser(x_train))
    assert torch.equal(z, torch.tensor([[-1.0, 0.0], [1.0, 0.0]]))


def test_standardised_train_rows_have_mean_0_std_1() -> None:
    # 50 rows, 8 dimensions, each dimension with its own scale and offset
    gen = torch.Generator().manual_seed(0)
    x_train = torch.randn(50, 8, generator=gen) * torch.arange(1.0, 9.0) + 100.0
    z = standardise(x_train, fit_standardiser(x_train))
    # float32 keeps about 7 significant digits, so values near 100 carry
    # rounding errors of about 1e-5: allow 1e-4
    torch.testing.assert_close(z.mean(dim=0), torch.zeros(8), atol=1e-4, rtol=0)
    torch.testing.assert_close(
        z.std(dim=0, correction=0), torch.ones(8), atol=1e-4, rtol=0
    )


def test_l2_normalise_hand_computed() -> None:
    # row 0 has length sqrt(9 + 16) = 5 -> (0.6, 0.8)
    # row 1 has length 0 -> divided by the floor 1e-12, stays (0, 0), no nan
    z = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    expected = torch.tensor([[0.6, 0.8], [0.0, 0.0]])
    assert torch.equal(l2_normalise(z), expected)


def test_postprocess_hand_computed() -> None:
    # standardise: (3.5 - 2) / 0.5 = 3 and (26 - 10) / 4 = 4
    # then L2: length 5 -> (0.6, 0.8)
    stats = Standardiser(mean=torch.tensor([2.0, 10.0]), std=torch.tensor([0.5, 4.0]))
    x = torch.tensor([[3.5, 26.0]])
    assert torch.equal(postprocess(x, stats), torch.tensor([[0.6, 0.8]]))


def test_postprocess_rows_have_unit_length() -> None:
    # stats from "train" rows, applied to differently distributed "eval" rows
    gen = torch.Generator().manual_seed(0)
    x_train = torch.randn(40, 6, generator=gen) * 3.0 + 5.0
    x_eval = torch.randn(30, 6, generator=gen) * 7.0 - 2.0
    y = postprocess(x_eval, fit_standardiser(x_train))
    assert y.shape == (30, 6)
    torch.testing.assert_close(y.norm(dim=1), torch.ones(30))


@pytest.mark.parametrize(
    "x_train, match",
    [
        pytest.param(torch.zeros(3), r"x_train has 1 dimensions", id="one_dim"),
        pytest.param(
            torch.zeros(2, 3, dtype=torch.float16),
            r"x_train must be float32",
            id="float16",
        ),
        pytest.param(torch.zeros(0, 3), r"x_train has 0 rows", id="no_rows"),
    ],
)
def test_fit_standardiser_rejects(x_train: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        fit_standardiser(x_train)


@pytest.mark.parametrize(
    "x, match",
    [
        pytest.param(torch.zeros(2), r"x has 1 dimensions", id="one_dim"),
        pytest.param(
            torch.zeros(1, 2, dtype=torch.float16),
            r"x must be float32",
            id="float16",
        ),
        pytest.param(
            torch.zeros(1, 3),
            r"x has width 3 but the statistics have width 2",
            id="wrong_width",
        ),
    ],
)
def test_standardise_rejects(x: torch.Tensor, match: str) -> None:
    stats = Standardiser(mean=torch.zeros(2), std=torch.ones(2))
    with pytest.raises(ValueError, match=match):
        standardise(x, stats)


@pytest.mark.parametrize(
    "z, match",
    [
        pytest.param(torch.zeros(2), r"z has 1 dimensions", id="one_dim"),
        pytest.param(
            torch.zeros(1, 2, dtype=torch.float16),
            r"z must be float32",
            id="float16",
        ),
    ],
)
def test_l2_normalise_rejects(z: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        l2_normalise(z)
