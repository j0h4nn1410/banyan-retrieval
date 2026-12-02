from collections.abc import Callable

import pytest
import torch

from retrieval.encoders.base import EncoderOutput
from retrieval.pooling import (
    POOLERS,
    binomial_pool,
    cls_mean_pool,
    cls_pool,
    kernel_pool,
    make_kernel_pooler,
    mean_pool,
)


def test_mean_pool_hand_computed() -> None:
    # one image, 2x2 grid, 2 numbers per patch
    patches = torch.tensor([[[[1.0, 10.0], [2.0, 20.0]], [[3.0, 30.0], [6.0, 60.0]]]])
    # (1 + 2 + 3 + 6) / 4 = 3 and (10 + 20 + 30 + 60) / 4 = 30
    assert torch.equal(mean_pool(patches), torch.tensor([[3.0, 30.0]]))


def test_mean_pool_keeps_images_separate() -> None:
    # image 0 is all ones, image 1 is all fives
    patches = torch.stack([torch.full((2, 2, 3), 1.0), torch.full((2, 2, 3), 5.0)])
    expected = torch.tensor([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0]])
    assert torch.equal(mean_pool(patches), expected)


@pytest.mark.parametrize(
    "row, col, expected",
    [
        pytest.param(1, 1, 4.0, id="centre"),
        pytest.param(0, 1, 2.0, id="edge"),
        pytest.param(0, 0, 1.0, id="corner"),
    ],
)
def test_binomial_pool_weights(row: int, col: int, expected: float) -> None:
    # 3x3 grid, all zero except one patch of 16, so the output is 16 * its weight
    patches = torch.zeros(1, 3, 3, 1)
    patches[0, row, col, 0] = 16.0
    assert torch.equal(binomial_pool(patches), torch.tensor([[expected]]))


def test_binomial_pool_of_constant_grid_is_that_constant() -> None:
    # the weights add to 1; two images also checks they stay separate
    patches = torch.stack([torch.full((4, 4, 2), 5.0), torch.full((4, 4, 2), 7.0)])
    expected = torch.tensor([[5.0, 5.0], [7.0, 7.0]])
    assert torch.equal(binomial_pool(patches), expected)


def _cls_mean_with_good_cls(patches: torch.Tensor) -> torch.Tensor:
    # a valid cls that matches the patches, so only the patches can fail
    cls = torch.zeros(patches.shape[0], patches.shape[-1])
    return cls_mean_pool(cls, patches)


@pytest.mark.parametrize(
    "pool",
    [
        pytest.param(mean_pool, id="mean"),
        pytest.param(binomial_pool, id="binomial"),
        pytest.param(_cls_mean_with_good_cls, id="cls_mean"),
    ],
)
@pytest.mark.parametrize(
    "patches, match",
    [
        pytest.param(torch.zeros(2, 2, 3), r"4 dimensions", id="three_dims"),
        pytest.param(
            torch.zeros(1, 2, 2, 3, dtype=torch.float16),
            r"must be float32",
            id="float16",
        ),
        pytest.param(torch.zeros(1, 2, 4, 3), r"must be square", id="not_square"),
    ],
)
def test_pool_rejects(
    pool: Callable[[torch.Tensor], torch.Tensor], patches: torch.Tensor, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        pool(patches)


def test_cls_pool_returns_cls_unchanged() -> None:
    cls = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert torch.equal(cls_pool(cls), cls)


def test_cls_mean_pool_hand_computed() -> None:
    # two images, 2x2 grid, U = 2
    cls = torch.tensor([[100.0, 200.0], [300.0, 400.0]])
    patches = torch.stack([torch.full((2, 2, 2), 1.0), torch.full((2, 2, 2), 5.0)])
    # each row: the 2 cls numbers first, then the 2 mean numbers
    expected = torch.tensor([[100.0, 200.0, 1.0, 1.0], [300.0, 400.0, 5.0, 5.0]])
    assert torch.equal(cls_mean_pool(cls, patches), expected)


def _cls_mean_with_good_patches(cls: torch.Tensor) -> torch.Tensor:
    # valid patches with 1 image and U = 3, so only cls can fail
    return cls_mean_pool(cls, torch.zeros(1, 2, 2, 3))


@pytest.mark.parametrize(
    "pool",
    [
        pytest.param(cls_pool, id="cls"),
        pytest.param(_cls_mean_with_good_patches, id="cls_mean"),
    ],
)
@pytest.mark.parametrize(
    "cls, match",
    [
        pytest.param(torch.zeros(3), r"cls has 1 dimensions", id="one_dim"),
        pytest.param(
            torch.zeros(1, 3, dtype=torch.float16),
            r"cls must be float32",
            id="float16",
        ),
    ],
)
def test_cls_rejects(
    pool: Callable[[torch.Tensor], torch.Tensor], cls: torch.Tensor, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        pool(cls)


@pytest.mark.parametrize(
    "cls, match",
    [
        pytest.param(torch.zeros(2, 3), r"cls has 2 images", id="image_count"),
        pytest.param(torch.zeros(1, 4), r"cls has width 4", id="width"),
    ],
)
def test_cls_mean_pool_rejects_mismatch(cls: torch.Tensor, match: str) -> None:
    patches = torch.zeros(1, 2, 2, 3)  # 1 image, U = 3
    with pytest.raises(ValueError, match=match):
        cls_mean_pool(cls, patches)


def test_poolers_names() -> None:
    assert set(POOLERS) == {"cls", "mean", "binomial", "cls_mean"}


@pytest.mark.parametrize(
    "name, expected",
    [
        pytest.param("cls", torch.tensor([[7.0, 8.0]]), id="cls"),
        pytest.param("mean", torch.tensor([[2.0, 2.0]]), id="mean"),
        pytest.param("binomial", torch.tensor([[4.5, 4.5]]), id="binomial"),
        pytest.param("cls_mean", torch.tensor([[7.0, 8.0, 2.0, 2.0]]), id="cls_mean"),
    ],
)
def test_poolers_use_the_right_tensor(name: str, expected: torch.Tensor) -> None:
    # 1 image, 3x3 grid, U = 2: all zero except the centre patch (18, 18)
    patches = torch.zeros(1, 3, 3, 2)
    patches[0, 1, 1] = 18.0
    # mean = 18 / 9 = 2; binomial centre weight = 4 / 16, so 18 * 0.25 = 4.5
    # cls (7, 8) differs from both, so a pooler that reads the wrong tensor fails
    out = EncoderOutput(cls=torch.tensor([[7.0, 8.0]]), patches=patches)
    assert torch.equal(POOLERS[name](out), expected)


# --- kernel_pool ----------------------------------------------------------


def test_kernel_pool_uniform_kernel_is_mean_pool() -> None:
    patches = torch.randn(3, 4, 4, 5, generator=torch.Generator().manual_seed(0))
    kernel = torch.full((4, 4, 5), 1.0 / 16)
    torch.testing.assert_close(kernel_pool(patches, kernel), mean_pool(patches))


def test_kernel_pool_binomial_kernel_is_binomial_pool() -> None:
    patches = torch.randn(3, 4, 4, 5, generator=torch.Generator().manual_seed(1))
    # C(3, r) * C(3, c) / 64, the same for every dimension
    vec = torch.tensor([1.0, 3.0, 3.0, 1.0])
    kernel = (torch.outer(vec, vec) / 64.0)[:, :, None].expand(4, 4, 5)
    torch.testing.assert_close(kernel_pool(patches, kernel), binomial_pool(patches))


def test_kernel_pool_hand_computed_per_dimension_weights() -> None:
    # 2 images, 2x2 grid, U = 2. Dimension 0 takes only the top-left patch;
    # dimension 1 takes 1x the top-right patch plus 2x the bottom-right patch.
    kernel = torch.zeros(2, 2, 2)
    kernel[0, 0, 0] = 1.0
    kernel[0, 1, 1] = 1.0
    kernel[1, 1, 1] = 2.0
    patches = torch.tensor(
        [
            [[[1.0, 10.0], [2.0, 20.0]], [[3.0, 30.0], [4.0, 40.0]]],
            [[[5.0, 50.0], [6.0, 60.0]], [[7.0, 70.0], [8.0, 80.0]]],
        ]
    )
    # image 0: dim 0 = 1; dim 1 = 20 + 2 * 40 = 100
    # image 1: dim 0 = 5; dim 1 = 60 + 2 * 80 = 220
    expected = torch.tensor([[1.0, 100.0], [5.0, 220.0]])
    assert torch.equal(kernel_pool(patches, kernel), expected)


def test_kernel_pool_does_not_normalise() -> None:
    # kernel of all 2s on a grid of all 1s: 4 cells * 2 = 8, not 1
    patches = torch.ones(1, 2, 2, 3)
    kernel = torch.full((2, 2, 3), 2.0)
    assert torch.equal(kernel_pool(patches, kernel), torch.full((1, 3), 8.0))


@pytest.mark.parametrize(
    "patches, match",
    [
        pytest.param(torch.zeros(2, 2, 3), r"4 dimensions", id="three_dims"),
        pytest.param(
            torch.zeros(1, 2, 2, 3, dtype=torch.float16),
            r"must be float32",
            id="float16",
        ),
        pytest.param(torch.zeros(1, 2, 4, 3), r"must be square", id="not_square"),
    ],
)
def test_kernel_pool_rejects_patches(patches: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kernel_pool(patches, torch.zeros(2, 2, 3))


@pytest.mark.parametrize(
    "kernel, match",
    [
        pytest.param(torch.zeros(2, 2), r"kernel has 2 dimensions", id="two_dims"),
        pytest.param(
            torch.zeros(2, 2, 3, dtype=torch.float64),
            r"kernel must be float32",
            id="float64",
        ),
        pytest.param(torch.zeros(2, 3, 3), r"kernel grid must be square", id="square"),
        pytest.param(torch.zeros(3, 3, 3), r"kernel has shape", id="grid_mismatch"),
        pytest.param(torch.zeros(2, 2, 4), r"kernel has shape", id="width_mismatch"),
    ],
)
def test_kernel_pool_rejects_kernel(kernel: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        kernel_pool(torch.zeros(1, 2, 2, 3), kernel)


def test_make_kernel_pooler_reads_the_patches() -> None:
    # 1 image, 3x3 grid, U = 2: all zero except the centre patch (18, 18)
    patches = torch.zeros(1, 3, 3, 2)
    patches[0, 1, 1] = 18.0
    kernel = torch.zeros(3, 3, 2)
    kernel[1, 1] = torch.tensor([0.5, 2.0])
    # cls (7, 8) differs from the result, so reading the wrong tensor fails
    out = EncoderOutput(cls=torch.tensor([[7.0, 8.0]]), patches=patches)
    pooler = make_kernel_pooler(kernel)
    assert torch.equal(pooler(out), torch.tensor([[9.0, 36.0]]))


@pytest.mark.parametrize(
    "kernel, match",
    [
        pytest.param(torch.zeros(2, 2), r"kernel has 2 dimensions", id="two_dims"),
        pytest.param(
            torch.zeros(2, 2, 3, dtype=torch.float16),
            r"kernel must be float32",
            id="float16",
        ),
        pytest.param(torch.zeros(2, 3, 3), r"kernel grid must be square", id="square"),
    ],
)
def test_make_kernel_pooler_rejects_kernel_at_once(
    kernel: torch.Tensor, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        make_kernel_pooler(kernel)


def test_kernel_pooler_is_not_a_training_free_method() -> None:
    assert "kernel" not in POOLERS
