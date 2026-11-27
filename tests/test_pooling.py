import pytest
import torch

from retrieval.pooling import mean_pool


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
def test_mean_pool_rejects(patches: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        mean_pool(patches)
