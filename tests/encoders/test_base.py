import pytest
import torch

from retrieval.encoders.base import grid_size, split_tokens


@pytest.mark.parametrize(
    "image_size, patch_size, expected",
    [
        pytest.param(256, 16, 16, id="dinov3_256"),
        pytest.param(224, 16, 14, id="dinov3_224"),
        pytest.param(224, 14, 16, id="dinov2_224"),
    ],
)
def test_grid_size(image_size: int, patch_size: int, expected: int) -> None:
    assert grid_size(image_size, patch_size) == expected


@pytest.mark.parametrize(
    "image_size, patch_size, match",
    [
        pytest.param(
            250,
            16,
            r"image_size 250 is not a multiple of patch_size 16",
            id="not_multiple",
        ),
        pytest.param(0, 16, r"must be positive, got 0 and 16", id="zero"),
    ],
)
def test_grid_size_rejects(image_size: int, patch_size: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        grid_size(image_size, patch_size)


def _numbered_tokens(n: int, num_tokens: int, u: int) -> torch.Tensor:
    """(N, T, U): every entry of token t equals t, so each output value names its token."""
    tokens = torch.arange(num_tokens, dtype=torch.float32)
    return tokens[None, :, None].expand(n, num_tokens, u)


@pytest.mark.parametrize(
    "num_registers, expected_grid",
    [
        # 1 CLS + 4 registers, so patch tokens are 5, 6, 7, 8 (row-major):
        # row 0 = [5, 6], row 1 = [7, 8]
        pytest.param(4, [[5.0, 6.0], [7.0, 8.0]], id="dinov3_4_registers"),
        # no registers (plain DINOv2): patch tokens are 1, 2, 3, 4
        pytest.param(0, [[1.0, 2.0], [3.0, 4.0]], id="no_registers"),
    ],
)
def test_split_tokens_layout(
    num_registers: int, expected_grid: list[list[float]]
) -> None:
    hidden = _numbered_tokens(n=3, num_tokens=1 + num_registers + 4, u=5)
    cls, patches = split_tokens(hidden, num_registers=num_registers, grid=2)
    assert cls.shape == (3, 5)
    assert patches.shape == (3, 2, 2, 5)
    assert torch.all(cls == 0)  # CLS is token 0
    expected = torch.tensor(expected_grid)[None, :, :, None].expand(3, 2, 2, 5)
    torch.testing.assert_close(patches, expected, rtol=0, atol=0)


def test_split_tokens_rejects_wrong_token_count() -> None:
    hidden = torch.zeros(1, 10, 5)  # 1 + 4 + 2*2 = 9 expected
    with pytest.raises(ValueError, match=r"expected 9 tokens .*, got 10"):
        split_tokens(hidden, num_registers=4, grid=2)
