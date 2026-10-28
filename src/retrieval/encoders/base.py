from typing import NamedTuple, Protocol

import torch

from retrieval.encoders.transforms import TransformSpec


class EncoderOutput(NamedTuple):
    cls: torch.Tensor  # (N, U)
    patches: torch.Tensor  # (N, G, G, U)


class Encoder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def patch_size(self) -> int: ...

    @property
    def transform_spec(self) -> TransformSpec: ...

    def encode(self, pixels: torch.Tensor) -> EncoderOutput:
        """pixels (N, 3, H, W) float32 -> EncoderOutput"""
        ...


def grid_size(image_size: int, patch_size: int) -> int:
    """Patches per side: image_size // patch_size."""

    if image_size <= 0 or patch_size <= 0:
        raise ValueError(
            f"image_size and patch_size must be positive, got {image_size} and {patch_size}"
        )

    if image_size % patch_size != 0:
        raise ValueError(
            f"image_size {image_size} is not a multiple of patch_size {patch_size}"
        )

    return image_size // patch_size


def split_tokens(hidden: torch.Tensor, num_registers: int, grid: int) -> EncoderOutput:
    """hidden (N, T, U) -> cls (N, U), patches (N, G, G, U), row-major."""

    if hidden.ndim != 3:
        raise ValueError(f"hidden must have 3 dimensions (N, T, U), got {hidden.ndim}")

    expected = 1 + num_registers + grid * grid
    if hidden.shape[1] != expected:
        raise ValueError(
            f"expected {expected} tokens (1 CLS + {num_registers} registers + {grid}x{grid} patches), got {hidden.shape[1]}"
        )

    cls = hidden[:, 0]  # (N, U)

    n, _, u = hidden.shape
    patches = hidden[:, 1 + num_registers :].reshape(n, grid, grid, u)

    return EncoderOutput(cls, patches)
