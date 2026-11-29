import math
from collections.abc import Callable

import torch

from retrieval.encoders.base import EncoderOutput


def _check_patches(patches: torch.Tensor) -> None:

    if patches.ndim != 4:
        raise ValueError(
            f"patches has {patches.ndim} dimensions, expected 4 dimensions"
        )

    if patches.dtype != torch.float32:
        raise ValueError(f"patches must be float32, got {patches.dtype}")

    if patches.shape[1] != patches.shape[2]:
        raise ValueError(
            f"grid must be square, got {patches.shape[1]}x{patches.shape[2]}"
        )


def _check_cls(cls: torch.Tensor) -> None:

    if cls.ndim != 2:
        raise ValueError(f"cls has {cls.ndim} dimensions, expected 2 dimensions")

    if cls.dtype != torch.float32:
        raise ValueError(f"cls must be float32, got {cls.dtype}")


def mean_pool(patches: torch.Tensor) -> torch.Tensor:
    """patches (N, G, G, U) float32 -> (N, U): the average of the G*G patch vectors"""

    _check_patches(patches)

    return patches.mean(dim=(1, 2))


def binomial_pool(patches: torch.Tensor) -> torch.Tensor:
    """patches (N, G, G, U) float32 -> (N, U): the weighted average (binomial pooling)
    of the G*G patch vectors"""

    _check_patches(patches)

    G = patches.shape[1]
    vec = torch.tensor(
        [math.comb(G - 1, k) for k in range(G)],
        dtype=torch.float32,
        device=patches.device,
    )

    weights = torch.outer(vec, vec)
    weights = weights / weights.sum()

    return (patches * weights[None, :, :, None]).sum(dim=(1, 2))


def cls_pool(cls: torch.Tensor) -> torch.Tensor:
    """cls (N, U) float32 -> (N, U): the CLS token, unchanged"""

    _check_cls(cls)

    return cls


def cls_mean_pool(cls: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
    """cls (N, U), patches (N, G, G, U), both float32 -> (N, 2U): [cls, mean_pool]"""

    _check_cls(cls)
    _check_patches(patches)

    if cls.shape[0] != patches.shape[0]:
        raise ValueError(
            f"cls has {cls.shape[0]} images but patches has {patches.shape[0]}"
        )

    if cls.shape[1] != patches.shape[3]:
        raise ValueError(
            f"cls has width {cls.shape[1]} but patches has width {patches.shape[3]}"
        )

    return torch.cat([cls, mean_pool(patches)], dim=1)


Pooler = Callable[[EncoderOutput], torch.Tensor]

POOLERS: dict[str, Pooler] = {
    "cls": lambda out: cls_pool(out.cls),
    "mean": lambda out: mean_pool(out.patches),
    "binomial": lambda out: binomial_pool(out.patches),
    "cls_mean": lambda out: cls_mean_pool(out.cls, out.patches),
}
