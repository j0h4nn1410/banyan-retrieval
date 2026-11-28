import math

import torch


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
