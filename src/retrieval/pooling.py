import torch


def mean_pool(patches: torch.Tensor) -> torch.Tensor:
    """patches (N, G, G, U) float32 -> (N, U): the average of the G*G patch vectors"""

    if patches.ndim != 4:
        raise ValueError(
            f"patches has {patches.ndim} dimensions, expected 4 dimensions"
        )

    if patches.dtype != torch.float32:
        raise ValueError("patches must be float32")

    if patches.shape[1] != patches.shape[2]:
        raise ValueError("The grid must be square")

    return patches.mean(dim=(1, 2))
