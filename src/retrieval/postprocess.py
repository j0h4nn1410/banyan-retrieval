from dataclasses import dataclass

import torch

STD_FLOOR = 1e-6
NORM_FLOOR = 1e-12


@dataclass(frozen=True)
class Standardiser:
    """Per-dimension statistics fitted on train-class rows.
    mean: (D,) float32, the mean of each dimension.
    std: (D,) float32, the population std of each dimension, already floored at STD_FLOOR.
    """

    mean: torch.Tensor
    std: torch.Tensor


def _check_embeddings(x: torch.Tensor, name: str) -> None:

    if x.ndim != 2:
        raise ValueError(f"{name} has {x.ndim} dimensions, expected 2 dimensions")

    if x.dtype != torch.float32:
        raise ValueError(f"{name} must be float32, got {x.dtype}")


def fit_standardiser(x_train: torch.Tensor) -> Standardiser:
    """x_train (N, D) float32, train-class rows only -> Standardiser.

    mean and std are (D,). std divides by N (population form) and is
    floored at STD_FLOOR.
    """

    _check_embeddings(x_train, "x_train")

    if x_train.shape[0] == 0:
        raise ValueError("x_train has 0 rows, expected at least 1 row")

    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, correction=0).clamp_min(STD_FLOOR)

    return Standardiser(mean=mean, std=std)


def standardise(x: torch.Tensor, stats: Standardiser) -> torch.Tensor:
    """x (N, D) float32 -> (N, D): (x - mean) / std, per dimension."""

    _check_embeddings(x, "x")

    if x.shape[1] != stats.mean.shape[0]:
        raise ValueError(
            f"x has width {x.shape[1]} but the statistics have width {stats.mean.shape[0]}"
        )

    return (x - stats.mean) / stats.std


def l2_normalise(z: torch.Tensor) -> torch.Tensor:
    """z (N, D) float32 -> (N, D): each row divided by max(its length, 1e-12)."""

    _check_embeddings(z, "z")

    norms = z.norm(dim=1, keepdim=True).clamp_min(NORM_FLOOR)

    return z / norms


def postprocess(x: torch.Tensor, stats: Standardiser) -> torch.Tensor:
    """x (N, D) float32 -> (N, D): standardise, then L2-normalise each row.

    Every method's embeddings go through the same function before retrieval/search.
    """

    return l2_normalise(standardise(x, stats))
