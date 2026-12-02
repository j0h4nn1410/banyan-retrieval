"""BanyanHead: the vendored Banyan model as a pooling head over cached patch grids.

The head holds one Compose (3U parameters) and one Decompose (4U parameters)
and runs only the batched pyramid from `batched.py`. The per-node reference
path in `structure.py` is for tests; it is never called here.

- `encode(patches)`: (N, G, G, U) -> (N, U) global roots, under inference mode.
  This is the retrieval embedding; it plugs in as
  `lambda out: head.encode(out.patches)`.
- `forward(patches)`: the training pass. It returns the roots, the decoded
  leaves (N, G, G, U) and the merge schedules, with gradients. A training
  loss compares the decoded leaves with the frozen input leaves.
"""

from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
from torch import nn

from retrieval.heads.banyan.batched import (
    LevelSchedule,
    batched_decompose,
    batched_pyramid,
)
from retrieval.heads.banyan.funcs import Compose, Decompose

# Pre-sigmoid init range of every gate. sigmoid(0) = 0.5 per child keeps the
# up-norm roughly constant from level to level. The vendored default
# (0.6, 0.9) gives about 0.68 per child and grows the up-norm by about 1.9x
# per level on correlated inputs; it is never used here.
GATE_INIT: tuple[float, float] = (-0.2, 0.2)

ScoreKernel = Literal["matmul", "uniform"]


@dataclass(frozen=True)
class BanyanConfig:
    """Settings of one Banyan head.

    dim: U, the width of a patch vector (384 for DINOv3 ViT-S/16).
    k: window size of the stride-1 merge windows. The vendored code clamps k
        to the grid size G at every level, so k > G is allowed.
    score_kernel: how the merge choice computes pairwise cosines.
        "matmul" gives every window the same bits only at k=2. "uniform"
        gives the same bits at every k; k >= 3 requires it.
    score_chunk: windows per step of the "uniform" kernel; caps its transient
        memory of (B, W, S, S, U) floats. Required for k >= 3. Has no effect
        with "matmul", so it must be None there.
    seed: seeds the gate initialisation. The global torch RNG is not changed.
    """

    dim: int
    k: int = 2
    score_kernel: ScoreKernel = "matmul"
    score_chunk: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        # k=1 makes windows of one cell: no merge, the grid never shrinks.
        if self.k < 2:
            raise ValueError(f"k must be >= 2, got {self.k}")
        if self.score_kernel not in ("matmul", "uniform"):
            raise ValueError(
                f"score_kernel must be 'matmul' or 'uniform', got {self.score_kernel!r}"
            )
        if self.score_chunk is not None:
            if self.score_kernel != "uniform":
                raise ValueError(
                    "score_chunk applies only to score_kernel='uniform', "
                    f"got score_kernel={self.score_kernel!r}"
                )
            if self.score_chunk < 1:
                raise ValueError(f"score_chunk must be >= 1, got {self.score_chunk}")
        # At k >= 3 the matmul kernel can score the same pair 1-2 ULP apart in
        # different windows; on exact ties two windows then build one shared
        # footprint in two ways, and the dedup step raises.
        if self.k >= 3 and (self.score_kernel != "uniform" or self.score_chunk is None):
            raise ValueError(
                f"k={self.k} needs score_kernel='uniform' and a score_chunk, "
                f"got score_kernel={self.score_kernel!r}, "
                f"score_chunk={self.score_chunk}"
            )


class Reconstruction(NamedTuple):
    """Output of `BanyanHead.forward` for N images on a G x G grid.

    root: (N, U) float32, the global root up-embeddings.
    leaves: (N, G, G, U) float32, the decoded leaf down-embeddings.
    schedules: one recorded merge schedule per level, index 0 = leaf level.
    """

    root: torch.Tensor
    leaves: torch.Tensor
    schedules: list[LevelSchedule]


class BanyanHead(nn.Module):
    """Compose + Decompose with 7 * U parameters, run by the batched pyramid."""

    def __init__(self, config: BanyanConfig) -> None:
        super().__init__()
        self.config = config
        # Seed a private copy of the CPU RNG so that building a head does not
        # change the caller's random stream. Compose is built first, then
        # Decompose: the same draw order as the golden fixtures.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.compose = Compose(config.dim, gate_init=GATE_INIT)
            self.decompose = Decompose(config.dim, gate_init=GATE_INIT)

    def _leaf_grid(self, patches: torch.Tensor) -> torch.Tensor:
        """Check patches (N, G, G, U) and return them as float32."""
        if patches.ndim != 4:
            raise ValueError(
                f"patches must be (N, G, G, U), got shape {tuple(patches.shape)}"
            )
        if not patches.is_floating_point():
            raise ValueError(f"patches must be a float tensor, got {patches.dtype}")
        n, rows, cols, dim = patches.shape
        if n == 0:
            raise ValueError("patches has 0 images, expected at least 1")
        if rows != cols:
            raise ValueError(f"grid must be square, got {rows}x{cols}")
        if dim != self.config.dim:
            raise ValueError(f"patches have U={dim}, the head has U={self.config.dim}")
        # fp16 caches: cosine argmax ties and sums over many leaves need fp32.
        return patches.to(torch.float32)

    def encode(self, patches: torch.Tensor) -> torch.Tensor:
        """patches (N, G, G, U), any float dtype -> roots (N, U) float32.

        G is read from the input. Runs under torch.inference_mode(), so the
        result is an inference tensor (is_inference() is True, requires_grad is
        False): no graph is kept and it can be collected over many batches. An
        inference tensor cannot be modified in place or saved for backward
        outside inference mode; read-only use (cat, standardise, search) is fine.
        """
        leaves = self._leaf_grid(patches)
        with torch.inference_mode():
            root, _ = batched_pyramid(
                leaves,
                self.compose,
                self.config.k,
                self.config.score_kernel,
                self.config.score_chunk,
            )
        return root

    def forward(self, patches: torch.Tensor) -> Reconstruction:
        """patches (N, G, G, U), any float dtype -> Reconstruction, with gradients.

        Up pass (batched pyramid) to the root, then the global down pass from
        the root back to the leaves.
        """
        leaves = self._leaf_grid(patches)
        root, schedules = batched_pyramid(
            leaves,
            self.compose,
            self.config.k,
            self.config.score_kernel,
            self.config.score_chunk,
        )
        decoded = batched_decompose(schedules, root, self.decompose)
        return Reconstruction(root=root, leaves=decoded, schedules=schedules)
