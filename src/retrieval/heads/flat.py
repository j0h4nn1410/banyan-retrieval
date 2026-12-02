"""FlatHead: the structure-free trained comparison for the Banyan head.

It uses the same per-dimension sigmoid gating as Banyan, but gives every grid
position its own gate and has no merges and no tree. Positions are read in
raster order (row-major), i.e. `patches.reshape(N, G * G, U)`.

- encode: z = sum over positions p of x_p * sigmoid(enc_gate_p) + enc_bias.
- decode: leaf_p = z * sigmoid(dec_gate_p) + dec_bias_p.

This is the same formula as the dissertation FlatAE, with the leaves given as
cached grids instead of images. Parameters: 3 * G * G * U + U.

- `FlatHead.encode(patches)`: (N, G, G, U) -> (N, U), without gradients. This is
  the retrieval embedding; it plugs in as `lambda out: head.encode(out.patches)`.
- `FlatHead.forward(patches)`: the training pass. It returns the code and the
  decoded leaves (N, G, G, U), with gradients.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn


@dataclass(frozen=True)
class FlatConfig:
    """Settings of one flat head.

    grid: G, the side of the square patch grid (16 for DINOv3 ViT-S/16 at 256 px).
    dim: U, the width of a patch vector (384 for DINOv3 ViT-S/16).
    gate_init: (lo, hi), the range of the uniform draw of both gates before the
        sigmoid. There is no default: the caller must always pass it.
    seed: seeds the gate initialisation. The global torch RNG is not changed.
    """

    grid: int
    dim: int
    gate_init: tuple[float, float]
    seed: int = 0

    def __post_init__(self) -> None:
        if self.grid < 1:
            raise ValueError(f"grid must be >= 1, got {self.grid}")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        lo, hi = self.gate_init
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"gate_init must be finite, got {self.gate_init}")
        if lo > hi:
            raise ValueError(f"gate_init must have lo <= hi, got {self.gate_init}")


class FlatReconstruction(NamedTuple):
    """Output of `FlatHead.forward` for N images on a G x G grid.

    root: (N, U) float32, the global code.
    leaves: (N, G, G, U) float32, the decoded leaves.
    """

    root: torch.Tensor
    leaves: torch.Tensor


class FlatEncoder(nn.Module):
    """Gated sum over positions: (N, G*G, U) -> (N, U).

    gate: (G*G, U), pre-sigmoid, one gate per position and dimension.
    bias: (U,), starts at zeros.
    """

    def __init__(self, positions: int, dim: int, gate_init: tuple[float, float]):
        super().__init__()
        self.gate = nn.Parameter(torch.empty(positions, dim).uniform_(*gate_init))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (N, G*G, U) -> code (N, U) = sum_p x_p * sigmoid(gate_p) + bias."""
        return (x * torch.sigmoid(self.gate)).sum(dim=1) + self.bias


class FlatDecoder(nn.Module):
    """Gated broadcast to every position: (N, U) -> (N, G*G, U).

    gate: (G*G, U), pre-sigmoid, one gate per position and dimension.
    bias: (G*G, U), one bias per position, starts at zeros.
    """

    def __init__(self, positions: int, dim: int, gate_init: tuple[float, float]):
        super().__init__()
        self.gate = nn.Parameter(torch.empty(positions, dim).uniform_(*gate_init))
        self.bias = nn.Parameter(torch.zeros(positions, dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z (N, U) -> leaves (N, G*G, U), leaf_p = z * sigmoid(gate_p) + bias_p."""
        return z.unsqueeze(1) * torch.sigmoid(self.gate) + self.bias


class FlatHead(nn.Module):
    """One gated sum up and one gated broadcast down, no tree."""

    def __init__(self, config: FlatConfig) -> None:
        super().__init__()
        self.config = config
        positions = config.grid * config.grid
        # Seed a private copy of the CPU RNG so that building a head does not
        # change the caller's random stream. The encoder gate is drawn first,
        # then the decoder gate: the same order as the dissertation FlatAE.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.encoder = FlatEncoder(positions, config.dim, config.gate_init)
            self.decoder = FlatDecoder(positions, config.dim, config.gate_init)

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
        # The flat head has one set of parameters per position, so G is fixed.
        if rows != self.config.grid:
            raise ValueError(
                f"patches have G={rows}, the head has G={self.config.grid}"
            )
        if dim != self.config.dim:
            raise ValueError(f"patches have U={dim}, the head has U={self.config.dim}")
        # fp16 caches: sums over many positions need fp32.
        return patches.to(torch.float32)

    def encode(self, patches: torch.Tensor) -> torch.Tensor:
        """patches (N, G, G, U), any float dtype -> codes (N, U) float32.

        Runs without gradients, so the result can be collected over many
        batches without keeping a graph.
        """
        leaves = self._leaf_grid(patches)
        n, g, _, u = leaves.shape
        with torch.inference_mode():
            return self.encoder(leaves.reshape(n, g * g, u))

    def forward(self, patches: torch.Tensor) -> FlatReconstruction:
        """patches (N, G, G, U), any float dtype -> FlatReconstruction, with gradients."""
        leaves = self._leaf_grid(patches)
        n, g, _, u = leaves.shape
        root = self.encoder(leaves.reshape(n, g * g, u))
        decoded = self.decoder(root).reshape(n, g, g, u)
        return FlatReconstruction(root=root, leaves=decoded)
