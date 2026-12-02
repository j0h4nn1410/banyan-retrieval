"""Diagnostics of the Banyan root as a weighted pool of its leaves.

Merge choice in the Banyan up pass is a detached argmax. Once the merge
topology T is fixed, every Compose step is elementwise affine, so the root is
diagonal linear in the leaves:

    root[n, u] = sum over (r, c) of W[n, r, c, u] * x[n, r, c, u] + c_T[n, u]

There are no cross-image and no cross-dimension terms. W[n, r, c, u] is the
sum, over every path from leaf (r, c) to the root, of the product of the
sigmoid gates along the path, so it is exactly d root[n, u] / d x[n, r, c, u].
One backward pass of root.sum() therefore returns all of W.

The functions here compute W and the bias offset c_T, average W into a fixed
kernel, and summarise weight maps (central and ring shares, correlation with
the binomial map, image-to-image variation) and embedding sets
(participation ratio).
"""

import math
from collections.abc import Iterable

import torch

from retrieval.heads.banyan.batched import batched_pyramid
from retrieval.heads.banyan.model import BanyanHead


def leaf_weights(head: BanyanHead, patches: torch.Tensor) -> torch.Tensor:
    """patches (N, G, G, U), any float dtype -> W (N, G, G, U) float32.

    W[n, r, c, u] = d root[n, u] / d leaf[n, r, c, u], exact, from one backward
    pass of root.sum() through the batched pyramid. The sum over images and
    dimensions is safe because the root is diagonal linear in the leaves for a
    fixed topology: each root entry depends only on the leaves of its own image
    and its own dimension.

    Works inside torch.no_grad() callers. The head's parameters receive no
    .grad, and the result is detached.
    """
    # Same input checks and float32 upcast as head.encode.
    leaves = head._leaf_grid(patches).detach().clone().requires_grad_(True)
    with torch.enable_grad():
        root, _ = batched_pyramid(
            leaves,
            head.compose,
            head.config.k,
            head.config.score_kernel,
            head.config.score_chunk,
        )
        (weights,) = torch.autograd.grad(root.sum(), leaves)
    return weights.detach()


def root_offset(
    head: BanyanHead, patches: torch.Tensor, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """patches (N, G, G, U) -> c_T (N, U) float32: root minus sum(W * leaves).

    This is the bias part of the root. It depends on the merge topology of
    each image and on the Compose bias, not on the leaf values directly. It is
    0 when the Compose bias is 0.

    weights: W (N, G, G, U) from `leaf_weights` for the same patches; computed
        here when None.
    """
    leaves = head._leaf_grid(patches)
    if weights is None:
        weights = leaf_weights(head, leaves)
    if weights.shape != leaves.shape:
        raise ValueError(
            f"weights have shape {tuple(weights.shape)}, "
            f"patches have shape {tuple(leaves.shape)}"
        )
    root = head.encode(leaves)
    return root - (weights * leaves).sum(dim=(1, 2))


def average_kernel(head: BanyanHead, chunks: Iterable[torch.Tensor]) -> torch.Tensor:
    """Image-averaged leaf weights: chunks of (N_i, G, G, U) -> (G, G, U) float32.

    The mean of `leaf_weights` over every image of every chunk, so each image
    counts once whatever its chunk size. Pooling with this kernel keeps the
    head's spatial and per-dimension weighting but removes its content
    adaptivity.

    Fit it only on train-class images: the kernel is a fitted component, and
    fitting it on evaluation images leaks them into the method.
    """
    total: torch.Tensor | None = None
    count = 0
    for chunk in chunks:
        weights = leaf_weights(head, chunk)
        # Accumulate in float64 so that the mean does not depend on chunking.
        part = weights.to(torch.float64).sum(dim=0)
        if total is None:
            total = part
        elif part.shape != total.shape:
            raise ValueError(
                f"chunk has grid and width {tuple(part.shape)}, "
                f"earlier chunks had {tuple(total.shape)}"
            )
        else:
            total = total + part
        count += weights.shape[0]
    if total is None:
        raise ValueError("chunks is empty, expected at least one image")
    return (total / count).to(torch.float32)


def binomial_map(grid: int) -> torch.Tensor:
    """grid G -> (G, G) float32: C(G-1, r) * C(G-1, c), normalised to sum 1.

    The number of paths from cell (r, c) to the root of a stride-1 k=2
    pyramid, as a share of all paths.
    """
    if grid < 1:
        raise ValueError(f"grid must be >= 1, got {grid}")
    vec = torch.tensor(
        [math.comb(grid - 1, i) for i in range(grid)], dtype=torch.float64
    )
    weights = torch.outer(vec, vec)
    return (weights / weights.sum()).to(torch.float32)


def spatial_maps(weights: torch.Tensor) -> torch.Tensor:
    """W (N, G, G, U) -> (N, G, G) float32: one spatial weight map per image.

    Each map is the mean of W over the U dimensions, divided by its own sum,
    so every image's map sums to 1.
    """
    if weights.ndim != 4:
        raise ValueError(f"weights must be (N, G, G, U), got {tuple(weights.shape)}")
    maps = weights.to(torch.float64).mean(dim=-1)
    sums = maps.sum(dim=(1, 2), keepdim=True)
    if bool((sums <= 0).any()):
        raise ValueError("every image's weights must have a positive sum")
    return (maps / sums).to(torch.float32)


def _check_map(weight_map: torch.Tensor) -> int:
    """Check a (G, G) weight map with a positive sum and return G."""
    if weight_map.ndim != 2 or weight_map.shape[0] != weight_map.shape[1]:
        raise ValueError(
            f"weight_map must be a square (G, G) map, got {tuple(weight_map.shape)}"
        )
    if float(weight_map.sum()) <= 0:
        raise ValueError("weight_map must have a positive sum")
    return weight_map.shape[0]


def central_share(weight_map: torch.Tensor, size: int) -> float:
    """weight_map (G, G) -> share of its sum in the central size x size block.

    (G - size) must be even, so the block is exactly centred.
    """
    grid = _check_map(weight_map)
    if not 1 <= size <= grid or (grid - size) % 2:
        raise ValueError(
            f"size must be in [1, {grid}] with {grid} - size even, got {size}"
        )
    m = weight_map.to(torch.float64)
    lo = (grid - size) // 2
    return float(m[lo : lo + size, lo : lo + size].sum() / m.sum())


def ring_share(weight_map: torch.Tensor, width: int) -> float:
    """weight_map (G, G) -> share of its sum in the outer ring `width` cells wide.

    The ring is every cell within `width` cells of the border, i.e. all cells
    outside the central (G - 2 * width) block.
    """
    grid = _check_map(weight_map)
    if not 1 <= width <= grid // 2:
        raise ValueError(f"width must be in [1, {grid // 2}], got {width}")
    m = weight_map.to(torch.float64)
    inner = m[width : grid - width, width : grid - width].sum()
    return float((m.sum() - inner) / m.sum())


def map_correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation of two same-shape maps over their cells, in float64."""
    if a.shape != b.shape:
        raise ValueError(f"maps differ in shape: {tuple(a.shape)} vs {tuple(b.shape)}")
    x = a.to(torch.float64).flatten()
    y = b.to(torch.float64).flatten()
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if float(denom) == 0:
        raise ValueError("a constant map has no correlation")
    return float((x * y).sum() / denom)


def content_adaptivity(weights: torch.Tensor) -> float:
    """W (N, G, G, U) -> mean total-variation distance from the mean spatial map.

    With m_n the spatial map of image n (`spatial_maps`) and m_bar their mean,
    returns the mean over n of 0.5 * sum over cells of |m_n - m_bar|.
    0 means every image is pooled with the same spatial kernel; the maximum
    is 1.
    """
    maps = spatial_maps(weights).to(torch.float64)
    mean_map = maps.mean(dim=0, keepdim=True)
    distance = 0.5 * (maps - mean_map).abs().sum(dim=(1, 2))
    return float(distance.mean())


def participation_ratio(x: torch.Tensor) -> float:
    """x (N, D), N >= 2 -> (tr C)^2 / tr(C^2), computed in float64.

    C is the (D, D) covariance of the rows after centring. The value equals
    (sum of eigenvalues)^2 / (sum of squared eigenvalues): the effective
    number of dimensions the data spreads over, in [1, D].

    It does not change when x is multiplied by one global scale, but it does
    change when single dimensions are rescaled. Standardise the dimensions
    first if every dimension should count equally; that choice is the
    caller's.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be (N, D), got {tuple(x.shape)}")
    if x.shape[0] < 2:
        raise ValueError(f"x needs at least 2 rows, got {x.shape[0]}")
    data = x.to(torch.float64)
    centred = data - data.mean(dim=0, keepdim=True)
    cov = centred.T @ centred / (data.shape[0] - 1)
    trace = torch.diagonal(cov).sum()
    if float(trace) == 0:
        raise ValueError("x has zero variance")
    return float(trace**2 / (cov * cov).sum())
