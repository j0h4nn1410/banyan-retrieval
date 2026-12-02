"""Leaf weights, bias offset, average kernel and map/embedding summaries."""

from collections.abc import Callable

import pytest
import torch
from torch.autograd.functional import jacobian

from retrieval.heads.banyan.batched import batched_pyramid
from retrieval.heads.banyan.model import BanyanConfig, BanyanHead
from retrieval.heads.diagnostics import (
    average_kernel,
    binomial_map,
    central_share,
    content_adaptivity,
    leaf_weights,
    map_correlation,
    participation_ratio,
    ring_share,
    root_offset,
    spatial_maps,
)
from retrieval.pooling import kernel_pool


def _randn(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _head(
    dim: int,
    comp_l: torch.Tensor | None = None,
    comp_r: torch.Tensor | None = None,
    cb: torch.Tensor | None = None,
) -> BanyanHead:
    """A k=2 head; any given Compose parameter replaces its initial value."""
    head = BanyanHead(BanyanConfig(dim=dim, seed=0))
    with torch.no_grad():
        for param, value in (
            (head.compose.comp_l, comp_l),
            (head.compose.comp_r, comp_r),
            (head.compose.cb, cb),
        ):
            if value is not None:
                param.copy_(value)
    return head


def _random_head(dim: int, bias: bool = True) -> BanyanHead:
    """Gates far from 0 (so sigmoid differs per dimension and side); bias optional."""
    return _head(
        dim,
        comp_l=2.0 * _randn(dim, seed=10),
        comp_r=2.0 * _randn(dim, seed=11),
        cb=_randn(dim, seed=12) if bias else torch.zeros(dim),
    )


def _root(head: BanyanHead, x: torch.Tensor) -> torch.Tensor:
    root, _ = batched_pyramid(x, head.compose, head.config.k)
    return root


# --- leaf_weights: exactness ---------------------------------------------------


def test_root_is_diagonal_linear_in_the_leaves() -> None:
    # The full Jacobian d root[n, u] / d x[m, r, c, v] has shape
    # (N, U, N, G, G, U). Every entry with m != n or v != u must be exactly 0,
    # and the diagonal must equal leaf_weights.
    n, g, u = 2, 3, 2
    head = _random_head(u)
    x = _randn(n, g, g, u, seed=1)
    jac = jacobian(lambda leaves: _root(head, leaves), x)
    assert jac.shape == (n, u, n, g, g, u)

    same_image = torch.eye(n, dtype=torch.bool)[:, None, :, None, None, None]
    same_dim = torch.eye(u, dtype=torch.bool)[None, :, None, None, None, :]
    off_diagonal = ~(same_image & same_dim).expand_as(jac)
    assert torch.equal(jac[off_diagonal], torch.zeros(int(off_diagonal.sum())))

    weights = leaf_weights(head, x)
    for img in range(n):
        for dim in range(u):
            torch.testing.assert_close(
                weights[img, :, :, dim], jac[img, dim, img, :, :, dim]
            )


def test_root_is_weighted_leaves_plus_offset() -> None:
    head = _random_head(4)
    x = _randn(3, 4, 4, 4, seed=2)
    weights = leaf_weights(head, x)
    offset = root_offset(head, x, weights)
    torch.testing.assert_close(
        (weights * x).sum(dim=(1, 2)) + offset, head.encode(x), rtol=0, atol=1e-5
    )
    # offset computes its own weights when none are given
    torch.testing.assert_close(root_offset(head, x), offset)


def test_weights_sum_to_one_when_every_gate_is_one_half() -> None:
    # sigmoid(0) = 1/2 for both children: every Compose halves each child's
    # weight, so the weights of each window, and of the root, sum to 1.
    head = _head(3, comp_l=torch.zeros(3), comp_r=torch.zeros(3), cb=_randn(3))
    weights = leaf_weights(head, _randn(2, 4, 4, 3, seed=3))
    torch.testing.assert_close(weights.sum(dim=(1, 2)), torch.ones(2, 3))


# --- leaf_weights: hand-computed G=2 trees -------------------------------------
#
# One 2x2 window, slots in raster order: 0 = (0,0), 1 = (0,1), 2 = (1,0),
# 3 = (1,1). Legal first merges: (0,1), (0,2), (1,3), (2,3). The merge rule
# picks the largest cosine; on a tie, the first pair in (i, j) order. The
# parent takes the left (lower) slot. All gates are 0, so sigmoid = 1/2 and
# C(l, r) = l/2 + r/2 + b with b = (0.1, -0.2).
#
# Unit vectors: e1 = (1, 0), e2 = (0, 1). After the first merge of two e1
# leaves, P = e1 + b = (1.1, -0.2): cos(P, e1) = 0.98 and cos(P, e2) = -0.18.

E1 = [1.0, 0.0]
E2 = [0.0, 1.0]
BIAS = torch.tensor([0.1, -0.2])


def _half_gate_head() -> BanyanHead:
    return _head(2, comp_l=torch.zeros(2), comp_r=torch.zeros(2), cb=BIAS)


@pytest.mark.parametrize(
    "grid, expected_weights, bias_count, expected_root",
    [
        # x0 = x1 = e1, x2 = x3 = e2. Step 1: (0,1) and (2,3) tie at cos 1,
        # (0,1) wins. Step 2: (2,3) at cos 1 beats (0,2), (0,3) at -0.18.
        # Step 3: (0,2). root = P01/2 + P23/2 + b: every leaf 1/4, bias
        # 1/2 + 1/2 + 1 = 2. root = (2, 2)/4 + 2b = (0.7, 0.1).
        pytest.param(
            [[E1, E1], [E2, E2]],
            [[0.25, 0.25], [0.25, 0.25]],
            2.0,
            [0.7, 0.1],
            id="balanced",
        ),
        # x0 = x1 = x2 = e1, x3 = e2. Step 1: (0,1) and (0,2) tie at cos 1,
        # (0,1) wins. Step 2: (0,2) at 0.98 beats (0,3) at -0.18 and (2,3)
        # at 0. Step 3: (0,3). Weights in merge order x0, x1, x2, x3:
        # 1/8, 1/8, 1/4, 1/2; bias 1/4 + 1/2 + 1 = 1.75.
        # root = (1/2, 1/2) + 1.75b = (0.675, 0.15).
        pytest.param(
            [[E1, E1], [E1, E2]],
            [[0.125, 0.125], [0.25, 0.5]],
            1.75,
            [0.675, 0.15],
            id="caterpillar-0123",
        ),
        # x0 = x1 = x3 = e1, x2 = e2. Step 1: (0,1) and (1,3) tie, (0,1)
        # wins. Step 2: (0,3) at 0.98 beats (0,2) at -0.18. Step 3: (0,2).
        # Merge order x0, x1, x3, x2: 1/8, 1/8, 1/4, 1/2.
        pytest.param(
            [[E1, E1], [E2, E1]],
            [[0.125, 0.125], [0.5, 0.25]],
            1.75,
            [0.675, 0.15],
            id="caterpillar-0132",
        ),
    ],
)
def test_hand_computed_window_trees(
    grid: list[list[list[float]]],
    expected_weights: list[list[float]],
    bias_count: float,
    expected_root: list[float],
) -> None:
    head = _half_gate_head()
    x = torch.tensor([grid])  # (1, 2, 2, 2)
    weights = leaf_weights(head, x)
    # the same spatial weights in both dimensions, since all gates are equal
    expected = torch.tensor(expected_weights)[None, :, :, None].expand(1, 2, 2, 2)
    assert torch.equal(weights, expected)
    torch.testing.assert_close(
        root_offset(head, x), (bias_count * BIAS)[None], rtol=0, atol=1e-6
    )
    torch.testing.assert_close(
        head.encode(x), torch.tensor([expected_root]), rtol=0, atol=1e-6
    )


def test_zero_bias_gives_zero_offset() -> None:
    head = BanyanHead(BanyanConfig(dim=4, seed=0))  # untrained: cb = 0
    assert torch.equal(head.compose.cb, torch.zeros(4))
    offset = root_offset(head, _randn(3, 4, 4, 4, seed=4))
    torch.testing.assert_close(offset, torch.zeros(3, 4), rtol=0, atol=1e-6)


# --- leaf_weights: side effects and inputs -------------------------------------


def test_leaf_weights_leaves_no_parameter_grad() -> None:
    head = _random_head(3)
    leaf_weights(head, _randn(2, 3, 3, 3))
    assert all(param.grad is None for param in head.parameters())


def test_leaf_weights_works_inside_no_grad() -> None:
    head = _random_head(3)
    x = _randn(2, 3, 3, 3, seed=5)
    expected = leaf_weights(head, x)
    with torch.no_grad():
        weights = leaf_weights(head, x)
    assert torch.equal(weights, expected)


def test_leaf_weights_output_is_detached_float32_and_input_untouched() -> None:
    head = _random_head(3)
    x = _randn(2, 3, 3, 3, seed=6).to(torch.float16)
    before = x.clone()
    weights = leaf_weights(head, x)
    assert weights.dtype == torch.float32
    assert weights.shape == (2, 3, 3, 3)
    assert not weights.requires_grad
    assert not x.requires_grad
    assert torch.equal(x, before)


def test_leaf_weights_rejects_wrong_width() -> None:
    with pytest.raises(ValueError, match=r"U=2"):
        leaf_weights(_random_head(3), torch.zeros(1, 2, 2, 2))


def test_root_offset_rejects_mismatched_weights() -> None:
    head = _random_head(3)
    with pytest.raises(ValueError, match=r"weights have shape"):
        root_offset(head, torch.zeros(2, 3, 3, 3), torch.zeros(1, 3, 3, 3))


# --- average_kernel ----------------------------------------------------------


def test_average_kernel_weights_every_image_equally() -> None:
    head = _random_head(3)
    x = _randn(5, 4, 4, 3, seed=7)
    kernel = average_kernel(head, [x[:3], x[3:]])  # chunks of 3 and 2
    assert kernel.dtype == torch.float32
    torch.testing.assert_close(kernel, leaf_weights(head, x).mean(dim=0))


def test_average_kernel_rejects_empty_and_mismatched_chunks() -> None:
    head = _random_head(3)
    with pytest.raises(ValueError, match=r"empty"):
        average_kernel(head, [])
    with pytest.raises(ValueError, match=r"earlier chunks"):
        average_kernel(head, [torch.zeros(1, 3, 3, 3), torch.zeros(1, 4, 4, 3)])


def test_kernel_pool_with_average_kernel_is_weighted_sum() -> None:
    head = _random_head(3)
    x = _randn(4, 3, 3, 3, seed=8)
    kernel = average_kernel(head, [x])
    expected = (leaf_weights(head, x).mean(dim=0)[None] * x).sum(dim=(1, 2))
    torch.testing.assert_close(kernel_pool(x, kernel), expected)


def test_average_kernel_pool_equals_root_when_topology_is_shared() -> None:
    # Zero bias: the root is exactly sum(W * x). Scaling an image by 2 or -0.5
    # (exact in floating point) keeps every cosine, so every image builds the
    # same tree and has the same W. The average kernel is then that W.
    head = _random_head(3, bias=False)
    base = _randn(1, 4, 4, 3, seed=9)
    x = torch.cat([base, 2.0 * base, -0.5 * base])
    weights = leaf_weights(head, x)
    assert torch.equal(weights[1], weights[0])
    assert torch.equal(weights[2], weights[0])
    kernel = average_kernel(head, [x])
    torch.testing.assert_close(kernel_pool(x, kernel), head.encode(x))


# --- binomial_map, shares, correlation ------------------------------------------


def test_binomial_map_hand_computed() -> None:
    expected = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]) / 16
    assert torch.equal(binomial_map(3), expected)


def test_binomial_map_sums_to_one() -> None:
    m = binomial_map(16)
    assert m.shape == (16, 16)
    assert m.dtype == torch.float32
    assert float(m.sum()) == pytest.approx(1.0, abs=1e-6)


def test_binomial_map_rejects_empty_grid() -> None:
    with pytest.raises(ValueError):
        binomial_map(0)


def _peaked_map() -> torch.Tensor:
    # 4x4 map of 1s with the central 2x2 set to 7: total 12 + 28 = 40
    m = torch.ones(4, 4)
    m[1:3, 1:3] = 7.0
    return m


def test_central_and_ring_share_hand_computed() -> None:
    m = _peaked_map()
    assert central_share(m, 2) == pytest.approx(28 / 40)
    assert central_share(m, 4) == pytest.approx(1.0)
    assert ring_share(m, 1) == pytest.approx(12 / 40)
    assert ring_share(m, 2) == pytest.approx(1.0)


def test_shares_of_uniform_map_are_area_fractions() -> None:
    m = torch.full((16, 16), 3.0)
    assert central_share(m, 4) == pytest.approx(16 / 256)
    assert central_share(m, 8) == pytest.approx(64 / 256)
    # outer two-cell ring = everything outside the central 12x12
    assert ring_share(m, 2) == pytest.approx(1 - 144 / 256)
    assert ring_share(torch.ones(5, 5), 1) == pytest.approx(16 / 25)


def test_central_share_is_centred() -> None:
    # a 5x5 map with one nonzero cell at the centre: the 1x1 block holds it
    m = torch.zeros(5, 5)
    m[2, 2] = 1.0
    assert central_share(m, 1) == 1.0
    m = torch.zeros(5, 5)
    m[1, 1] = 1.0
    assert central_share(m, 1) == 0.0
    assert central_share(m, 3) == 1.0


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda m: central_share(m, 3), id="central-odd-margin"),
        pytest.param(lambda m: central_share(m, 0), id="central-zero"),
        pytest.param(lambda m: central_share(m, 6), id="central-too-big"),
        pytest.param(lambda m: ring_share(m, 0), id="ring-zero"),
        pytest.param(lambda m: ring_share(m, 3), id="ring-too-wide"),
        pytest.param(lambda m: central_share(m[:, :3], 2), id="not-square"),
        pytest.param(lambda m: ring_share(torch.zeros(4, 4), 1), id="zero-sum"),
    ],
)
def test_shares_reject(call: Callable[[torch.Tensor], float]) -> None:
    with pytest.raises(ValueError):
        call(_peaked_map())


def test_map_correlation_hand_computed() -> None:
    a = binomial_map(4)
    assert map_correlation(a, a) == pytest.approx(1.0)
    assert map_correlation(a, 2.0 * a + 3.0) == pytest.approx(1.0)
    assert map_correlation(a, -a) == pytest.approx(-1.0)
    # centred [-1, 0, 1] and [-1, 1, 0]: dot 1, norms sqrt(2) each
    x = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([1.0, 3.0, 2.0])
    assert map_correlation(x, y) == pytest.approx(0.5)


def test_map_correlation_rejects() -> None:
    with pytest.raises(ValueError, match=r"shape"):
        map_correlation(torch.ones(2, 2), torch.ones(3, 3))
    with pytest.raises(ValueError, match=r"constant"):
        map_correlation(torch.ones(2, 2), binomial_map(2))


# --- spatial_maps, content_adaptivity ---------------------------------------


def _two_image_weights() -> torch.Tensor:
    # image 0: dim 0 all 1, dim 1 [[3, 1], [1, 3]] -> mean over U
    #   [[2, 1], [1, 2]], sum 6 -> map [[1/3, 1/6], [1/6, 1/3]]
    # image 1: every weight 5 -> map 1/4 everywhere
    w = torch.zeros(2, 2, 2, 2)
    w[0, :, :, 0] = 1.0
    w[0, :, :, 1] = torch.tensor([[3.0, 1.0], [1.0, 3.0]])
    w[1] = 5.0
    return w


def test_spatial_maps_hand_computed() -> None:
    maps = spatial_maps(_two_image_weights())
    expected = torch.tensor(
        [[[1 / 3, 1 / 6], [1 / 6, 1 / 3]], [[0.25, 0.25], [0.25, 0.25]]]
    )
    torch.testing.assert_close(maps, expected)


def test_content_adaptivity_hand_computed() -> None:
    # mean map [[7/24, 5/24], [5/24, 7/24]]; each image is 1/24 away in every
    # cell, so each total variation is 0.5 * 4/24 = 1/12, and so is the mean
    assert content_adaptivity(_two_image_weights()) == pytest.approx(1 / 12)


def test_content_adaptivity_disjoint_maps() -> None:
    # all weight on opposite corners: mean map has 1/2 on each corner, each
    # image is 0.5 * (1/2 + 1/2) = 1/2 away. The scale of image 1 must not
    # matter (maps are normalised per image).
    w = torch.zeros(2, 2, 2, 1)
    w[0, 0, 0, 0] = 1.0
    w[1, 1, 1, 0] = 4.0
    assert content_adaptivity(w) == pytest.approx(0.5)


def test_content_adaptivity_three_images_uses_mean_map() -> None:
    # maps A = B = all weight on (0, 0), C = all weight on (1, 1).
    # mean map: 2/3 on (0, 0), 1/3 on (1, 1). Distances: A and B
    # 0.5 * (1/3 + 1/3) = 1/3, C 0.5 * (2/3 + 2/3) = 2/3; mean 4/9.
    # (A median map would give 1/3.)
    w = torch.zeros(3, 2, 2, 1)
    w[0, 0, 0, 0] = 1.0
    w[1, 0, 0, 0] = 2.0
    w[2, 1, 1, 0] = 1.0
    assert content_adaptivity(w) == pytest.approx(4 / 9)


def test_content_adaptivity_is_zero_for_one_kernel() -> None:
    base = _randn(1, 4, 4, 3).abs() + 0.1
    w = torch.cat([base, 3.0 * base, 0.5 * base])
    assert content_adaptivity(w) == pytest.approx(0.0, abs=1e-7)


def test_spatial_maps_rejects() -> None:
    with pytest.raises(ValueError, match=r"\(N, G, G, U\)"):
        spatial_maps(torch.ones(2, 2, 2))
    with pytest.raises(ValueError, match=r"positive sum"):
        spatial_maps(torch.zeros(1, 2, 2, 1))


# --- participation_ratio ---------------------------------------------------------


def test_participation_ratio_two_equal_axes() -> None:
    x = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    assert participation_ratio(x) == pytest.approx(2.0)


def test_participation_ratio_rank_one_is_one() -> None:
    t = _randn(10, 1)
    x = t * torch.tensor([[1.0, -2.0, 0.5]]) + torch.tensor([[4.0, 5.0, 6.0]])
    assert participation_ratio(x) == pytest.approx(1.0)


def _eigen_3_1() -> torch.Tensor:
    # rows +-a*e1, +-b*e2 have covariance diag(2a^2/3, 2b^2/3) (N - 1 = 3).
    # a^2 = 3, b^2 = 1 gives eigenvalues in ratio 3:1, so
    # PR = (3 + 1)^2 / (9 + 1) = 1.6. A 30-degree rotation and a shift keep
    # the eigenvalues but make the covariance non-diagonal.
    a = 3.0**0.5
    x = torch.tensor(
        [[a, 0.0], [-a, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.float64
    )
    angle = torch.tensor(torch.pi / 6, dtype=torch.float64)
    rot = torch.stack(
        [
            torch.stack([angle.cos(), -angle.sin()]),
            torch.stack([angle.sin(), angle.cos()]),
        ]
    )
    return x @ rot.T + torch.tensor([10.0, -7.0], dtype=torch.float64)


def test_participation_ratio_eigenvalues_3_and_1() -> None:
    x = _eigen_3_1()
    cov = torch.cov(x.T)
    assert float(cov[0, 1].abs()) > 0.1  # really non-diagonal
    eig = torch.linalg.eigvalsh(cov)
    torch.testing.assert_close(
        eig / eig[0], torch.tensor([1.0, 3.0], dtype=torch.float64)
    )
    assert participation_ratio(x) == pytest.approx(1.6)
    assert participation_ratio(x.to(torch.float32)) == pytest.approx(1.6, rel=1e-6)


def test_participation_ratio_scale_and_shift_invariant() -> None:
    x = _randn(20, 5, seed=3)
    base = participation_ratio(x)
    assert participation_ratio(7.5 * x) == pytest.approx(base)
    assert participation_ratio(x + 100.0) == pytest.approx(base)


def test_participation_ratio_not_invariant_to_per_dim_scale() -> None:
    # equal axes scaled by (1, 10): eigenvalues 2/3 and 200/3,
    # PR = (202/3)^2 / ((4 + 40000)/9) = 40804 / 40004
    x = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 10.0], [0.0, -10.0]])
    assert participation_ratio(x) == pytest.approx(40804 / 40004)


@pytest.mark.parametrize(
    "x, match",
    [
        pytest.param(torch.ones(1, 3), r"at least 2 rows", id="one-row"),
        pytest.param(torch.ones(4), r"\(N, D\)", id="one-dim"),
        pytest.param(torch.ones(4, 3), r"zero variance", id="constant"),
    ],
)
def test_participation_ratio_rejects(x: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        participation_ratio(x)
