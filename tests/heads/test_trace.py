"""level_trace keeps every level of the Banyan pyramid; level_metrics logs it.

Equality with `batched_pyramid` and `BanyanHead.forward` is exact (rtol =
atol = 0): both sides run the same operations in the same order on the same
device (CPU) with the same thread count, inside one process.
"""

import pytest
import torch

from retrieval.heads.banyan.batched import batched_pyramid, dedup_level
from retrieval.heads.banyan.model import BanyanConfig, BanyanHead
from retrieval.heads.banyan.trace import LevelTrace, level_metrics, level_trace


def _patches(n: int, grid: int, dim: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, grid, grid, dim, generator=g)


@pytest.mark.parametrize("grid", [2, 4, 5])
def test_trace_matches_forward_exactly(grid: int) -> None:
    head = BanyanHead(BanyanConfig(dim=8, seed=3))
    patches = _patches(3, grid, 8).half()  # fp16, as in the cache

    with torch.no_grad():
        trace = level_trace(head, patches)
        root, _ = batched_pyramid(patches.float(), head.compose, 2)
        recon = head(patches)

    assert torch.equal(trace.ups[0], patches.float())
    assert torch.equal(trace.ups[-1][:, 0, 0], root)
    assert torch.equal(trace.downs[0], recon.leaves)
    # The root down is the root up.
    assert torch.equal(trace.downs[-1], trace.ups[-1])


@pytest.mark.parametrize("grid", [2, 4, 16])
def test_trace_level_count_and_shapes(grid: int) -> None:
    head = BanyanHead(BanyanConfig(dim=4))
    with torch.no_grad():
        trace = level_trace(head, _patches(1, grid, 4))
    # G - 1 passes at k=2; levels 0..G-1; each pass shrinks the grid by 1.
    assert len(trace.schedules) == grid - 1
    assert len(trace.ups) == len(trace.downs) == grid
    for level, (up, down) in enumerate(zip(trace.ups, trace.downs, strict=True)):
        size = grid - level
        assert up.shape == down.shape == (1, size, size, 4)
    assert [s.G for s in trace.schedules] == list(range(grid, 1, -1))


def test_trace_keeps_gradients_like_forward() -> None:
    head = BanyanHead(BanyanConfig(dim=4))
    trace = level_trace(head, _patches(2, 3, 4))
    trace.downs[0].pow(2).mean().backward()
    assert head.compose.comp_l.grad is not None
    assert head.decompose.decomp_l.grad is not None


def test_level_metrics_hand_built_constant_grids() -> None:
    # Level 0: 2x2 grid, ups = 1, downs = 3 -> mse 4, up norm sqrt(U * 1) = 2.
    # Level 1: 1x1 grid, ups = 2, downs = 2 -> mse 0, up norm sqrt(4 * 4) = 4.
    u = 4
    ups = [torch.ones(2, 2, 2, u), torch.full((2, 1, 1, u), 2.0)]
    downs = [torch.full((2, 2, 2, u), 3.0), torch.full((2, 1, 1, u), 2.0)]
    head = BanyanHead(BanyanConfig(dim=u))
    with torch.no_grad():
        schedules = level_trace(head, _patches(2, 2, u)).schedules

    metrics = level_metrics(LevelTrace(ups, downs, schedules))

    assert metrics["level_mse/L0"] == 4.0
    assert metrics["level_mse/L1"] == 0.0
    assert metrics["up_norm/L0"] == 2.0
    assert metrics["up_norm/L1"] == 4.0
    # One 2x2 window per image: nothing can be shared.
    assert metrics["dedup_rate/L1"] == 0.0
    assert metrics["dedup_rate/overall"] == 0.0


def test_level_metrics_mse_is_per_level_not_shifted() -> None:
    # Distinct errors per level catch a sign flip only through squaring, so
    # use asymmetric values and distinct levels: L0 error 1, L1 error 2.
    u = 2
    ups = [torch.zeros(1, 2, 2, u), torch.zeros(1, 1, 1, u)]
    downs = [torch.ones(1, 2, 2, u), torch.full((1, 1, 1, u), 2.0)]
    head = BanyanHead(BanyanConfig(dim=u))
    with torch.no_grad():
        schedules = level_trace(head, _patches(1, 2, u)).schedules
    metrics = level_metrics(LevelTrace(ups, downs, schedules))
    assert metrics["level_mse/L0"] == 1.0
    assert metrics["level_mse/L1"] == 4.0
    assert metrics["up_norm/L0"] == 0.0


def _one_hot_grid() -> torch.Tensor:
    """(1, 3, 3, 9): cell (r, c) is the one-hot vector e_{3r+c}, except cell
    (1, 1), which copies cell (0, 1). Every cosine is 0 except the vertical
    domino (0, 1)-(1, 1), whose cosine is 1."""
    x = torch.eye(9).reshape(3, 3, 9).clone()
    x[1, 1] = x[0, 1]
    return x.unsqueeze(0)


def test_dedup_rate_known_value() -> None:
    # Pass 0 (3x3 grid, four 2x2 windows, 3 merges each = 12 merges):
    # top-left and top-right windows both contain the cosine-1 domino
    # (0, 1)-(1, 1) and merge it first. Every other choice is a 0-cosine tie,
    # decided by raster order, and builds footprints that differ between
    # windows. So 1 hit in 12 merges. Pass 1 (2x2 grid, one window): 0 of 3.
    head = BanyanHead(BanyanConfig(dim=9))
    with torch.no_grad():
        trace = level_trace(head, _one_hot_grid())
    metrics = level_metrics(trace)

    assert metrics["dedup_rate/L1"] == pytest.approx(1 / 12)
    assert metrics["dedup_rate/L2"] == 0.0
    # Total hits / total merges = 1 / 15, not the mean of the rates (1 / 24).
    assert metrics["dedup_rate/overall"] == pytest.approx(1 / 15)


def test_dedup_rates_agree_with_dedup_level() -> None:
    head = BanyanHead(BanyanConfig(dim=8, seed=1))
    with torch.no_grad():
        trace = level_trace(head, _patches(6, 5, 8, seed=2))
    metrics = level_metrics(trace)

    per_pass = [dedup_level(s) for s in trace.schedules]
    for index, dedup in enumerate(per_pass):
        rate = metrics[f"dedup_rate/L{index + 1}"]
        assert rate == dedup.dedup_rate
        assert 0.0 <= rate <= 1.0
    hits = sum(d.dedup_hits for d in per_pass)
    merges = sum(d.total_merges for d in per_pass)
    assert metrics["dedup_rate/overall"] == hits / merges
    assert 0.0 <= metrics["dedup_rate/overall"] <= 1.0


def test_level_metrics_tiny_grid_end_to_end() -> None:
    head = BanyanHead(BanyanConfig(dim=8))
    patches = _patches(2, 4, 8)
    with torch.no_grad():
        trace = level_trace(head, patches)
        metrics = level_metrics(trace)
        leaves = head(patches).leaves

    expected = {f"level_mse/L{i}" for i in range(4)}
    expected |= {f"up_norm/L{i}" for i in range(4)}
    expected |= {f"dedup_rate/L{i}" for i in range(1, 4)} | {"dedup_rate/overall"}
    assert set(metrics) == expected
    assert all(isinstance(v, float) for v in metrics.values())
    # L0 is the training objective: the MSE of the decoded vs input leaves.
    assert metrics["level_mse/L0"] == pytest.approx(
        float((leaves - patches).pow(2).mean()), rel=1e-6
    )
    assert metrics["level_mse/L3"] == 0.0  # the root down is the root up
    assert metrics["up_norm/L0"] == pytest.approx(
        float(patches.norm(dim=-1).mean()), rel=1e-6
    )


def test_level_metrics_rejects_inconsistent_trace() -> None:
    with pytest.raises(ValueError, match="inconsistent trace"):
        level_metrics(LevelTrace([torch.zeros(1, 1, 1, 2)], [], []))
