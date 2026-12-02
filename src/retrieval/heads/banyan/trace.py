"""Per-level up and down grids of a BanyanHead, for logging only.

`level_trace` runs the same computation as `BanyanHead.forward`, but keeps the
grid of every level instead of only the root and the decoded leaves. It calls
the vendored level functions directly and changes none of them.

Nothing here is a training loss. The per-level quantities of `level_metrics`
are diagnostics: the only training target is the frozen input leaves.

Level numbering: level 0 is the leaf grid (G x G). Level L has a
(G - L) x (G - L) grid at k=2. The last level is the 1 x 1 root.
`schedules[l]` is the merge pass that turns level l into level l + 1.
"""

from typing import NamedTuple

import torch

from retrieval.heads.banyan.batched import (
    LevelSchedule,
    batched_down_level,
    batched_level_pass,
    dedup_level,
)
from retrieval.heads.banyan.model import BanyanHead


class LevelTrace(NamedTuple):
    """Every level's up and down grid for N images.

    ups: ups[L] is (N, G_L, G_L, U), the level-L up-embeddings. ups[0] is the
        input leaves as float32; ups[-1] is (N, 1, 1, U), the root.
    downs: same shapes as ups. downs[0] is the decoded leaves; downs[-1] is
        the root down, which equals the root up.
    schedules: schedules[l] is the merge pass from level l to level l + 1;
        len(schedules) == len(ups) - 1.
    """

    ups: list[torch.Tensor]
    downs: list[torch.Tensor]
    schedules: list[LevelSchedule]


def level_trace(head: BanyanHead, patches: torch.Tensor) -> LevelTrace:
    """patches (N, G, G, U), any float dtype -> LevelTrace of every level.

    The up pass is the loop of `batched_pyramid`, keeping every grid. The
    down pass is the loop of `batched_decompose`, keeping every grid. Both
    therefore give the same bits as `BanyanHead.forward` on the same device
    and thread count. Gradients flow as in `forward`; wrap the call in
    `torch.no_grad()` when only logging.
    """
    config = head.config
    grid = head._leaf_grid(patches)  # validates the shape, upcasts to float32
    ups = [grid]
    schedules: list[LevelSchedule] = []
    while grid.shape[1] > 1:
        grid, schedule = batched_level_pass(
            grid, head.compose, config.k, config.score_kernel, config.score_chunk
        )
        ups.append(grid)
        schedules.append(schedule)

    # The root down is the root up itself (shared root embedding).
    down = ups[-1]
    downs_top_down = [down]
    for schedule in reversed(schedules):
        down = batched_down_level(schedule, down, head.decompose)
        downs_top_down.append(down)
    return LevelTrace(ups=ups, downs=downs_top_down[::-1], schedules=schedules)


@torch.no_grad()
def level_metrics(trace: LevelTrace) -> dict[str, float]:
    """Per-level diagnostics of one trace, as plain floats.

    Keys:
        "level_mse/L{L}": mean((downs[L] - ups[L]) ** 2) over all elements,
            for every level L. L0 is the training objective (decoded leaves
            vs input leaves); L > 0 compares the down and up embeddings of the
            same nodes and is a diagnostic only.
        "up_norm/L{L}": mean over all N * G_L * G_L cells of the L2 norm of
            the up-embedding (U values) in ups[L].
        "dedup_rate/L{l+1}": share of the merges in pass l whose footprint
            another window of the same image also built:
            hits / merges of `dedup_level(schedules[l])`.
        "dedup_rate/overall": total hits / total merges over all passes. This
            weights each pass by its number of merges; it is not the mean of
            the per-pass rates.
    """
    if len(trace.ups) != len(trace.downs) or len(trace.schedules) != len(trace.ups) - 1:
        raise ValueError(
            f"inconsistent trace: {len(trace.ups)} ups, {len(trace.downs)} downs, "
            f"{len(trace.schedules)} schedules"
        )
    metrics: dict[str, float] = {}
    for level, (up, down) in enumerate(zip(trace.ups, trace.downs, strict=True)):
        if up.shape != down.shape:
            raise ValueError(
                f"level {level}: ups {tuple(up.shape)} != downs {tuple(down.shape)}"
            )
        metrics[f"level_mse/L{level}"] = float((down - up).pow(2).mean())
    for level, up in enumerate(trace.ups):
        metrics[f"up_norm/L{level}"] = float(up.norm(dim=-1).mean())

    hits, merges = 0, 0
    for index, schedule in enumerate(trace.schedules):
        dedup = dedup_level(schedule)
        metrics[f"dedup_rate/L{index + 1}"] = dedup.dedup_rate
        hits += dedup.dedup_hits
        merges += dedup.total_merges
    metrics["dedup_rate/overall"] = hits / merges if merges else 0.0
    return metrics
