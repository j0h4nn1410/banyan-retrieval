# Vendored from banyan-scratch (Apache-2.0), src/vision/batched.py @ 557aa5ddb4d2571514819a2e23e4836747bfa4eb
# Modifications: none

# Batched up pass: frontier buffer + schedule recording.
#
# Replaces the per-window Python greedy (structure.merge_window) with a
# lockstep tensor implementation. Semantics are identical by construction AT
# k=2, and identical up to floating-point tie-flips at k>2 — see the
# PRECONDITION note below before relying on cross-path equality:
#
#   * Every window of every image is one lane of a (B, W, S, U) frontier
#     buffer (S = k*k slots). All lanes advance one merge step per iteration;
#     the only serial loop is the S-1 merge steps of a level.
#   * Merge CHOICE per lane = masked argmax of pairwise cosines on detached
#     ups (adjacency mask; inside a window the bbox test passes trivially).
#     Tie-break = first pair in (raster of left min-cell, raster of right
#     min-cell) order, exactly the reference enumeration. Because a parent is
#     always written into its left child's slot and slots start in raster
#     order, a slot's min-cell never changes — so raster order IS slot order
#     and the tie key is simply the flattened (i, j) slot index.
#   * Merge COMBINE = one batched Compose over all (B*W) lanes.
#
# Entangling is NOT done during the up pass: a sub-footprint shared by
# several windows is recomputed once per window. This is exact, not an
# approximation — construction-independence (analysis/2026-07-11) means every
# copy has bitwise-identical inputs, hence identical value, and the parameter
# gradients of the copies sum to exactly the entangled DAG's gradient. The
# registry's job therefore reduces to bookkeeping, done once per level AFTER
# the compose loop by dedup_level(): footprint-keyed unique-node/edge tables
# (for the down pass), the dedup-rate metric, and the construction-uniqueness
# assert that would catch any floating-point divergence between lanes.
#
# PRECONDITION, and where it fails (measured 2026-07-26; verdict in
# analysis/2026-07-26-07-construction-divergence-verdict.md).
# Everything above assumes the score kernel is POSITION-UNIFORM: that
# `unit @ unit.transpose(-1, -2)` gives the same vector pair the same bits
# wherever it sits in the (B, W, S, S) Gram. That assumption is:
#
#   * TRUE at S = 4 (all of k=2), measured across every (G, B) the k=2
#     pyramid emits. k=2 additionally CANNOT diverge for a geometric reason:
#     two k=2 windows intersect in <= 2 cells, so the only shareable
#     constructed footprint is a domino, which has exactly one legal
#     construction. Phase 1 is entirely k=2 and is unaffected.
#   * FALSE at S = 9 (k=3), by 1-2 ULP (up to 2.4e-7), at every shape the k=3
#     pyramid emits and at every BLAS thread count tested. dSprites is ~90%
#     blank patches tying at cosine 1.0 EXACTLY, so a 1-ULP wobble turns a tie
#     into a strict maximum in one window and not another, the two windows
#     build a shared footprint differently, and dedup_level()'s assert fires.
#     This killed SLURM jobs 3568482/3568483 (k=3, n_train=726528).
#
# Consequence for k > 2: the assert catching a divergence is the GOOD case.
# In the silent case the batched path still need not be tree-identical to the
# reference — measured 14 of 24 tie-dense grids build different trees, 1 of 24
# fires the assert (tests/test_construction_invariance.py). Training outcomes
# remain valid (the model trained IS the model compared), but no k>2 result may
# lean on batched <-> reference interchangeability. The construction-
# independence theorem itself (analysis/2026-07-11) is sound and k-uniform;
# what fails is this float precondition, which that document's mitigation (1)
# wrongly assumed identical Gram *shape* would guarantee.
#
# NOTE: with dropout > 0 the reference draws one mask per compose call while
# this path draws one mask per step over all lanes; equivalence tests use
# dropout = 0 (the training default).
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .funcs import Compose, Decompose

NEG_INF = float("-inf")


def pairwise_scores(unit: torch.Tensor, kernel: str = "matmul",
                    chunk: int | None = None) -> torch.Tensor:
    """(B, W, S, U) L2-normalised ups -> (B, W, S, S) pairwise cosines.

    Two kernels, IDENTICAL in exact arithmetic, differing only in float
    reduction order (the merge choice is detached, so this never touches the
    gradient — see batched_level_pass):

      * "matmul" (default): ``unit @ unit.transpose(-1, -2)``. A batched BLAS
        gemm. Its reduction order over U depends on the matrix's position in
        the (B, W, S, S) batch, so the SAME vector pair can score 1-2 ULP apart
        at different positions. Harmless except on EXACT ties (dSprites blanks
        at cosine 1.0), where a 1-ULP wobble flips a tie into a strict max in
        one window but not an overlapping one -> the two windows build a shared
        footprint differently. TRUE bit-uniform only at S=4 (k=2); diverges at
        S>=9 (k>=3). This is the historical default and the ONLY path the k=2
        embedding-stack artifacts (model.py) were produced on, so it stays the
        default: swapping it would silently re-round every Phase-1/2 number.

      * "uniform": ``(unit.unsqueeze(-2) * unit.unsqueeze(-3)).sum(-1)``. An
        explicit per-pair reduction over U. Every (i, j) entry reduces the same
        length-U vector the same way regardless of position, so identical pairs
        score identical BITS everywhere. Exact ties stay exactly equal in every
        window -> the canonical slot-order tie-break resolves them identically
        -> the batched pyramid is construction-independent, hence tree-identical
        to the reference, at ANY k. This is the fix that makes k>2 a safe knob.
        Costs a transient (B, W, S, S, U); ``chunk`` caps it by processing that
        many windows at a time (None = all at once).
    """
    if kernel == "matmul":
        return unit @ unit.transpose(-1, -2)
    if kernel != "uniform":
        raise ValueError(f"unknown score kernel {kernel!r}")
    W = unit.shape[1]
    if chunk is None or chunk >= W:
        return (unit.unsqueeze(-2) * unit.unsqueeze(-3)).sum(-1)
    parts = [(u.unsqueeze(-2) * u.unsqueeze(-3)).sum(-1)
             for u in (unit[:, s:s + chunk] for s in range(0, W, chunk))]
    return torch.cat(parts, dim=1)


def window_slot_cells(G: int, k: int, device) -> torch.Tensor:
    """(W, S) flat cell index of each slot: window w = (i, j) raster-ordered,
    slot s = (kr, kc) raster-ordered within the window -> cell (i+kr)*G+(j+kc).
    Slot order therefore agrees with raster order of the slots' cells."""
    R = G - k + 1
    ij = torch.arange(R, device=device)
    kk = torch.arange(k, device=device)
    rows = (ij[:, None, None, None] + kk[None, None, :, None]) * G  # (R,1,k,1)
    cols = ij[None, :, None, None] + kk[None, None, None, :]        # (1,R,1,k)
    return (rows + cols).reshape(R * R, k * k)


def neighbor_matrix(G: int, device) -> torch.Tensor:
    """(C, C) float 4-connectivity between flat cells of a G*G grid."""
    C = G * G
    r = torch.arange(C, device=device) // G
    c = torch.arange(C, device=device) % G
    dr = (r[:, None] - r[None, :]).abs()
    dc = (c[:, None] - c[None, :]).abs()
    return ((dr + dc) == 1).float()


@dataclass
class LevelSchedule:
    """Recorded merge schedule of one level pass. Slots identify positions in
    the frontier buffer; footprints are boolean masks over this level's G*G
    local cells (the positional identity everything keys off)."""
    G: int
    k: int
    left_slot: torch.Tensor   # (B, W, T) long, T = k*k - 1
    right_slot: torch.Tensor  # (B, W, T) long
    left_fp: torch.Tensor     # (B, W, T, C) bool — child fp at merge time
    right_fp: torch.Tensor    # (B, W, T, C) bool
    root_slot: torch.Tensor   # (B, W) long

    @property
    def parent_fp(self) -> torch.Tensor:
        return self.left_fp | self.right_fp


def batched_level_pass(grid: torch.Tensor, comp_fn: Compose, k: int,
                       score_kernel: str = "matmul",
                       score_chunk: int | None = None
                       ) -> tuple[torch.Tensor, LevelSchedule]:
    """One stacking level over a (B, G, G, U) grid of up-embeddings ->
    (B, R, R, U) window-root ups (R = G-k+1) plus the recorded schedule.
    Mirrors structure.level_pass exactly (same choices, same canonical child
    order, same tie-break); see module docstring for why dedup is deferred.

    score_kernel selects the merge-choice similarity kernel (see
    pairwise_scores): "matmul" (default, byte-compatible with the k=2 embedding
    stack) or "uniform" (position-invariant, required for tree-identity at
    k>2). score_chunk caps the uniform kernel's peak memory."""
    B, G, G2, U = grid.shape
    assert G == G2, "expect square grid"
    # k_eff, mirroring structure.level_pass: the stacking recursion shrinks
    # the grid below k for k >= 3 (8->6->4->2 at k=3); the closing passes run
    # with the largest window that fits
    k = min(k, G)
    device = grid.device
    R, S, C = G - k + 1, k * k, G * G
    W, T = R * R, k * k - 1

    slot_cells = window_slot_cells(G, k, device)               # (W, S)
    ups = grid.reshape(B, C, U)[:, slot_cells]                 # (B, W, S, U)
    fp = torch.zeros(W, S, C, dtype=torch.bool, device=device)
    fp[torch.arange(W)[:, None], torch.arange(S)[None, :], slot_cells] = True
    fp = fp.unsqueeze(0).expand(B, W, S, C).clone()
    alive = torch.ones(B, W, S, dtype=torch.bool, device=device)

    nbr = neighbor_matrix(G, device)
    upper = torch.triu(torch.ones(S, S, dtype=torch.bool, device=device), diagonal=1)
    slot_ar = torch.arange(S, device=device)
    pair_ar = torch.arange(S * S, device=device)

    left_slot = torch.empty(B, W, T, dtype=torch.long, device=device)
    right_slot = torch.empty_like(left_slot)
    left_fp = torch.empty(B, W, T, C, dtype=torch.bool, device=device)
    right_fp = torch.empty_like(left_fp)

    for t in range(T):
        # -- choice (detached, not differentiated through) ------------------
        unit = ups.detach()
        unit = unit / (unit.norm(dim=-1, keepdim=True) + 1e-12)
        scores = pairwise_scores(unit, score_kernel, score_chunk)  # (B, W, S, S)
        dilated = (fp.float() @ nbr) > 0                       # (B, W, S, C)
        adjacent = torch.einsum("bwic,bwjc->bwij", dilated.float(), fp.float()) > 0
        legal = (alive[:, :, :, None] & alive[:, :, None, :] & adjacent & upper)
        masked = torch.where(legal, scores, NEG_INF).reshape(B, W, S * S)
        best = masked.max(dim=-1, keepdim=True).values
        # first pair achieving the max, in (i, j) slot order == raster order
        cand = legal.reshape(B, W, S * S) & (masked == best)
        pick = torch.where(cand, pair_ar, S * S).min(dim=-1).values  # (B, W)
        i_star, j_star = pick // S, pick % S

        gather = lambda x, idx: x.gather(
            2, idx.reshape(B, W, 1, 1).expand(B, W, 1, x.shape[-1])).squeeze(2)
        fi, fj = gather(fp, i_star), gather(fp, j_star)        # (B, W, C)
        left_slot[:, :, t], right_slot[:, :, t] = i_star, j_star
        left_fp[:, :, t], right_fp[:, :, t] = fi, fj

        # -- combine (one batched Compose over all lanes) -------------------
        parent = comp_fn(gather(ups, i_star), gather(ups, j_star))  # (B, W, U)
        is_i = slot_ar == i_star.unsqueeze(-1)                 # (B, W, S)
        ups = torch.where(is_i.unsqueeze(-1), parent.unsqueeze(2), ups)
        fp = torch.where(is_i.unsqueeze(-1), (fi | fj).unsqueeze(2), fp)
        alive = alive & (slot_ar != j_star.unsqueeze(-1))

    assert bool((alive.sum(dim=-1) == 1).all()), "window did not reduce to one root"
    root_slot = alive.long().argmax(dim=-1)                    # (B, W)
    roots = ups.gather(2, root_slot.reshape(B, W, 1, 1).expand(B, W, 1, U))
    roots = roots.squeeze(2).reshape(B, R, R, U)
    sched = LevelSchedule(G, k, left_slot, right_slot, left_fp, right_fp, root_slot)
    return roots, sched


def batched_pyramid(leaf_grid: torch.Tensor, comp_fn: Compose, k: int,
                    score_kernel: str = "matmul",
                    score_chunk: int | None = None
                    ) -> tuple[torch.Tensor, list[LevelSchedule]]:
    """Full stacking recursion on (B, G, G, U) leaves -> (B, U) global root
    ups + one schedule per level (index 0 = leaf-level pass). score_kernel /
    score_chunk pass straight through to each level (see batched_level_pass)."""
    schedules: list[LevelSchedule] = []
    grid = leaf_grid
    while grid.shape[1] > 1:
        grid, sched = batched_level_pass(grid, comp_fn, k, score_kernel,
                                         score_chunk)
        schedules.append(sched)
    return grid[:, 0, 0], schedules


# --------------------------------------------------------------------------
# Dedup: footprint-keyed bookkeeping AFTER the compose loop (the registry's
# role, moved off the hot path). Runs on CPU/numpy — pure integer work on
# ~W*T rows per image, no gradients involved.
# --------------------------------------------------------------------------

@dataclass
class LevelDedup:
    total_merges: int          # B * W * T merge events
    unique_parents: int        # summed over images == reference compose_calls
    dedup_hits: int            # total - unique == reference dedup_hits
    # per-image unique construction table, aligned arrays of (n_b, C) bool:
    # parent fp -> its (unique, construction-independent) children fps
    parents: list[np.ndarray]
    lefts: list[np.ndarray]
    rights: list[np.ndarray]
    shared: list[np.ndarray]   # per image: parent fps built by >= 2 windows

    @property
    def dedup_rate(self) -> float:
        return self.dedup_hits / self.total_merges if self.total_merges else 0.0


def _keys(img_id: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """(M,) image ids + (M, C) bool -> (M,) void scalars: one np.unique key
    per (image, footprint) row, so a whole batch dedups in a single call."""
    packed = np.packbits(bits, axis=-1)
    rows = np.concatenate(
        [img_id.astype(np.uint32)[:, None].view(np.uint8).reshape(len(bits), 4),
         packed], axis=1)
    return np.ascontiguousarray(rows).view(
        np.dtype((np.void, rows.shape[1])))[:, 0]


def _unique_edges(sched: LevelSchedule):
    """One level's merge records -> the deduped edge table of the entangled
    DAG: img/pf/lf/rf over all B*W*T events plus first_idx/counts of the
    unique (image, parent footprint) groups. Same footprint => same node, so
    each unique parent is one node and its (left, right) row is its single,
    construction-independent pair of children.

    Also the Q1 runtime guard: a parent footprint appearing with two distinct
    (left, right) child pairs would mean the same footprint was CONSTRUCTED
    two different ways in different windows — impossible in exact arithmetic
    (construction-independence theorem), so it can only be floating-point
    divergence between lanes, and we crash rather than paper over it."""
    B = sched.left_fp.shape[0]
    C = sched.left_fp.shape[-1]
    lf = sched.left_fp.reshape(-1, C).cpu().numpy()  # (B*W*T, C)
    rf = sched.right_fp.reshape(-1, C).cpu().numpy()
    pf = lf | rf
    img = np.repeat(np.arange(B, dtype=np.uint32), len(pf) // B)

    _, first_idx, counts = np.unique(
        _keys(img, pf), return_index=True, return_counts=True)
    n_triple = len(np.unique(_keys(img, np.concatenate([pf, lf, rf], axis=-1))))
    if n_triple != len(first_idx):
        raise RuntimeError(
            "construction divergence: same footprint composed from "
            "different children across windows (fp non-determinism?)")
    return img, pf, lf, rf, first_idx, counts


def dedup_level(sched: LevelSchedule) -> LevelDedup:
    """Entangle one level's schedule: group merge records by (image, parent
    footprint); multiplicity beyond 1 is the dedup/sharing the overlapping
    windows bought us."""
    B = sched.left_fp.shape[0]
    img, pf, lf, rf, first_idx, counts = _unique_edges(sched)
    total = len(pf)  # B * W * T merge events

    owner = img[first_idx]
    parents, lefts, rights, shared = [], [], [], []
    for b in range(B):
        mask = owner == b
        sel = first_idx[mask]
        parents.append(pf[sel])
        lefts.append(lf[sel])
        rights.append(rf[sel])
        shared.append(pf[sel[counts[mask] > 1]])

    return LevelDedup(total, len(first_idx), total - len(first_idx),
                      parents, lefts, rights, shared)


def fp_cells(row: np.ndarray, G: int) -> frozenset:
    """(C,) bool footprint mask -> frozenset of (r, c), for tests/analysis."""
    return frozenset((int(i) // G, int(i) % G) for i in np.flatnonzero(row))


# --------------------------------------------------------------------------
# Down pass. Unlike the up pass, this CANNOT run per-window in lockstep: a
# node's resolved down is the mean over its contexts = its unique parents in
# the deduped DAG, and a window-local mean weights shared parents wrongly
# (context-uniform != path-uniform as soon as sharing exists). So each level
# is decomposed over its unique-edge table in Kahn waves: an edge fires once
# its parent's down is resolved; a node resolves once all n_parents messages
# arrived. Wave depth <= k*k - 1, and each wave is one batched Decompose over
# every ready edge of every image, so the pass stays a handful of tensor ops.
# --------------------------------------------------------------------------

def batched_down_level(sched: LevelSchedule, root_downs: torch.Tensor,
                       decomp_fn: Decompose) -> torch.Tensor:
    """One level of the global down pass: (B, R, R, U) downs of this level's
    window roots -> (B, G, G, U) downs of this level's grid cells (which are
    the level below's window roots, or the leaves at level 0). Mirrors
    structure.decompose exactly: message = D(parent.down) in canonical order,
    resolved down = mean over the node's unique parents."""
    B, R, R2, U = root_downs.shape
    G, k, C = sched.G, sched.k, sched.G * sched.G
    device = root_downs.device
    assert R == R2 == G - k + 1

    img, pf, lf, rf, first_idx, _ = _unique_edges(sched)
    e_img = img[first_idx].astype(np.int64)
    e_pf, e_lf, e_rf = pf[first_idx], lf[first_idx], rf[first_idx]
    Ne = len(first_idx)

    # node table = every footprint appearing as a parent or child; the edge
    # endpoints become indices into it
    node_fp = np.concatenate([e_pf, e_lf, e_rf], axis=0)
    node_img = np.concatenate([e_img, e_img, e_img])
    _, uidx, inv = np.unique(_keys(node_img.astype(np.uint32), node_fp),
                             return_index=True, return_inverse=True)
    n_fp, n_img = node_fp[uidx], node_img[uidx]
    Nn = len(uidx)
    e_parent, e_left, e_right = inv[:Ne], inv[Ne:2 * Ne], inv[2 * Ne:]

    # contexts: one inbound message per (unique parent, child slot) edge
    n_parents = (np.bincount(e_left, minlength=Nn)
                 + np.bincount(e_right, minlength=Nn))

    # zero-inbound nodes must be exactly the window roots (nothing inside a
    # level contains a full k*k window except its own window); their downs
    # come from the level above via their grid position = fp's min cell
    roots = np.flatnonzero(n_parents == 0)
    assert len(roots) == B * R * R and (n_fp[roots].sum(-1) == k * k).all(), \
        "zero-parent nodes are not exactly the window roots"
    mc = n_fp[roots].argmax(-1)  # first set bit = min cell = i*G + j
    src = root_downs[torch.from_numpy(n_img[roots]).to(device),
                     torch.from_numpy(mc // G).to(device),
                     torch.from_numpy(mc % G).to(device)]  # (B*R*R, U)
    downs = torch.zeros(Nn, U, dtype=root_downs.dtype, device=device)
    downs = downs.index_add(0, torch.from_numpy(roots).to(device), src)

    ep_t = torch.from_numpy(e_parent).to(device)
    el_t = torch.from_numpy(e_left).to(device)
    er_t = torch.from_numpy(e_right).to(device)
    denom = torch.from_numpy(np.maximum(n_parents, 1)).to(
        device=device, dtype=root_downs.dtype).unsqueeze(-1)

    resolved = n_parents == 0
    dispatched = np.zeros(Ne, dtype=bool)
    msg_count = np.zeros(Nn, dtype=np.int64)
    mailbox = torch.zeros(Nn, U, dtype=root_downs.dtype, device=device)
    while not resolved.all():
        ready = resolved[e_parent] & ~dispatched
        assert ready.any(), "down pass stalled: unresolved node with no ready parent"
        idx = np.flatnonzero(ready)
        idx_t = torch.from_numpy(idx).to(device)
        l_msg, r_msg = decomp_fn(downs[ep_t[idx_t]])  # one call, all ready edges
        mailbox = mailbox.index_add(0, el_t[idx_t], l_msg)
        mailbox = mailbox.index_add(0, er_t[idx_t], r_msg)
        dispatched[idx] = True
        np.add.at(msg_count, e_left[idx], 1)
        np.add.at(msg_count, e_right[idx], 1)
        newly = ~resolved & (msg_count == n_parents)
        downs = torch.where(torch.from_numpy(newly).to(device).unsqueeze(-1),
                            mailbox / denom, downs)
        resolved |= newly

    # this level's cells = the singleton nodes; every grid cell sits in >= 1
    # window and is first merged as a singleton child, so all B*C are present
    is_cell = n_fp.sum(-1) == 1
    assert int(is_cell.sum()) == B * C, "missing singleton cells in node table"
    flat = n_img[is_cell] * C + n_fp[is_cell].argmax(-1)
    out = torch.zeros(B * C, U, dtype=root_downs.dtype, device=device)
    out = out.index_add(0, torch.from_numpy(flat).to(device),
                        downs[torch.from_numpy(np.flatnonzero(is_cell)).to(device)])
    return out.reshape(B, G, G, U)


def batched_decompose(schedules: list[LevelSchedule], root_up: torch.Tensor,
                      decomp_fn: Decompose) -> torch.Tensor:
    """Global down pass over a batched pyramid: root down = root up (shared
    root embedding), then level by level top-down; each level's cell downs are
    the next level's window-root downs. Returns (B, G0, G0, U) leaf downs.
    Same dropout caveat as the up pass: reference draws one mask per node,
    this path one per wave; equivalence holds at dropout = 0."""
    B, U = root_up.shape
    down_grid = root_up.reshape(B, 1, 1, U)
    for sched in reversed(schedules):
        down_grid = batched_down_level(sched, down_grid, decomp_fn)
    return down_grid
