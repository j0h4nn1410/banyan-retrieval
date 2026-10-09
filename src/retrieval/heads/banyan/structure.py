# Vendored from banyan-scratch (Apache-2.0), src/vision/structure.py @ 557aa5ddb4d2571514819a2e23e4836747bfa4eb
# Modifications: none

# Structure induction over 2D grids: footprints, adjacency, canonical child
# order, per-window greedy merging with footprint dedup (entangling), and the
# global down pass.
#
# Two separate mechanisms, kept as separate code paths on purpose:
#   * merge CHOICE   — max cosine similarity between up-embeddings (detached),
#   * merge COMBINE  — the diagonal Compose function.
#
# Merge-choice POLICIES (the learned-vs-fixed-topology control): merge choice
# can be overridden without touching any other mechanics —
#   * "cosine" — max cosine over legal pairs (the learned model; default),
#   * "fixed"  — first legal pair in the deterministic enumeration order.
#     Legality depends only on footprints (geometry), never on embeddings, so
#     the resulting schedule is IDENTICAL for every image: fixed-shared
#     topology,
#   * "random" — uniform-random legal pair drawn from the caller's rng:
#     random-per-image topology.
# Combine, canonical child order, dedup, and the down pass are shared by all
# policies; only the pair-selection line differs.
#
# Identity is POSITIONAL. Within one level's pass, a node is identified by its
# local footprint: the frozenset of THAT level's grid cells it covers. Two
# merges producing the same local footprint yield the *same* Node object
# (shared up-embedding; down-embeddings averaged over contexts by the down
# pass). Construction is per-window — overlapping stride-1 windows are what
# create sharing. There is deliberately NO single global frontier: with
# positional identity that would consume each cell once (a partition) and
# entangle nothing.
#
# Node.footprint stores the ORIGINAL-grid cell union (documentation/analysis,
# e.g. segmentation readout later); all merge mechanics key off the per-pass
# local footprints.
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as f

from .funcs import Compose, Decompose

Footprint = frozenset  # of (row, col) tuples
Entry = tuple  # (local Footprint, Node) — a frontier element within one pass


class Node:
    __slots__ = ("footprint", "up", "down", "children", "n_parents", "_mailbox",
                 "height", "level")

    def __init__(self, footprint: Footprint, up: torch.Tensor,
                 children: tuple[Node, Node] | None = None, level: int = 0):
        self.footprint = footprint  # original-grid cells covered
        self.up = up
        self.down: torch.Tensor | None = None
        self.children = children  # canonical (left, right) or None for leaves
        self.n_parents = 0
        self._mailbox: list[torch.Tensor] = []
        self.height = 0 if children is None else 1 + max(c.height for c in children)
        self.level = level  # stacking pass that created this node (0 = leaf)

    def __repr__(self):
        return f"Node({sorted(self.footprint)}, h={self.height})"


@dataclass
class PassStats:
    compose_calls: int = 0
    dedup_hits: int = 0
    shared_footprints: set = field(default_factory=set)  # local fps reused >= once
    # Merge-decision provenance (how "learned" is the structure?). Every merge
    # step is exactly one of: FORCED (a single legal pair — geometry decides),
    # TIED (>1 legal pairs share the max cosine bit-for-bit — the deterministic
    # raster tie-break decides), or DATA-DRIVEN (a unique max — the current
    # embeddings decide). Caveat: data-driven is an UPPER BOUND on
    # content-driven choice — all-blank regions still yield unique maxima at
    # steps mixing node heights (leaf-leaf cosine 1.0 beats domino-leaf), which
    # are weight-dependent but image-independent. Cross-image topology variance
    # (scripts/instrument_topology.py) is the direct content-dependence read;
    # tie_rate specifically measures dependence on the raster convention.
    # Under an override policy ("fixed"/"random") every non-forced decision is
    # counted as TIED — the choice is schedule-driven, never content-driven —
    # so data_driven_rate is exactly 0 for those arms by construction.
    decisions: int = 0
    forced_decisions: int = 0
    tied_decisions: int = 0

    @property
    def dedup_rate(self) -> float:
        total = self.compose_calls + self.dedup_hits
        return self.dedup_hits / total if total else 0.0

    @property
    def tie_rate(self) -> float:
        return self.tied_decisions / self.decisions if self.decisions else 0.0

    @property
    def forced_rate(self) -> float:
        return self.forced_decisions / self.decisions if self.decisions else 0.0

    @property
    def data_driven_rate(self) -> float:
        if not self.decisions:
            return 0.0
        return (self.decisions - self.forced_decisions - self.tied_decisions) \
            / self.decisions


def bbox(fp: Footprint) -> tuple[int, int, int, int]:
    rs = [r for r, _ in fp]
    cs = [c for _, c in fp]
    return min(rs), min(cs), max(rs), max(cs)


def adjacent(a: Footprint, b: Footprint) -> bool:
    """4-connectivity: some cell of a shares a grid edge with some cell of b."""
    for r, c in a:
        if ((r + 1, c) in b) or ((r - 1, c) in b) or ((r, c + 1) in b) or ((r, c - 1) in b):
            return True
    return False


def fits_window(a: Footprint, b: Footprint, k: int) -> bool:
    """Locality: bbox(a ∪ b) fits in k×k. This bbox test IS the window constraint."""
    r0, c0, r1, c1 = bbox(a | b)
    return (r1 - r0 + 1) <= k and (c1 - c0 + 1) <= k


class CosineCache:
    """Exact memoisation of pairwise cosines on detached up-embeddings.
    Node embeddings are fixed within one forward, and the same pair is scored
    repeatedly across overlapping windows and merge iterations — caching is
    purely an optimisation, never a semantics change."""

    def __init__(self):
        self._unit: dict[int, torch.Tensor] = {}
        self._pair: dict[tuple[int, int], float] = {}

    def unit(self, n: Node) -> torch.Tensor:
        u = self._unit.get(id(n))
        if u is None:
            v = n.up.detach()
            u = v / (v.norm() + 1e-12)
            self._unit[id(n)] = u
        return u

    def cos(self, a: Node, b: Node) -> float:
        key = (id(a), id(b)) if id(a) < id(b) else (id(b), id(a))
        c = self._pair.get(key)
        if c is None:
            c = float(self.unit(a) @ self.unit(b))
            self._pair[key] = c
        return c


def merge_window(entries: list[Entry], comp_fn: Compose, k: int,
                 registry: dict[Footprint, Node] | None = None,
                 stats: PassStats | None = None, level: int = 0,
                 cache: CosineCache | None = None, policy: str = "cosine",
                 rng=None) -> Entry:
    """Greedy-merge one window's local frontier down to a single root entry.

    entries: [(local_fp, node)] — typically the k*k cells of one window.
    At each step, among pairs that are 4-adjacent and whose union's bbox fits
    in k×k, compose the pair the POLICY picks: "cosine" = max cosine on
    detached ups (the choice is not differentiated through), "fixed" = first
    legal pair in enumeration order (geometry-only, hence image-independent),
    "random" = uniform draw from `rng` (a random.Random). Free-order greedy:
    L-shaped intermediates and ragged depth are expected.

    If `registry` is given (shared across the windows of one level's pass), a
    merge whose union footprint already exists reuses that Node instead of
    composing again — this is entangling. Canonical child order makes the
    reused embedding construction-independent, so reuse is exact.
    """
    if policy not in ("cosine", "fixed", "random"):
        raise ValueError(f"unknown merge policy {policy!r}")
    if policy == "random" and rng is None:
        raise ValueError("policy 'random' needs an rng")
    if cache is None:
        cache = CosineCache()
    frontier = list(entries)
    while len(frontier) > 1:
        legal: list[tuple[Entry, Entry]] = []
        # deterministic enumeration order -> deterministic tie-break (first wins)
        order = sorted(range(len(frontier)), key=lambda i: min(frontier[i][0]))
        for ai in range(len(order)):
            for bi in range(ai + 1, len(order)):
                (fa, na), (fb, nb) = frontier[order[ai]], frontier[order[bi]]
                if not adjacent(fa, fb):
                    continue
                if not fits_window(fa, fb, k):
                    continue
                legal.append((frontier[order[ai]], frontier[order[bi]]))
        if not legal:
            raise RuntimeError(f"no legal merge in frontier {[sorted(e[0]) for e in frontier]}")
        n_at_max = 0
        if policy == "cosine":
            best, best_pair = None, None
            for ea, eb in legal:
                cos = cache.cos(ea[1], eb[1])
                if best is None or cos > best:
                    best, best_pair, n_at_max = cos, (ea, eb), 1
                elif cos == best:
                    n_at_max += 1
        elif policy == "fixed":
            best_pair = legal[0]
        else:  # random
            best_pair = legal[rng.randrange(len(legal))]
        if stats is not None:
            stats.decisions += 1
            if len(legal) == 1:
                stats.forced_decisions += 1
            elif policy != "cosine" or n_at_max > 1:
                # override policies: every non-forced choice is schedule-driven
                stats.tied_decisions += 1
        ea, eb = best_pair
        # canonical child order: left = child whose topmost-then-leftmost local
        # cell comes first in raster order (C is not symmetric; D mirrors this)
        (fl, nl), (fr, nr) = (ea, eb) if min(ea[0]) <= min(eb[0]) else (eb, ea)
        union = fl | fr
        if registry is not None and union in registry:
            parent = registry[union]
            if stats is not None:
                stats.dedup_hits += 1
                stats.shared_footprints.add(union)
        else:
            parent = Node(nl.footprint | nr.footprint, comp_fn(nl.up, nr.up),
                          children=(nl, nr), level=level)
            if registry is not None:
                registry[union] = parent
            if stats is not None:
                stats.compose_calls += 1
        frontier = [e for e in frontier if e is not ea and e is not eb] + [(union, parent)]
    return frontier[0]


def level_pass(grid: list[list[Node]], comp_fn: Compose,
               k: int = 2, level: int = 1, policy: str = "cosine",
               rng=None, entangle: bool = True) -> tuple[list[list[Node]], PassStats]:
    """One stacking level: k×k stride-1 windows over a G×G grid of input nodes
    -> (G-k+1)×(G-k+1) grid of window roots.

    Each window runs its own greedy merge over fresh local footprints (cells =
    this level's grid positions). One registry is shared across all windows of
    the pass, so coincident sub-footprints (leaves trivially; dominoes at k=2)
    become single shared nodes — entanglement within the level. entangle=False
    drops the registry: every window builds its own intermediate nodes (the
    entanglement-off control arm; cells/window-roots are still shared across
    windows, because that sharing is the stride-1 overlap, not the registry).

    k is clamped to G per level (k_eff): the stacking recursion shrinks the
    grid below k for k >= 3 (e.g. 8->6->4->2 at k=3), and the final passes
    just run with the largest window that fits.
    """
    G = len(grid)
    assert all(len(row) == G for row in grid), "expect square grid"
    k = min(k, G)
    registry: dict[Footprint, Node] | None = {} if entangle else None
    stats = PassStats()
    cache = CosineCache()  # shared across the pass: pairs recur across windows
    R = G - k + 1
    roots: list[list[Node]] = [[None] * R for _ in range(R)]
    for i in range(R):
        for j in range(R):
            entries = [(frozenset({(r, c)}), grid[r][c])
                       for r in range(i, i + k) for c in range(j, j + k)]
            fp, node = merge_window(entries, comp_fn, k, registry, stats,
                                    level=level, cache=cache, policy=policy,
                                    rng=rng)
            assert fp == frozenset((r, c) for r in range(i, i + k)
                                   for c in range(j, j + k))
            roots[i][j] = node
    return roots, stats


def build_pyramid(grid: list[list[Node]], comp_fn: Compose, k: int = 2,
                  policy: str = "cosine", rng=None,
                  entangle: bool = True) -> tuple[Node, list[PassStats]]:
    """Full stacking recursion: G -> G-k+1 -> ... -> 1 (k clamped per level).
    Each level treats the previous level's window roots as the cells of a
    fresh grid and runs its own per-window pass (own local coordinates, own
    dedup registry). Returns the single global root and per-level stats
    (index 0 = leaf level pass)."""
    per_level: list[PassStats] = []
    while len(grid) > 1:
        grid, stats = level_pass(grid, comp_fn, k, level=len(per_level) + 1,
                                 policy=policy, rng=rng, entangle=entangle)
        per_level.append(stats)
    return grid[0][0], per_level


def all_nodes(*roots: Node) -> list[Node]:
    """Every unique node reachable from the given roots (DAG-safe)."""
    seen: dict[int, Node] = {}
    stack = list(roots)
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen[id(n)] = n
        if n.children is not None:
            stack.extend(n.children)
    return list(seen.values())


def decompose(root: Node, decomp_fn: Decompose) -> None:
    """Global down pass. root.down = root.up (shared root embedding); each
    parent sends D(parent.down) to its two children in the SAME canonical order
    C used; a node's resolved down = mean over its per-context messages
    (reference reduce_func — the amortisation average). Populates .down on
    every node reachable from root."""
    nodes = all_nodes(root)
    for n in nodes:
        n.n_parents = 0
        n._mailbox = []
        n.down = None
    for n in nodes:
        if n.children is not None:
            for c in n.children:
                c.n_parents += 1

    root.down = root.up
    queue = [root]
    while queue:
        n = queue.pop()
        if n.children is None:
            continue
        left, right = n.children
        l_msg, r_msg = decomp_fn(n.down)
        for child, msg in ((left, l_msg), (right, r_msg)):
            child._mailbox.append(msg)
            if len(child._mailbox) == child.n_parents:
                child.down = torch.stack(child._mailbox).mean(dim=0)
                queue.append(child)


def leaf_recon_mse(root: Node) -> torch.Tensor:
    """MSE between decoded leaf downs and the FROZEN leaf targets (= leaf.up,
    which is frozen conv output — never a model-produced intermediate)."""
    leaves = [n for n in all_nodes(root) if n.children is None]
    assert all(n.down is not None for n in leaves), "run decompose() first"
    downs = torch.stack([n.down for n in leaves])
    targets = torch.stack([n.up for n in leaves]).detach()
    return f.mse_loss(downs, targets)
