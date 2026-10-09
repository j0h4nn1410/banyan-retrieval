# Vendored from banyan-scratch (Apache-2.0), src/vision/funcs.py @ 557aa5ddb4d2571514819a2e23e4836747bfa4eb
# Modifications: none

# Diagonal Compose / Decompose — vision port of src/funcs.py (Banyan §4.2, eqs 3-4).
# Deltas from the vendored NLP reference: DGL message/reduce stripped (graphs are
# tiny, plain torch suffices), channel view dropped (params live in R^U directly),
# dropout configurable and default 0.0. The math is unchanged: sigmoid on the
# *parameters*, Hadamard gates, sum + bias. Encoder and decoder embeddings share
# one space; no projections anywhere.
import torch
import torch.nn as nn
import torch.nn.functional as f


class Compose(nn.Module):
    """C(l, r) = l·σ(Φ_l) + r·σ(Φ_r) + φ  — children must be in canonical order.

    gate_init: pre-sigmoid init range for the gates. The vendored default
    U(0.6, 0.9) gives σ≈0.68 per child, which compounds to ~1.9x up-norm growth
    per level on correlated inputs; U(-0.2, 0.2) (σ≈0.5) is the norm-preserving
    alternative under test.
    """

    def __init__(self, embedding_size: int, dropout: float = 0.0,
                 gate_init: tuple[float, float] = (0.6, 0.9)):
        super().__init__()
        self.E = embedding_size
        self.comp_l = nn.Parameter(torch.empty(self.E).uniform_(*gate_init))
        self.comp_r = nn.Parameter(torch.empty(self.E).uniform_(*gate_init))
        self.cb = nn.Parameter(torch.zeros(self.E))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # left, right: (..., E)
        out = left * f.sigmoid(self.comp_l) + right * f.sigmoid(self.comp_r) + self.cb
        return self.dropout(out)


class Decompose(nn.Module):
    """D(e) = (e·σ(Θ_l) + θ_l, e·σ(Θ_r) + θ_r) — split order mirrors Compose's."""

    def __init__(self, embedding_size: int, dropout: float = 0.0,
                 gate_init: tuple[float, float] = (0.6, 0.9)):
        super().__init__()
        self.E = embedding_size
        self.decomp_l = nn.Parameter(torch.empty(self.E).uniform_(*gate_init))
        self.decomp_r = nn.Parameter(torch.empty(self.E).uniform_(*gate_init))
        self.lb = nn.Parameter(torch.zeros(self.E))
        self.rb = nn.Parameter(torch.zeros(self.E))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, parent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # parent: (..., E) -> (left_msg, right_msg), each (..., E)
        lc = parent * f.sigmoid(self.decomp_l) + self.lb
        rc = parent * f.sigmoid(self.decomp_r) + self.rb
        return self.dropout(lc), self.dropout(rc)
