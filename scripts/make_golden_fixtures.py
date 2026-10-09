"""Record golden outputs from banyan-scratch's original Banyan code.

Run from the banyan-scratch root, with ITS environment:
    PYTHONPATH=src uv run python ~/Code/banyan-retrieval/scripts/make_golden_fixtures.py
"""

import subprocess
from pathlib import Path

import torch
from vision.batched import batched_decompose, batched_pyramid
from vision.funcs import Compose, Decompose

OUT = Path.home() / "Code/banyan-retrieval/tests/fixtures"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)  # thread count changes float bits; fix it and record it
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

# (name, batch, grid G, width U): the dissertation shape, and a G=16 shape with small U
for name, B, G, U in [("g8_u768", 2, 8, 768), ("g16_u32", 2, 16, 32)]:
    torch.manual_seed(0)
    comp = Compose(U, gate_init=(-0.2, 0.2))
    dec = Decompose(U, gate_init=(-0.2, 0.2))
    leaves = torch.randn(B, G, G, U)
    with torch.no_grad():
        root, scheds = batched_pyramid(leaves, comp, 2)
        downs = batched_decompose(scheds, root, dec)
    torch.save(
        {
            "leaves": leaves,
            "comp": comp.state_dict(),
            "dec": dec.state_dict(),
            "root": root,
            "downs": downs,
            "meta": {
                "commit": commit,
                "torch": str(torch.__version__),
                "threads": 1,
                "device": "cpu",
                "k": 2,
            },
        },
        OUT / f"golden_{name}.pt",
    )
    print(name, tuple(root.shape), tuple(downs.shape))
