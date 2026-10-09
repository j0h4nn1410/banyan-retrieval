"""The vendored Banyan code reproduces banyan-scratch's outputs bit for bit.

Exact equality (rtol=atol=0) holds on the machine that made the fixtures:
same torch, CPU, 1 thread. On another machine, switch to assert_close with
rtol=1e-6 and say so here.
"""

from pathlib import Path

import pytest
import torch

from retrieval.heads.banyan.batched import batched_decompose, batched_pyramid
from retrieval.heads.banyan.funcs import Compose, Decompose

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.mark.parametrize("name", ["g8_u768", "g16_u32"])
def test_matches_dissertation_code(name: str) -> None:
    fx = torch.load(FIXTURES / f"golden_{name}.pt")
    U = fx["leaves"].shape[-1]
    comp, dec = Compose(U), Decompose(U)
    comp.load_state_dict(fx["comp"])
    dec.load_state_dict(fx["dec"])

    old_threads = torch.get_num_threads()
    torch.set_num_threads(fx["meta"]["threads"])
    try:
        with torch.no_grad():
            root, scheds = batched_pyramid(fx["leaves"], comp, fx["meta"]["k"])
            downs = batched_decompose(scheds, root, dec)
    finally:
        torch.set_num_threads(old_threads)

    torch.testing.assert_close(root, fx["root"], rtol=0, atol=0)
    torch.testing.assert_close(downs, fx["downs"], rtol=0, atol=0)
