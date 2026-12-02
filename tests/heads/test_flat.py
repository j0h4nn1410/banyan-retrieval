"""FlatHead: parameter count, hand-computed toy case, init, seed, API contract."""

import math
from typing import Any

import pytest
import torch

from retrieval.heads.flat import (
    FlatConfig,
    FlatDecoder,
    FlatEncoder,
    FlatHead,
    FlatReconstruction,
)

GATE_INIT = (-0.2, 0.2)


def _head(grid: int = 3, dim: int = 4, **kwargs: Any) -> FlatHead:
    kwargs.setdefault("gate_init", GATE_INIT)
    return FlatHead(FlatConfig(grid=grid, dim=dim, **kwargs))


def _n_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _params(head: FlatHead) -> list[torch.Tensor]:
    return [
        head.encoder.gate,
        head.encoder.bias,
        head.decoder.gate,
        head.decoder.bias,
    ]


# --- verbatim dissertation FlatAE formula (copied, not imported) -----------


def _ref_encode(
    leaf_grid: torch.Tensor, enc_gate: torch.Tensor, enc_bias: torch.Tensor
) -> torch.Tensor:
    x = leaf_grid.reshape(leaf_grid.shape[0], -1, leaf_grid.shape[-1])  # (B, N, U)
    return (x * torch.nn.functional.sigmoid(enc_gate)).sum(dim=1) + enc_bias


def _ref_decode(
    z: torch.Tensor, dec_gate: torch.Tensor, dec_bias: torch.Tensor
) -> torch.Tensor:
    return z.unsqueeze(1) * torch.nn.functional.sigmoid(dec_gate) + dec_bias


# --- config ---------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"grid": 0}, id="grid0"),
        pytest.param({"dim": 0}, id="dim0"),
        pytest.param({"gate_init": (0.2, -0.2)}, id="lo-gt-hi"),
        pytest.param({"gate_init": (float("nan"), 0.2)}, id="lo-nan"),
        pytest.param({"gate_init": (-0.2, float("inf"))}, id="hi-inf"),
        pytest.param({"gate_init": (float("-inf"), 0.2)}, id="lo-neg-inf"),
    ],
)
def test_config_rejects(kwargs: dict[str, Any]) -> None:
    base: dict[str, Any] = {"grid": 4, "dim": 8, "gate_init": GATE_INIT}
    with pytest.raises(ValueError):
        FlatConfig(**{**base, **kwargs})


def test_config_accepts_equal_bounds_and_defaults_seed() -> None:
    config = FlatConfig(grid=1, dim=1, gate_init=(0.5, 0.5))
    assert config.seed == 0


def test_config_requires_gate_init() -> None:
    with pytest.raises(TypeError):
        FlatConfig(grid=4, dim=8)  # type: ignore[call-arg]


# --- parameters -----------------------------------------------------------


def test_param_count_at_g16_u384() -> None:
    head = _head(grid=16, dim=384)
    assert _n_params(head) == 295_296


@pytest.mark.parametrize("grid, dim", [(2, 3), (3, 4), (5, 1)])
def test_param_count_formula(grid: int, dim: int) -> None:
    head = _head(grid=grid, dim=dim)
    assert _n_params(head) == 3 * grid * grid * dim + dim
    assert _n_params(head.encoder) == grid * grid * dim + dim
    assert _n_params(head.decoder) == 2 * grid * grid * dim


def test_parameter_names_and_shapes() -> None:
    head = _head(grid=3, dim=4)
    assert isinstance(head.encoder, FlatEncoder)
    assert isinstance(head.decoder, FlatDecoder)
    assert {n: tuple(p.shape) for n, p in head.named_parameters()} == {
        "encoder.gate": (9, 4),
        "encoder.bias": (4,),
        "decoder.gate": (9, 4),
        "decoder.bias": (9, 4),
    }


# --- init and seed --------------------------------------------------------


@pytest.mark.parametrize("gate_init", [(-0.2, 0.2), (0.6, 0.9), (1.0, 1.0)])
def test_gates_lie_in_init_range_and_biases_are_zero(
    gate_init: tuple[float, float],
) -> None:
    head = _head(grid=6, dim=16, gate_init=gate_init)
    lo, hi = gate_init
    for gate in (head.encoder.gate, head.decoder.gate):
        assert float(gate.detach().min()) >= lo
        assert float(gate.detach().max()) <= hi
    assert torch.count_nonzero(head.encoder.bias) == 0
    assert torch.count_nonzero(head.decoder.bias) == 0


def test_gate_init_uses_the_full_range() -> None:
    # Guards against a constant or too-narrow draw.
    head = _head(grid=8, dim=32)
    assert float(head.encoder.gate.detach().min()) < -0.15
    assert float(head.encoder.gate.detach().max()) > 0.15


def test_same_seed_same_parameters_different_seed_different() -> None:
    a, b, c = _head(seed=3), _head(seed=3), _head(seed=4)
    for pa, pb in zip(_params(a), _params(b), strict=True):
        assert torch.equal(pa, pb)
    assert not torch.equal(a.encoder.gate, c.encoder.gate)
    assert not torch.equal(a.decoder.gate, c.decoder.gate)


def test_two_gates_are_drawn_in_order_encoder_then_decoder() -> None:
    head = _head(grid=3, dim=4, seed=11)
    torch.manual_seed(11)
    lo, hi = GATE_INIT
    enc = torch.empty(9, 4).uniform_(lo, hi)
    dec = torch.empty(9, 4).uniform_(lo, hi)
    assert torch.equal(head.encoder.gate, enc)
    assert torch.equal(head.decoder.gate, dec)


def test_building_a_head_leaves_the_global_rng_unchanged() -> None:
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    _head(seed=5)
    assert torch.equal(torch.rand(3), expected)


# --- hand-computed toy case -----------------------------------------------


def test_toy_case_g2_u2_by_hand() -> None:
    head = _head(grid=2, dim=2)
    with torch.no_grad():
        for gate in (head.encoder.gate, head.decoder.gate):
            gate.zero_()  # sigmoid(0) = 0.5
        head.encoder.bias.copy_(torch.tensor([1.0, -1.0]))
        head.decoder.bias.copy_(
            torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
        )
    # One image, raster order: (0,0)=[1,2], (0,1)=[3,4], (1,0)=[5,6], (1,1)=[7,8].
    x = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]])
    # root = 0.5 * ([1,2]+[3,4]+[5,6]+[7,8]) + [1,-1] = 0.5*[16,20] + [1,-1] = [9, 9]
    # leaf_p = 0.5 * [9,9] + bias_p = [4.5,4.5] + bias_p
    out = head(x)
    assert out.root.tolist() == [[9.0, 9.0]]
    assert out.leaves.tolist() == [
        [
            [[4.5, 5.5], [6.5, 7.5]],
            [[8.5, 9.5], [10.5, 11.5]],
        ]
    ]


def test_toy_case_raster_order_with_distinct_gates() -> None:
    # Encoder gates that differ per position expose a wrong flatten order.
    head = _head(grid=2, dim=1)
    big = 40.0  # sigmoid(40) = 1.0 in float32, sigmoid(-40) ~ 4e-18
    with torch.no_grad():
        head.encoder.gate.copy_(torch.tensor([[-big], [-big], [big], [-big]]))
    # Only raster position 2 (row 1, column 0) is kept.
    x = torch.tensor([[[[1.0], [2.0]], [[4.0], [8.0]]]])
    assert head.encode(x).tolist() == [[4.0]]


def test_toy_case_decoder_gate_is_per_position() -> None:
    # Decoder gates that differ per position expose a wrong unflatten order.
    head = _head(grid=2, dim=1)
    big = 40.0
    with torch.no_grad():
        head.encoder.gate.fill_(-big)  # root = bias
        head.encoder.bias.fill_(3.0)
        head.decoder.gate.copy_(torch.tensor([[big], [-big], [-big], [big]]))
    out = head(torch.zeros(1, 2, 2, 1))
    # Leaves (0,0) and (1,1) copy the root, (0,1) and (1,0) are ~0.
    expected = torch.tensor([[[[3.0], [0.0]], [[0.0], [3.0]]]])
    torch.testing.assert_close(out.leaves, expected, rtol=0, atol=1e-6)


# --- equality with the dissertation formula -------------------------------


def test_matches_flatae_formula_on_random_weights() -> None:
    torch.manual_seed(0)
    grid, dim = 4, 6
    head = _head(grid=grid, dim=dim)
    with torch.no_grad():
        for p in _params(head):
            p.copy_(torch.randn_like(p))
    x = torch.randn(5, grid, grid, dim)
    out = head(x)
    ref_root = _ref_encode(x, head.encoder.gate, head.encoder.bias)
    ref_leaves = _ref_decode(ref_root, head.decoder.gate, head.decoder.bias)
    # Same operations in the same order: expect equal to rounding; assert_close
    # with rtol 1e-6 for other BLAS or thread settings.
    torch.testing.assert_close(out.root, ref_root, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        out.leaves.reshape(5, grid * grid, dim), ref_leaves, rtol=1e-6, atol=1e-6
    )


# --- API contract ---------------------------------------------------------


def test_forward_returns_named_float32_shapes() -> None:
    head = _head(grid=3, dim=4)
    out = head(torch.randn(2, 3, 3, 4))
    assert isinstance(out, FlatReconstruction)
    assert out.root.shape == (2, 4)
    assert out.leaves.shape == (2, 3, 3, 4)
    assert out.root.dtype == out.leaves.dtype == torch.float32


def test_encode_equals_forward_root() -> None:
    head = _head(grid=3, dim=4)
    with torch.no_grad():
        head.encoder.bias.normal_()
    x = torch.randn(4, 3, 3, 4)
    torch.testing.assert_close(head.encode(x), head(x).root, rtol=1e-6, atol=1e-6)


def test_encode_output_is_float32_inference_tensor_without_grad() -> None:
    head = _head(grid=3, dim=4)
    out = head.encode(torch.randn(2, 3, 3, 4))
    assert out.dtype == torch.float32
    assert not out.requires_grad
    assert out.is_inference()


def test_forward_output_requires_grad_and_is_not_inference() -> None:
    out = _head(grid=3, dim=4)(torch.randn(2, 3, 3, 4))
    assert out.root.requires_grad and out.leaves.requires_grad
    assert not out.root.is_inference()


def test_fp16_input_is_accepted_and_upcast() -> None:
    head = _head(grid=3, dim=4)
    x16 = torch.randn(2, 3, 3, 4).to(torch.float16)
    out = head.encode(x16)
    assert out.dtype == torch.float32
    assert torch.equal(out, head.encode(x16.to(torch.float32)))
    assert head(x16).leaves.dtype == torch.float32


def test_fp16_sum_is_computed_in_float32() -> None:
    # 2048 + 1 is not representable in fp16 (spacing 2 above 2048): an fp16
    # sum would lose the 1. Gates saturated at 1 so the root is the plain sum.
    head = _head(grid=2, dim=1)
    with torch.no_grad():
        head.encoder.gate.fill_(40.0)
    x = torch.tensor([[[[2048.0], [1.0]], [[0.0], [0.0]]]], dtype=torch.float16)
    assert head.encode(x).tolist() == [[2049.0]]


def test_all_four_parameters_get_nonzero_gradient() -> None:
    head = _head(grid=3, dim=4)
    x = torch.randn(4, 3, 3, 4)
    out = head(x)
    loss = torch.nn.functional.mse_loss(out.leaves, x)
    loss.backward()
    for name, p in head.named_parameters():
        assert p.grad is not None, name
        assert float(p.grad.abs().sum()) > 0.0, name


def test_gradient_of_decoder_bias_by_hand() -> None:
    # loss = mean over all elements of (leaf - x)^2, so
    # d loss / d dec_bias_p,u = 2 * (leaf - x)_p,u / numel for one image.
    head = _head(grid=2, dim=1)
    x = torch.tensor([[[[1.0], [2.0]], [[3.0], [4.0]]]])
    out = head(x)
    torch.nn.functional.mse_loss(out.leaves, x).backward()
    expected = 2 * (out.leaves.detach() - x).reshape(4, 1) / 4
    assert head.decoder.bias.grad is not None
    torch.testing.assert_close(head.decoder.bias.grad, expected)


# --- input checks ---------------------------------------------------------


@pytest.mark.parametrize(
    "shape, dtype, match",
    [
        pytest.param((3, 3, 4), torch.float32, r"must be \(N, G, G, U\)", id="ndim3"),
        pytest.param(
            (1, 2, 3, 3, 4), torch.float32, r"must be \(N, G, G, U\)", id="ndim5"
        ),
        pytest.param((2, 3, 3, 4), torch.int64, "float tensor", id="int"),
        pytest.param((0, 3, 3, 4), torch.float32, "0 images", id="empty"),
        pytest.param((2, 3, 2, 4), torch.float32, "square", id="non-square"),
        pytest.param((2, 3, 3, 5), torch.float32, "U=5", id="wrong-dim"),
        pytest.param((2, 4, 4, 4), torch.float32, "G=4", id="wrong-grid"),
    ],
)
@pytest.mark.parametrize("method", ["encode", "forward"])
def test_inputs_are_rejected(
    method: str, shape: tuple[int, ...], dtype: torch.dtype, match: str
) -> None:
    head = _head(grid=3, dim=4)
    x = torch.zeros(shape, dtype=dtype)
    with pytest.raises(ValueError, match=match):
        getattr(head, method)(x)


def test_finite_inputs_give_finite_outputs() -> None:
    out = _head(grid=3, dim=4)(torch.randn(2, 3, 3, 4))
    assert math.isfinite(float(out.root.detach().sum()))
    assert math.isfinite(float(out.leaves.detach().sum()))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_leaf_grid_returns_float32_for_any_float_dtype(dtype: torch.dtype) -> None:
    head = _head(grid=3, dim=4)
    x = torch.randn(2, 3, 3, 4).to(dtype)
    assert head._leaf_grid(x).dtype == torch.float32
    assert head.encode(x).dtype == torch.float32
    assert head(x).leaves.dtype == torch.float32
