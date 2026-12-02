"""BanyanHead: config checks, init, and equality with the vendored code paths."""

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from retrieval.encoders.base import EncoderOutput
from retrieval.encoders.dino import EncoderConfig
from retrieval.eval.run import evaluate_methods, pool_all
from retrieval.features.extract import cache_key
from retrieval.features.store import FeatureStore, FeatureWriter
from retrieval.heads.banyan import model
from retrieval.heads.banyan.batched import batched_pyramid
from retrieval.heads.banyan.funcs import Compose, Decompose
from retrieval.heads.banyan.model import GATE_INIT, BanyanConfig, BanyanHead
from retrieval.heads.banyan.structure import Node, build_pyramid, decompose
from retrieval.index.exact import exact_search
from retrieval.postprocess import fit_standardiser, postprocess

FIXTURES = Path(__file__).parents[1] / "fixtures"

# Comparison with recorded or reference outputs: assert_close, not bit equality.
# The golden fixtures were recorded with 1 CPU thread; these tests run at the
# default thread count, and the thread count can change float bits. Bit
# equality on 1 thread is tested in test_vendored_equivalence.py.
RTOL = 1e-6
ATOL = 1e-6


def _head(dim: int = 8, **kwargs: Any) -> BanyanHead:
    return BanyanHead(BanyanConfig(dim=dim, **kwargs))


def _gates(head: BanyanHead) -> list[torch.Tensor]:
    return [
        head.compose.comp_l,
        head.compose.comp_r,
        head.decompose.decomp_l,
        head.decompose.decomp_r,
    ]


# --- config ---------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"k": 3}, id="k3-matmul"),
        pytest.param({"k": 4, "score_chunk": 8}, id="k4-matmul-chunk"),
        pytest.param({"k": 3, "score_kernel": "uniform"}, id="k3-uniform-no-chunk"),
        pytest.param({"score_chunk": 8}, id="k2-matmul-chunk"),
        pytest.param({"k": 1}, id="k1"),
        pytest.param({"score_kernel": "einsum"}, id="unknown-kernel"),
        pytest.param(
            {"k": 2, "score_kernel": "uniform", "score_chunk": 0}, id="chunk0"
        ),
        pytest.param({"dim": 0}, id="dim0"),
    ],
)
def test_config_rejects(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        BanyanConfig(**{"dim": 8, **kwargs})


def test_config_accepts_k3_with_uniform_kernel_and_chunk() -> None:
    config = BanyanConfig(dim=8, k=3, score_kernel="uniform", score_chunk=4)
    assert config.k == 3


def test_config_defaults() -> None:
    config = BanyanConfig(dim=384)
    assert (config.k, config.score_kernel, config.score_chunk, config.seed) == (
        2,
        "matmul",
        None,
        0,
    )


# --- init -----------------------------------------------------------------


def test_head_passes_gate_init_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    # The vendored default (0.6, 0.9) is the init that failed; the head must
    # never fall back to it.
    seen: list[object] = []

    class SpyCompose(Compose):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append(kwargs.get("gate_init"))
            super().__init__(*args, **kwargs)

    class SpyDecompose(Decompose):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.append(kwargs.get("gate_init"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(model, "Compose", SpyCompose)
    monkeypatch.setattr(model, "Decompose", SpyDecompose)
    _head()
    assert GATE_INIT == (-0.2, 0.2)
    assert seen == [(-0.2, 0.2), (-0.2, 0.2)]


def test_gates_lie_in_init_range_and_biases_are_zero() -> None:
    head = _head(dim=384)
    for gate in _gates(head):
        assert gate.min() >= -0.2 and gate.max() <= 0.2
        # spread over the range, not a constant
        assert gate.max() - gate.min() > 0.3
    for bias in (head.compose.cb, head.decompose.lb, head.decompose.rb):
        assert torch.equal(bias, torch.zeros(384))


@pytest.mark.parametrize("dim, expected", [(384, 2_688), (32, 224), (1, 7)])
def test_param_count_is_7u(dim: int, expected: int) -> None:
    head = _head(dim=dim)
    assert sum(p.numel() for p in head.parameters()) == expected


def test_same_seed_same_weights_other_seed_other_weights() -> None:
    a, b, c = _head(seed=3), _head(seed=3), _head(seed=4)
    for pa, pb, pc in zip(_gates(a), _gates(b), _gates(c), strict=True):
        assert torch.equal(pa, pb)
        assert not torch.equal(pa, pc)


def test_building_a_head_leaves_the_global_rng_alone() -> None:
    torch.manual_seed(123)
    expected = torch.rand(5)
    torch.manual_seed(123)
    _head(seed=7)
    assert torch.equal(torch.rand(5), expected)


def test_seed_0_reproduces_fixture_weights() -> None:
    # The fixtures were made with manual_seed(0), then Compose, then Decompose,
    # both with gate_init (-0.2, 0.2). CPU uniform_ draws are deterministic.
    fx = torch.load(FIXTURES / "golden_g16_u32.pt")
    head = _head(dim=32, seed=0)
    for name, value in fx["comp"].items():
        assert torch.equal(head.compose.state_dict()[name], value), name
    for name, value in fx["dec"].items():
        assert torch.equal(head.decompose.state_dict()[name], value), name


# --- encode / forward vs the vendored code ---------------------------------


@pytest.mark.parametrize("name", ["g8_u768", "g16_u32"])
def test_encode_and_forward_match_golden_fixtures(name: str) -> None:
    fx = torch.load(FIXTURES / f"golden_{name}.pt")
    leaves = fx["leaves"]  # (B, G, G, U)
    head = _head(dim=leaves.shape[-1], k=fx["meta"]["k"])
    head.compose.load_state_dict(fx["comp"])
    head.decompose.load_state_dict(fx["dec"])

    root = head.encode(leaves)
    torch.testing.assert_close(root, fx["root"], rtol=RTOL, atol=ATOL)

    with torch.no_grad():
        out = head(leaves)
    torch.testing.assert_close(out.root, fx["root"], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(out.leaves, fx["downs"], rtol=RTOL, atol=ATOL)
    assert len(out.schedules) == leaves.shape[1] - 1  # G - 1 levels at k=2


def _reference(
    image: torch.Tensor, head: BanyanHead
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-node reference path for one image (G, G, U) -> root (U,), leaf downs."""
    g = image.shape[0]
    grid = [
        [Node(frozenset({(r, c)}), image[r, c]) for c in range(g)] for r in range(g)
    ]
    root, _ = build_pyramid(grid, head.compose, head.config.k)
    decompose(root, head.decompose)
    downs = torch.stack([torch.stack([n.down for n in row]) for row in grid])
    return root.up, downs


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"k": 2}, id="k2-matmul"),
        pytest.param({"k": 3, "score_kernel": "uniform", "score_chunk": 2}, id="k3"),
    ],
)
def test_encode_and_forward_match_reference_path(kwargs: dict[str, Any]) -> None:
    # Random leaves: no exact cosine ties, so both paths build the same trees.
    torch.manual_seed(0)
    leaves = torch.randn(3, 4, 4, 8)
    head = _head(dim=8, seed=1, **kwargs)
    with torch.no_grad():
        roots = head.encode(leaves)
        out = head(leaves)
        for b in range(leaves.shape[0]):
            ref_root, ref_downs = _reference(leaves[b], head)
            torch.testing.assert_close(roots[b], ref_root, rtol=RTOL, atol=ATOL)
            torch.testing.assert_close(out.leaves[b], ref_downs, rtol=RTOL, atol=ATOL)


def test_k_larger_than_grid_is_clamped() -> None:
    leaves = torch.randn(2, 4, 4, 8)
    roots = [
        _head(k=k, score_kernel="uniform", score_chunk=1).encode(leaves) for k in (4, 9)
    ]
    assert torch.equal(roots[0], roots[1])


def test_encode_calls_batched_pyramid_with_float32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[torch.dtype] = []

    def spy(leaf_grid: torch.Tensor, *args: Any) -> Any:
        calls.append(leaf_grid.dtype)
        return batched_pyramid(leaf_grid, *args)

    monkeypatch.setattr(model, "batched_pyramid", spy)
    _head().encode(torch.randn(2, 4, 4, 8, dtype=torch.float16))
    assert calls == [torch.float32]


# --- encode contract ------------------------------------------------------


def test_single_image_tiny_grid_smoke() -> None:
    torch.manual_seed(0)
    image = torch.randn(1, 4, 4, 8)
    head = _head()

    root = head.encode(image)
    assert root.shape == (1, 8) and torch.isfinite(root).all()

    out = head(image)
    assert out.leaves.shape == (1, 4, 4, 8)
    assert len(out.schedules) == 3  # 4 -> 3 -> 2 -> 1
    loss = F.mse_loss(out.leaves, image)
    loss.backward()
    assert torch.isfinite(loss)
    for p in head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0


@pytest.mark.parametrize("g", [2, 3, 5, 8])
def test_encode_shape_dtype_no_grad(g: int) -> None:
    root = _head().encode(torch.randn(3, g, g, 8))
    assert root.shape == (3, 8)
    assert root.dtype == torch.float32
    assert not root.requires_grad


def test_encode_returns_inference_tensor() -> None:
    root = _head().encode(torch.randn(2, 4, 4, 8))
    assert root.is_inference()
    assert not root.requires_grad


def test_forward_keeps_gradients() -> None:
    out = _head()(torch.randn(2, 4, 4, 8))
    for tensor in (out.root, out.leaves):
        assert not tensor.is_inference()
        assert tensor.requires_grad


def test_encode_output_works_as_pooler_downstream(tmp_path: Path) -> None:
    """Inference tensors survive chunked pool_all, cat, standardise and search."""
    g, u = 4, 8
    labels = np.repeat(np.arange(101, 105, dtype=np.int64), 5)  # 4 classes x 5
    n = len(labels)
    torch.manual_seed(0)
    patches = torch.randn(n, g, g, u)
    ids = np.arange(1, n + 1, dtype=np.int64)
    key = cache_key(EncoderConfig(source="final_norm", layer=None))
    writer = FeatureWriter(tmp_path / "cache", key, ids)
    writer.append(EncoderOutput(torch.randn(n, u), patches))
    writer.close()
    store = FeatureStore(tmp_path / "cache", key, ids)

    head = _head(dim=u)
    pooled = pool_all(store, {"banyan": lambda out: head.encode(out.patches)}, 7)
    roots = pooled["banyan"]  # 3 chunks of 7, 7, 6 rows, concatenated
    assert roots.shape == (n, u) and roots.dtype == torch.float32
    whole = head.encode(store.read(np.arange(n, dtype=np.int64)).patches)
    torch.testing.assert_close(roots, whole, rtol=RTOL, atol=ATOL)

    train = roots[:10]
    stats = fit_standardiser(train)
    embedded = postprocess(roots, stats)
    assert torch.isfinite(embedded).all()
    torch.testing.assert_close(embedded.norm(dim=1), torch.ones(n))
    top = exact_search(embedded, embedded, 3)
    assert top.shape == (n, 3)

    train_idx = np.arange(10, dtype=np.int64)
    eval_idx = np.arange(10, n, dtype=np.int64)
    results = evaluate_methods(pooled, train_idx, eval_idx, labels[eval_idx])
    assert results["banyan"].dim == u


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_low_or_high_precision_input_equals_same_values_in_fp32(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 6, 6, 8).to(dtype)
    head = _head()
    assert torch.equal(head.encode(x), head.encode(x.float()))


@pytest.mark.parametrize(
    "shape, dtype",
    [
        pytest.param((2, 4, 5, 8), torch.float32, id="not-square"),
        pytest.param((2, 4, 4, 9), torch.float32, id="wrong-U"),
        pytest.param((4, 4, 8), torch.float32, id="3-dims"),
        pytest.param((0, 4, 4, 8), torch.float32, id="no-images"),
        pytest.param((2, 4, 4, 8), torch.int64, id="integer"),
    ],
)
def test_encode_rejects(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    with pytest.raises(ValueError):
        _head().encode(torch.zeros(shape, dtype=dtype))


def test_encode_is_deterministic_and_per_image() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 5, 5, 8)
    head = _head()
    full = head.encode(x)
    assert torch.equal(full, _head().encode(x))
    # each image is encoded on its own: batching does not change its root
    torch.testing.assert_close(head.encode(x[2:3]), full[2:3], rtol=RTOL, atol=ATOL)


# --- real cache (train-class rows only) -----------------------------------


@pytest.mark.slow
def test_encode_on_64_train_class_cache_rows() -> None:
    from retrieval.data.cub import dml_split, read_cub_meta
    from retrieval.encoders.dino import EncoderConfig
    from retrieval.features.extract import cache_key
    from retrieval.features.store import FeatureStore

    data_root = os.environ.get("RETRIEVAL_DATA_ROOT")
    if data_root is None:
        pytest.skip("RETRIEVAL_DATA_ROOT is not set")
    root_dir = Path(data_root)
    cache_dir = root_dir / "features" / "cub-dinov3-vits16-final_norm-256"
    meta = read_cub_meta(root_dir / "cub" / "CUB_200_2011")

    rows = np.arange(64, dtype=np.int64)
    # rows 0..63 are train-class images (classes 1-100); never read eval rows
    assert np.array_equal(dml_split(meta.labels).train_idx[:64], rows)

    key = cache_key(EncoderConfig(source="final_norm", layer=None))
    store = FeatureStore(cache_dir, key, meta.image_ids)
    patches = store.read(rows).patches.to(torch.float16)  # as stored on disk
    g, u = store.manifest.grid, store.manifest.dim
    assert patches.shape == (64, g, g, u)

    head = _head(dim=u)
    head.encode(patches[:2])  # warm-up
    start = time.perf_counter()
    roots = head.encode(patches)
    ms = (time.perf_counter() - start) * 1000
    print(f"\nBanyanHead.encode CPU, B=64, G={g}, U={u}: {ms:.0f} ms/batch")

    assert roots.shape == (64, u) and roots.dtype == torch.float32
    assert torch.isfinite(roots).all()
