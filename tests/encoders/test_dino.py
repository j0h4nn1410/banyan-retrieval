import dataclasses

import pytest
import torch
from transformers import AutoModel

from retrieval.encoders.dino import DinoEncoder, EncoderConfig, check_pixels
from retrieval.encoders.transforms import TransformSpec

MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"


@pytest.mark.parametrize(
    "source, layer",
    [
        pytest.param("final_norm", None, id="final_norm"),
        pytest.param("hidden_state", 0, id="embedding_output"),
        pytest.param("hidden_state", 12, id="last_block_pre_norm"),
    ],
)
def test_config_accepts(source: str, layer: int | None) -> None:
    config = EncoderConfig(source=source, layer=layer)  # type: ignore[arg-type]
    assert (config.source, config.layer) == (source, layer)


def test_config_defaults() -> None:
    config = EncoderConfig(source="final_norm", layer=None)
    assert config.model_id == "facebook/dinov3-vits16-pretrain-lvd1689m"
    assert config.device == "cpu"
    assert config.transform_spec == TransformSpec()


def test_config_is_frozen() -> None:
    config = EncoderConfig(source="final_norm", layer=None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.device = "cuda"  # type: ignore[misc]


@pytest.mark.parametrize(
    "source, layer, match",
    [
        pytest.param(
            "final_norm",
            3,
            r"source 'final_norm' needs layer=None, got layer=3",
            id="norm_with_layer",
        ),
        pytest.param(
            "hidden_state",
            None,
            r"source 'hidden_state' needs an int layer >= 0, got layer=None",
            id="state_no_layer",
        ),
        pytest.param(
            "hidden_state",
            -1,
            r"source 'hidden_state' needs an int layer >= 0, got layer=-1",
            id="negative_layer",
        ),
        pytest.param(
            "pre_norm",
            None,
            r"source must be 'final_norm' or 'hidden_state', got 'pre_norm'",
            id="unknown_source",
        ),
    ],
)
def test_config_rejects(source: str, layer: int | None, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        EncoderConfig(source=source, layer=layer)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "shape, patch_size, expected",
    [
        pytest.param((1, 3, 256, 256), 16, 16, id="dinov3_256"),
        pytest.param((2, 3, 224, 224), 16, 14, id="dinov3_224"),
        pytest.param((1, 3, 224, 224), 14, 16, id="dinov2_224"),
    ],
)
def test_check_pixels_accepts(
    shape: tuple[int, int, int, int], patch_size: int, expected: int
) -> None:
    pixels = torch.zeros(shape, dtype=torch.float32)
    assert check_pixels(pixels, patch_size) == expected


@pytest.mark.parametrize(
    "pixels, match",
    [
        pytest.param(
            torch.zeros(3, 256, 256),
            r"pixels must have 4 dimensions \(N, 3, H, W\), got 3",
            id="no_batch_dim",
        ),
        pytest.param(
            torch.zeros(1, 3, 256, 256, dtype=torch.uint8),
            r"pixels must be float32, got torch.uint8",
            id="uint8",
        ),
        pytest.param(
            torch.zeros(1, 1, 256, 256),
            r"pixels must have 3 channels, got 1",
            id="grayscale",
        ),
        pytest.param(
            torch.zeros(1, 3, 256, 224),
            r"pixels must be square, got H=256, W=224",
            id="not_square",
        ),
        pytest.param(
            torch.zeros(1, 3, 250, 250),
            r"image_size 250 is not a multiple of patch_size 16",
            id="not_multiple",
        ),
    ],
)
def test_check_pixels_rejects(pixels: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        check_pixels(pixels, patch_size=16)


@pytest.fixture(scope="module")
def encoder() -> DinoEncoder:
    return DinoEncoder(EncoderConfig(source="final_norm", layer=None))


@pytest.fixture(scope="module")
def hf_model() -> torch.nn.Module:
    """The same weights called directly, as the reference for encode()."""
    return AutoModel.from_pretrained(MODEL_ID, dtype=torch.float32).eval()


def _random_pixels(n: int, size: int = 256) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(n, 3, size, size, generator=generator)


@pytest.mark.slow
def test_encoder_properties(encoder: DinoEncoder) -> None:
    assert encoder.model_id == MODEL_ID
    assert encoder.patch_size == 16
    assert encoder.num_registers == 4
    assert encoder.transform_spec == TransformSpec()


@pytest.mark.slow
def test_encoder_rejects_layer_beyond_depth() -> None:
    # 12 blocks -> hidden_states[0..12]
    config = EncoderConfig(source="hidden_state", layer=13)
    with pytest.raises(ValueError, match=r"layer must be <= 12 .* got layer=13"):
        DinoEncoder(config)


@pytest.mark.slow
def test_encoder_rejects_bad_transform_size() -> None:
    config = EncoderConfig(
        source="final_norm", layer=None, transform_spec=TransformSpec(size=250)
    )
    with pytest.raises(ValueError, match=r"image_size 250 is not a multiple"):
        DinoEncoder(config)


@pytest.mark.slow
@pytest.mark.parametrize(
    "size, grid",
    [
        pytest.param(256, 16, id="256"),
        pytest.param(224, 14, id="224"),
    ],
)
def test_encode_shapes(encoder: DinoEncoder, size: int, grid: int) -> None:
    output = encoder.encode(_random_pixels(2, size))
    assert output.cls.shape == (2, 384)
    assert output.patches.shape == (2, grid, grid, 384)


@pytest.mark.slow
def test_encode_final_norm_matches_hf(
    encoder: DinoEncoder, hf_model: torch.nn.Module
) -> None:
    pixels = _random_pixels(1)
    with torch.inference_mode():
        hidden = hf_model(pixel_values=pixels).last_hidden_state  # (1, 261, 384)
    output = encoder.encode(pixels)
    # token layout: 1 CLS, 4 registers, 256 patches
    torch.testing.assert_close(output.cls, hidden[:, 0])
    torch.testing.assert_close(output.patches, hidden[:, 5:].reshape(1, 16, 16, 384))


@pytest.mark.slow
@pytest.mark.parametrize(
    "layer",
    [
        pytest.param(0, id="embedding_output"),
        pytest.param(12, id="last_block_pre_norm"),
    ],
)
def test_encode_hidden_state_matches_hf(hf_model: torch.nn.Module, layer: int) -> None:
    pixels = _random_pixels(1)
    with torch.inference_mode():
        reference = hf_model(pixel_values=pixels, output_hidden_states=True)
        hidden = reference.hidden_states[layer]
    config = EncoderConfig(source="hidden_state", layer=layer)
    output = DinoEncoder(config).encode(pixels)
    torch.testing.assert_close(output.cls, hidden[:, 0])
    torch.testing.assert_close(output.patches, hidden[:, 5:].reshape(1, 16, 16, 384))


@pytest.mark.slow
def test_final_norm_differs_from_last_block(encoder: DinoEncoder) -> None:
    pixels = _random_pixels(1)
    pre_norm = DinoEncoder(EncoderConfig(source="hidden_state", layer=12))
    after = encoder.encode(pixels).patches
    before = pre_norm.encode(pixels).patches
    assert not torch.allclose(after, before)


@pytest.mark.slow
def test_encode_batch_matches_single(encoder: DinoEncoder) -> None:
    pixels = _random_pixels(2)
    both = encoder.encode(pixels)
    second = encoder.encode(pixels[1:])
    torch.testing.assert_close(both.cls[1:], second.cls)
    torch.testing.assert_close(both.patches[1:], second.patches)


@pytest.mark.slow
def test_encode_output_is_frozen_float32(encoder: DinoEncoder) -> None:
    output = encoder.encode(_random_pixels(1))
    for tensor in output:
        assert tensor.dtype == torch.float32
        assert tensor.device.type == "cpu"
        assert not tensor.requires_grad
        assert tensor.is_inference()


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_encode_gpu_matches_cpu(encoder: DinoEncoder) -> None:
    pixels = _random_pixels(1)
    config = EncoderConfig(source="final_norm", layer=None, device="cuda")
    on_gpu = DinoEncoder(config).encode(pixels)  # CPU input: encode() moves it
    on_cpu = encoder.encode(pixels)
    assert on_gpu.patches.device.type == "cuda"
    # CPU and GPU kernels round differently, so compare with a tolerance
    torch.testing.assert_close(on_gpu.cls.cpu(), on_cpu.cls, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        on_gpu.patches.cpu(), on_cpu.patches, rtol=1e-3, atol=1e-3
    )
