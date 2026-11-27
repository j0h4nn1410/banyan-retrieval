"""Smoke test: real CUB files -> load_rgb -> transform -> DinoEncoder."""

import os
from pathlib import Path

import pytest
import torch
from PIL import Image

from retrieval.data.cub import read_cub_meta
from retrieval.encoders.dino import DinoEncoder, EncoderConfig
from retrieval.encoders.transforms import build_transform, load_rgb


@pytest.fixture(scope="module")
def cub_root() -> Path:
    data_root = os.environ.get("RETRIEVAL_DATA_ROOT")
    if data_root is None:
        pytest.skip("RETRIEVAL_DATA_ROOT is not set")
    return Path(data_root) / "cub" / "CUB_200_2011"


@pytest.mark.slow
def test_encode_real_cub_images(cub_root: Path) -> None:
    meta = read_cub_meta(cub_root)
    grayscale = next(
        p for p in meta.paths if p.name == "Brewer_Blackbird_0028_2682.jpg"
    )
    paths = [meta.paths[0], meta.paths[-1], grayscale]
    with Image.open(grayscale) as image:
        assert image.mode == "L"  # the case load_rgb must handle

    encoder = DinoEncoder(EncoderConfig(source="final_norm", layer=None))
    transform = build_transform(encoder.transform_spec)
    pixels = torch.stack([transform(load_rgb(p)) for p in paths])
    assert pixels.shape == (3, 3, 256, 256)

    output = encoder.encode(pixels)
    assert output.cls.shape == (3, 384)
    assert output.patches.shape == (3, 16, 16, 384)
    assert torch.isfinite(output.cls).all()
    assert torch.isfinite(output.patches).all()
    # different images must not give the same features
    assert not torch.allclose(output.cls[0], output.cls[1])
