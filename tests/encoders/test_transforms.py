import dataclasses
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from retrieval.encoders.transforms import (
    TransformSpec,
    build_transform,
    load_rgb,
    transform_hash,
)


def test_transform_hash_is_stable() -> None:
    assert transform_hash(TransformSpec()) == transform_hash(TransformSpec())
    assert re.fullmatch(r"[0-9a-f]{16}", transform_hash(TransformSpec()))


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"size": 224}, id="size"),
        pytest.param({"resize": "squash"}, id="resize"),
        pytest.param({"mean": (0.5, 0.5, 0.5)}, id="mean"),
    ],
)
def test_transform_hash_changes(changes: dict[str, Any]) -> None:
    changed = dataclasses.replace(TransformSpec(), **changes)
    assert transform_hash(changed) != transform_hash(TransformSpec())


@pytest.mark.parametrize(
    "width, height",
    [
        pytest.param(500, 300, id="landscape"),
        pytest.param(300, 500, id="portrait"),
        pytest.param(121, 120, id="near_square_upscale"),
    ],
)
def test_build_transform_output_shape(width: int, height: int) -> None:
    out = build_transform(TransformSpec())(Image.new("RGB", (width, height)))
    assert out.shape == (3, 256, 256)
    assert out.dtype == torch.float32


# Normalised colours, (v/255 - mean) / std per channel. Hand calc for red:
# (1 - 0.485)/0.229 = 2.2489, (0 - 0.456)/0.224 = -2.0357, (0 - 0.406)/0.225 = -1.8044
RED = torch.tensor([2.2489, -2.0357, -1.8044])
GREEN = torch.tensor([-2.1179, 2.4286, -1.8044])
BLUE = torch.tensor([-2.1179, -2.0357, 2.6400])


def _stripes() -> Image.Image:
    img = Image.new("RGB", (768, 256), (255, 0, 0))  # PIL size is (width, height)
    img.paste((0, 255, 0), (256, 0, 512, 256))
    img.paste((0, 0, 255), (512, 0, 768, 256))
    return img


@pytest.mark.parametrize(
    "resize, probes",
    [
        # 768x256: shorter side is already 256, so no resize; the centre crop keeps
        # columns 256..511 = the green stripe, at every pixel.
        pytest.param(
            "shorter_side_crop", [(0, GREEN), (128, GREEN), (255, GREEN)], id="crop"
        ),
        # 768x256 -> 256x256: each stripe shrinks to ~85 columns
        # (0-84 red, 85-170 green, 171-255 blue).
        pytest.param("squash", [(10, RED), (128, GREEN), (245, BLUE)], id="squash"),
    ],
)
def test_build_transform_stripes(
    resize: str, probes: list[tuple[int, torch.Tensor]]
) -> None:
    out = build_transform(TransformSpec(resize=resize))(_stripes())  # type: ignore[arg-type]
    for col, colour in probes:
        torch.testing.assert_close(out[:, 128, col], colour, atol=1e-4, rtol=0)


def test_load_rgb_converts_grayscale(tmp_path: Path) -> None:
    Image.new("L", (4, 4), 200).save(tmp_path / "g.png")
    img = load_rgb(tmp_path / "g.png")
    assert img.mode == "RGB"
    assert img.getpixel((0, 0)) == (200, 200, 200)  # gray 200 -> R=G=B=200
