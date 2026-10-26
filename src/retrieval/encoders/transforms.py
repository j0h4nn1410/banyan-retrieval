import dataclasses
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torchvision.transforms.v2 as transforms
from PIL import Image


@dataclass(frozen=True)
class TransformSpec:
    size: int = 256
    resize: Literal["shorter_side_crop", "squash"] = "shorter_side_crop"
    interpolation: Literal["bilinear"] = "bilinear"
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    version: int = 1


def transform_hash(spec: TransformSpec) -> str:
    json_str = json.dumps(dataclasses.asdict(spec), sort_keys=True)
    json_bytes = json_str.encode("utf-8")
    hash_obj = hashlib.sha256(json_bytes)

    return hash_obj.hexdigest()[:16]


_INTERPOLATION = {
    "bilinear": transforms.InterpolationMode.BILINEAR,
}


def build_transform(spec: TransformSpec) -> Callable[[Image.Image], torch.Tensor]:
    resize_size = (
        spec.size if spec.resize == "shorter_side_crop" else (spec.size, spec.size)
    )

    crop = (
        [transforms.CenterCrop(spec.size)] if spec.resize == "shorter_side_crop" else []
    )

    return transforms.Compose(
        [
            transforms.Resize(
                resize_size,
                interpolation=_INTERPOLATION[spec.interpolation],
                antialias=True,
            ),
            *crop,
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=spec.mean, std=spec.std),
        ]
    )


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")
