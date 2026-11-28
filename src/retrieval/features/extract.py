"""Encode every CUB image once and save the features as one feature cache.

Run:
    uv run python -m retrieval.features.extract --out ~/data/features/cub-dinov3-s16

Rows are written in CubMeta order, so row i of the cache is CubMeta position i
(and `dml_split` positions index the cache directly).
"""

import argparse
import dataclasses
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from retrieval.data.cub import read_cub_meta
from retrieval.encoders.base import Encoder
from retrieval.encoders.dino import DinoEncoder, EncoderConfig
from retrieval.encoders.transforms import (
    TransformSpec,
    build_transform,
    load_rgb,
    transform_hash,
)
from retrieval.features.store import CacheKey, FeatureWriter, Manifest

RUN_LOG = "extract_run.json"


def cache_key(config: EncoderConfig) -> CacheKey:
    """The CacheKey that features made with `config` are stored under.

    The extraction (writing) and the runner (reading) both call this, so the
    two sides cannot build different keys for the same settings.
    """
    return CacheKey(
        model_id=config.model_id,
        source=config.source,
        layer=config.layer,
        input_size=config.transform_spec.size,
        transform_hash=transform_hash(config.transform_spec),
    )


class ImageFiles(Dataset[torch.Tensor]):
    """Image files -> pixels (3, S, S) float32, in the order of `paths`."""

    def __init__(self, paths: list[Path], spec: TransformSpec) -> None:
        self._paths = paths
        self._transform = build_transform(spec)

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self._transform(load_rgb(self._paths[index]))


def extract(
    encoder: Encoder,
    paths: list[Path],
    image_ids: NDArray[np.int64],
    key: CacheKey,
    out: Path,
    batch_size: int,
    num_workers: int = 0,
) -> Manifest:
    """Encode `paths` in order and write cls (N, U) and patches (N, G, G, U).

    Args:
        encoder: any Encoder; its transform_spec decides the preprocessing.
        paths: N image files; row i of the cache comes from paths[i].
        image_ids: (N,) int64, image_ids[i] is the id of paths[i].
        key: recorded in the manifest (see `cache_key`).
        out: cache directory; must not already hold a complete cache.
        batch_size: images per forward pass.
        num_workers: DataLoader worker processes that decode images.

    Returns:
        The manifest of the finished cache.
    """
    if len(paths) != image_ids.size:
        raise ValueError(
            f"got {len(paths)} paths but {image_ids.size} image ids; expected equal"
        )
    writer = FeatureWriter(out, key, image_ids)
    # shuffle=False keeps the order of `paths`: the writer stores rows in append order.
    loader = DataLoader(
        ImageFiles(paths, encoder.transform_spec),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    start = time.perf_counter()
    done = 0
    for batch, pixels in enumerate(loader, start=1):
        writer.append(encoder.encode(pixels))
        done += pixels.shape[0]
        if batch % 20 == 0 or done == len(paths):
            rate = done / (time.perf_counter() - start)
            print(f"{done}/{len(paths)} images, {rate:.0f} images/s", flush=True)
    return writer.close()


@dataclass(frozen=True)
class ExtractConfig:
    """Everything one extraction run depends on; saved next to the cache."""

    out: Path
    data_root: Path
    source: Literal["final_norm", "hidden_state"] = "final_norm"
    layer: int | None = None
    model_id: str = EncoderConfig.model_id
    device: str = "cuda"
    batch_size: int = 64
    num_workers: int = 4
    limit: int | None = None  # first N images only, for smoke runs
    seed: int = 0


def parse_args(argv: list[str] | None = None) -> ExtractConfig:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="cache directory")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=os.environ.get("RETRIEVAL_DATA_ROOT"),
        help="defaults to $RETRIEVAL_DATA_ROOT",
    )
    parser.add_argument(
        "--source", choices=["final_norm", "hidden_state"], default="final_norm"
    )
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--model-id", default=ExtractConfig.model_id)
    parser.add_argument("--device", default=ExtractConfig.device)
    parser.add_argument("--batch-size", type=int, default=ExtractConfig.batch_size)
    parser.add_argument("--num-workers", type=int, default=ExtractConfig.num_workers)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=ExtractConfig.seed)
    args = parser.parse_args(argv)
    if args.data_root is None:
        parser.error("set RETRIEVAL_DATA_ROOT or pass --data-root")
    if args.limit is not None and args.limit < 1:
        parser.error(f"--limit must be >= 1, got {args.limit}")
    return ExtractConfig(**vars(args))


def main(argv: list[str] | None = None) -> Manifest:
    config = parse_args(argv)
    # Extraction has no randomness; the seed is set and logged as for every run.
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    meta = read_cub_meta(config.data_root / "cub" / "CUB_200_2011")
    count = len(meta.paths) if config.limit is None else config.limit
    encoder_config = EncoderConfig(
        source=config.source,
        layer=config.layer,
        model_id=config.model_id,
        device=config.device,
    )
    encoder = DinoEncoder(encoder_config)

    start = time.perf_counter()
    manifest = extract(
        encoder,
        meta.paths[:count],
        meta.image_ids[:count],
        cache_key(encoder_config),
        config.out,
        config.batch_size,
        config.num_workers,
    )
    seconds = time.perf_counter() - start

    log = {
        "config": dataclasses.asdict(config),
        "manifest": dataclasses.asdict(manifest),
        "seconds": round(seconds, 1),
        "device_name": (
            torch.cuda.get_device_name() if config.device.startswith("cuda") else "cpu"
        ),
        "torch": torch.__version__,
    }
    (config.out / RUN_LOG).write_text(json.dumps(log, indent=2, default=str))
    print(f"wrote {manifest.count} rows to {config.out} in {seconds:.0f} s")
    return manifest


if __name__ == "__main__":
    main()
