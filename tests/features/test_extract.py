import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from retrieval.data.cub import read_cub_meta
from retrieval.encoders.base import EncoderOutput
from retrieval.encoders.dino import DinoEncoder, EncoderConfig
from retrieval.encoders.transforms import (
    TransformSpec,
    build_transform,
    load_rgb,
    transform_hash,
)
from retrieval.features.extract import (
    RUN_LOG,
    ImageFiles,
    cache_key,
    extract,
    main,
)
from retrieval.features.store import FeatureStore
from retrieval.pooling import mean_pool

SPEC = TransformSpec(size=32)  # patch 16 -> G = 2


class FakeEncoder:
    """Implements Encoder without weights: patches = 16x16 average of the pixels."""

    model_id = "fake/encoder"
    patch_size = 16
    transform_spec = SPEC

    def encode(self, pixels: torch.Tensor) -> EncoderOutput:
        # (N, 3, 32, 32) -> (N, 3, 2, 2) -> (N, 2, 2, 3): U = 3 colour channels
        patches = F.avg_pool2d(pixels, self.patch_size).permute(0, 2, 3, 1)
        return EncoderOutput(patches.mean(dim=(1, 2)), patches)


def _images(directory: Path) -> list[Path]:
    """5 small images of different sizes and modes; the colour grows with i."""
    paths = []
    for i, (size, mode) in enumerate(
        [
            ((40, 30), "RGB"),
            ((30, 40), "RGB"),
            ((50, 50), "L"),
            ((64, 48), "RGB"),
            ((33, 77), "RGB"),
        ]
    ):
        path = directory / f"img{i}.png"
        Image.new(mode, size, color=40 * i if mode == "L" else (40 * i, 10, 200)).save(
            path
        )
        paths.append(path)
    return paths


@pytest.mark.parametrize(
    "source, layer",
    [
        pytest.param("final_norm", None, id="final_norm"),
        pytest.param("hidden_state", 6, id="hidden_state"),
    ],
)
def test_cache_key_copies_the_config(source: str, layer: int | None) -> None:
    config = EncoderConfig(source=source, layer=layer, transform_spec=SPEC)  # type: ignore[arg-type]
    key = cache_key(config)
    assert key.model_id == config.model_id
    assert key.source == source
    assert key.layer == layer
    assert key.input_size == 32
    assert key.transform_hash == transform_hash(SPEC)


def test_image_files_keeps_order_and_shape(tmp_path: Path) -> None:
    paths = _images(tmp_path)
    dataset = ImageFiles(paths, SPEC)
    transform = build_transform(SPEC)
    assert len(dataset) == 5
    for i in range(5):
        pixels = dataset[i]
        assert pixels.shape == (3, 32, 32)  # grayscale "L" image also gives 3 channels
        assert torch.equal(pixels, transform(load_rgb(paths[i])))


def test_extract_round_trip(tmp_path: Path) -> None:
    paths = _images(tmp_path)
    ids = np.array([101, 102, 103, 104, 105], dtype=np.int64)
    key = cache_key(EncoderConfig(source="final_norm", layer=None, transform_spec=SPEC))
    out = tmp_path / "cache"

    # batch 2 for 5 images: batches of 2, 2, 1, so the short last batch is covered
    manifest = extract(FakeEncoder(), paths, ids, key, out, batch_size=2)
    assert (manifest.count, manifest.grid, manifest.dim) == (5, 2, 3)

    store = FeatureStore(out, key, ids)
    cached = store.read(np.arange(5))
    transform = build_transform(SPEC)
    direct = FakeEncoder().encode(torch.stack([transform(load_rgb(p)) for p in paths]))
    # the only difference allowed is the float16 rounding of the cache
    assert torch.equal(cached.cls, direct.cls.half().float())
    assert torch.equal(cached.patches, direct.patches.half().float())


def test_extract_rejects_ids_of_other_length(tmp_path: Path) -> None:
    paths = _images(tmp_path)
    key = cache_key(EncoderConfig(source="final_norm", layer=None, transform_spec=SPEC))
    with pytest.raises(ValueError, match=r"got 5 paths but 4 image ids"):
        extract(FakeEncoder(), paths, np.arange(4), key, tmp_path / "c", batch_size=2)


# ---- real model and real CUB ---------------------------------------------------


@pytest.fixture(scope="module")
def data_root() -> Path:
    value = os.environ.get("RETRIEVAL_DATA_ROOT")
    if value is None:
        pytest.skip("RETRIEVAL_DATA_ROOT is not set")
    return Path(value)


@pytest.mark.slow
def test_cached_features_match_direct_encode(data_root: Path, tmp_path: Path) -> None:
    meta = read_cub_meta(data_root / "cub" / "CUB_200_2011")
    paths, ids = meta.paths[:8], meta.image_ids[:8]
    config = EncoderConfig(source="final_norm", layer=None)
    encoder = DinoEncoder(config)

    extract(encoder, paths, ids, cache_key(config), tmp_path, batch_size=3)
    cached = FeatureStore(tmp_path, cache_key(config), ids).read(np.arange(8))

    transform = build_transform(encoder.transform_spec)
    direct = encoder.encode(torch.stack([transform(load_rgb(p)) for p in paths]))
    # float16 keeps 11 significant bits: relative rounding error <= 2**-11
    torch.testing.assert_close(cached.cls, direct.cls, rtol=2**-11, atol=1e-6)
    torch.testing.assert_close(cached.patches, direct.patches, rtol=2**-11, atol=1e-6)
    # pooling the cache gives the same answer as pooling fresh features
    torch.testing.assert_close(
        mean_pool(cached.patches), mean_pool(direct.patches), rtol=1e-3, atol=1e-3
    )


@pytest.mark.slow
def test_main_writes_cache_and_run_log(data_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "cache"
    argv = ["--out", str(out), "--data-root", str(data_root), "--device", "cpu"]
    manifest = main([*argv, "--limit", "4", "--num-workers", "0"])
    assert (manifest.count, manifest.grid, manifest.dim) == (4, 16, 384)

    log = json.loads((out / RUN_LOG).read_text())
    assert log["config"]["source"] == "final_norm"
    assert log["config"]["seed"] == 0
    assert log["manifest"]["count"] == 4
    # a second run into the same directory must not overwrite the cache
    with pytest.raises(FileExistsError):
        main([*argv, "--limit", "4", "--num-workers", "0"])
