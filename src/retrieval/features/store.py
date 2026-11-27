"""On-disk cache of backbone features: fp16 .npy memmaps plus a JSON manifest.

One cache is one directory:

    cls.npy        (N, U)        float16
    patches.npy    (N, G, G, U)  float16
    image_ids.npy  (N,)          int64, row i of the features belongs to image_ids[i]
    manifest.json  what produced the features, and their shapes

The manifest is written last, so a directory without one is an unfinished cache.
"""

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from retrieval.encoders.base import EncoderOutput

FORMAT_VERSION = 1
_DTYPE = "float16"
_MANIFEST = "manifest.json"
_CLS = "cls.npy"
_PATCHES = "patches.npy"
_IMAGE_IDS = "image_ids.npy"


@dataclass(frozen=True)
class CacheKey:
    """What produced the features. A cache loads only if every field matches."""

    model_id: str
    source: str  # "final_norm" or "hidden_state" (EncoderConfig.source)
    layer: int | None  # None for "final_norm"
    input_size: int  # pixels per side
    transform_hash: str


@dataclass(frozen=True)
class Manifest:
    """The key plus what is only known once features exist: N, G, U."""

    key: CacheKey
    count: int  # N
    grid: int  # G
    dim: int  # U
    dtype: str = _DTYPE
    format_version: int = FORMAT_VERSION


def _to_fp16(tensor: torch.Tensor, name: str) -> NDArray[np.float16]:
    half = tensor.detach().to(device="cpu", dtype=torch.float16)
    # float16 tops out at 65504: larger values silently become inf.
    if not torch.isfinite(half).all():
        raise ValueError(f"{name} has values that are not finite in float16")
    return half.numpy()


class FeatureWriter:
    """Write one cache batch by batch: create, `append` until full, then `close`.

    Rows are stored in append order, so batches must follow the order of `image_ids`.
    U and G are taken from the first batch.
    """

    def __init__(
        self, directory: Path, key: CacheKey, image_ids: NDArray[np.int64]
    ) -> None:
        """image_ids (N,) integers, unique, N >= 1."""
        if image_ids.ndim != 1 or image_ids.size == 0:
            raise ValueError(
                f"image_ids must be 1-D and not empty, got shape {image_ids.shape}"
            )
        if not np.issubdtype(image_ids.dtype, np.integer):
            raise ValueError(f"image_ids must be integers, got {image_ids.dtype}")
        if np.unique(image_ids).size != image_ids.size:
            raise ValueError("image_ids has duplicates")
        if (directory / _MANIFEST).exists():
            raise FileExistsError(f"a complete cache already exists in {directory}")

        directory.mkdir(parents=True, exist_ok=True)
        self._directory = directory
        self._key = key
        self._image_ids = image_ids.astype(np.int64)
        self._written = 0
        self._closed = False
        # Created on the first append, when G and U are known.
        self._cls: np.memmap[Any, np.dtype[np.float16]] | None = None
        self._patches: np.memmap[Any, np.dtype[np.float16]] | None = None

    def append(self, output: EncoderOutput) -> None:
        """Add one batch: cls (B, U), patches (B, G, G, U), any float dtype or device.

        A rejected batch writes nothing.
        """
        if self._closed:
            raise RuntimeError("cannot append: the writer is closed")

        cls, patches = output
        if (
            cls.ndim != 2
            or patches.ndim != 4
            or patches.shape[0] != cls.shape[0]
            or patches.shape[1] != patches.shape[2]
            or patches.shape[3] != cls.shape[1]
        ):
            raise ValueError(
                f"expected cls (B, U) and patches (B, G, G, U), "
                f"got {tuple(cls.shape)} and {tuple(patches.shape)}"
            )

        batch, grid, dim = cls.shape[0], patches.shape[1], cls.shape[1]
        if self._patches is not None and self._patches.shape[1:] != (grid, grid, dim):
            raise ValueError(
                f"batch has G={grid}, U={dim}; earlier batches had "
                f"G={self._patches.shape[1]}, U={self._patches.shape[3]}"
            )

        total = self._image_ids.size
        end = self._written + batch
        if end > total:
            raise ValueError(f"too many rows: {end} for a cache of {total}")

        cls_half = _to_fp16(cls, "cls")
        patches_half = _to_fp16(patches, "patches")

        if self._cls is None or self._patches is None:
            self._cls = np.lib.format.open_memmap(
                self._directory / _CLS, mode="w+", dtype=np.float16, shape=(total, dim)
            )
            self._patches = np.lib.format.open_memmap(
                self._directory / _PATCHES,
                mode="w+",
                dtype=np.float16,
                shape=(total, grid, grid, dim),
            )

        self._cls[self._written : end] = cls_half
        self._patches[self._written : end] = patches_half
        self._written = end

    def close(self) -> Manifest:
        """Flush the arrays and write the manifest. Raises if rows are missing."""
        if self._closed:
            raise RuntimeError("the writer is already closed")
        total = self._image_ids.size
        if self._cls is None or self._patches is None or self._written != total:
            raise ValueError(f"cache is incomplete: {self._written} of {total} rows")

        self._cls.flush()
        self._patches.flush()
        np.save(self._directory / _IMAGE_IDS, self._image_ids)
        manifest = Manifest(
            key=self._key,
            count=total,
            grid=self._patches.shape[1],
            dim=self._patches.shape[3],
        )
        # Write then rename: a crash cannot leave half a manifest behind.
        temporary = self._directory / f"{_MANIFEST}.tmp"
        temporary.write_text(json.dumps(dataclasses.asdict(manifest), indent=2))
        os.replace(temporary, self._directory / _MANIFEST)
        self._closed = True
        return manifest


class FeatureStore:
    """Read-only view of a complete cache. Features come back as float32."""

    def __init__(
        self, directory: Path, key: CacheKey, expected_ids: NDArray[np.int64]
    ) -> None:
        """Open `directory`, requiring its settings and its images to match.

        The manifest must equal `key`, and the cached image ids must equal
        `expected_ids` (N,): same ids, same order.

        Raises:
            FileNotFoundError: no manifest (missing or unfinished cache).
            ValueError: the manifest does not match `key`, the files do not
                match the manifest, or the images are not `expected_ids`.
        """
        path = directory / _MANIFEST
        if not path.exists():
            raise FileNotFoundError(f"no complete feature cache in {directory}")
        raw = json.loads(path.read_text())

        if raw.get("format_version") != FORMAT_VERSION or raw.get("dtype") != _DTYPE:
            raise ValueError(
                f"unsupported cache: format_version={raw.get('format_version')}, "
                f"dtype={raw.get('dtype')}"
            )
        cached = CacheKey(**raw["key"])
        mismatches = [
            f"{field.name}: cache has {getattr(cached, field.name)!r}, "
            f"requested {getattr(key, field.name)!r}"
            for field in dataclasses.fields(CacheKey)
            if getattr(cached, field.name) != getattr(key, field.name)
        ]
        if mismatches:
            raise ValueError("cache mismatch: " + "; ".join(mismatches))

        self.manifest = Manifest(**{**raw, "key": cached})
        n, g, u = self.manifest.count, self.manifest.grid, self.manifest.dim
        self._cls = np.load(directory / _CLS, mmap_mode="r")
        self._patches = np.load(directory / _PATCHES, mmap_mode="r")
        self.image_ids: NDArray[np.int64] = np.load(directory / _IMAGE_IDS)

        for name, array, shape, dtype in (
            (_CLS, self._cls, (n, u), np.float16),
            (_PATCHES, self._patches, (n, g, g, u), np.float16),
            (_IMAGE_IDS, self.image_ids, (n,), np.int64),
        ):
            if array.shape != shape or array.dtype != dtype:
                raise ValueError(
                    f"{name} is {array.dtype} {array.shape}, "
                    f"manifest says {np.dtype(dtype)} {shape}"
                )

        # The key says how features were made, not which images they came from.
        if not np.array_equal(self.image_ids, expected_ids):
            raise ValueError(
                f"cache holds different images than requested: cache has {n} ids, "
                f"requested {expected_ids.size} (ids and order must both match)"
            )

    def __len__(self) -> int:
        return self.manifest.count

    def read(self, rows: NDArray[np.int64]) -> EncoderOutput:
        """rows (B,) positions in 0..N-1 -> cls (B, U), patches (B, G, G, U), float32.

        `rows` are positions in the cache, not image ids. The result is a copy in RAM.
        """
        if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
            raise ValueError(
                f"rows must be a 1-D integer array, got {rows.dtype} {rows.shape}"
            )
        # numpy would wrap negative positions around to the end without an error.
        if rows.size and (rows.min() < 0 or rows.max() >= len(self)):
            raise IndexError(
                f"rows must be in [0, {len(self) - 1}], "
                f"got min {rows.min()} and max {rows.max()}"
            )
        cls = np.asarray(self._cls[rows], dtype=np.float32)
        patches = np.asarray(self._patches[rows], dtype=np.float32)
        return EncoderOutput(torch.from_numpy(cls), torch.from_numpy(patches))
