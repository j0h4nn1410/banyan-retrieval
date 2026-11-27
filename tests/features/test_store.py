import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from retrieval.encoders.base import EncoderOutput
from retrieval.features.store import CacheKey, FeatureStore, FeatureWriter

KEY = CacheKey(
    model_id="some/model",
    source="final_norm",
    layer=None,
    input_size=64,
    transform_hash="0123456789abcdef",
)
IDS = np.array([11, 12, 13, 14, 15], dtype=np.int64)  # N = 5


def _features(n: int = 5, grid: int = 4, dim: int = 8) -> EncoderOutput:
    generator = torch.Generator().manual_seed(0)
    return EncoderOutput(
        torch.randn(n, dim, generator=generator),
        torch.randn(n, grid, grid, dim, generator=generator),
    )


def _slice(features: EncoderOutput, start: int, stop: int) -> EncoderOutput:
    return EncoderOutput(features.cls[start:stop], features.patches[start:stop])


def _write(directory: Path, features: EncoderOutput) -> None:
    """Two batches (3 rows, then 2), so appending in pieces is always exercised."""
    writer = FeatureWriter(directory, KEY, IDS)
    writer.append(_slice(features, 0, 3))
    writer.append(_slice(features, 3, 5))
    writer.close()


def _stored(tensor: torch.Tensor) -> torch.Tensor:
    """What a float32 tensor looks like after a float16 round trip."""
    return tensor.half().float()


def test_round_trip(tmp_path: Path) -> None:
    features = _features()
    _write(tmp_path, features)
    store = FeatureStore(tmp_path, KEY, IDS)

    output = store.read(np.arange(5))

    assert len(store) == 5
    assert (store.manifest.grid, store.manifest.dim) == (4, 8)
    assert output.cls.dtype == output.patches.dtype == torch.float32
    assert torch.equal(output.cls, _stored(features.cls))
    assert torch.equal(output.patches, _stored(features.patches))
    np.testing.assert_array_equal(store.image_ids, IDS)


def test_read_follows_row_order(tmp_path: Path) -> None:
    features = _features()
    _write(tmp_path, features)

    output = FeatureStore(tmp_path, KEY, IDS).read(np.array([4, 0, 4]))

    assert torch.equal(output.cls, _stored(features.cls[[4, 0, 4]]))
    assert torch.equal(output.patches, _stored(features.patches[[4, 0, 4]]))


def test_files_are_float16(tmp_path: Path) -> None:
    _write(tmp_path, _features())
    assert np.load(tmp_path / "cls.npy").dtype == np.float16
    assert np.load(tmp_path / "patches.npy").dtype == np.float16
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest == {
        "key": dataclasses.asdict(KEY),
        "count": 5,
        "grid": 4,
        "dim": 8,
        "dtype": "float16",
        "format_version": 1,
    }


def test_cached_mean_pool_matches_on_the_fly(tmp_path: Path) -> None:
    features = _features()
    _write(tmp_path, features)

    cached = (
        FeatureStore(tmp_path, KEY, IDS).read(np.arange(5)).patches.mean(dim=(1, 2))
    )

    # float16 keeps about 3 decimal digits, so this is close but not exact
    torch.testing.assert_close(
        cached, features.patches.mean(dim=(1, 2)), rtol=1e-3, atol=1e-3
    )


def test_accepts_inference_mode_tensors(tmp_path: Path) -> None:
    with torch.inference_mode():
        features = _features()
    _write(tmp_path, features)
    assert len(FeatureStore(tmp_path, KEY, IDS)) == 5


@pytest.mark.parametrize(
    "field, value",
    [
        pytest.param("model_id", "other/model", id="model_id"),
        pytest.param("source", "hidden_state", id="source"),
        pytest.param("layer", 12, id="layer"),
        pytest.param("input_size", 224, id="input_size"),
        pytest.param("transform_hash", "ffffffffffffffff", id="transform_hash"),
    ],
)
def test_mismatched_key_raises(tmp_path: Path, field: str, value: object) -> None:
    _write(tmp_path, _features())
    requested = dataclasses.replace(KEY, **{field: value})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=rf"cache mismatch: {field}: cache has"):
        FeatureStore(tmp_path, requested, IDS)


@pytest.mark.parametrize(
    "expected_ids",
    [
        pytest.param(np.arange(11, 21), id="cache_is_a_subset"),
        pytest.param(IDS[:3], id="cache_has_extra"),
        pytest.param(IDS + 100, id="other_images"),
        pytest.param(IDS[::-1], id="other_order"),
    ],
)
def test_mismatched_images_raise(tmp_path: Path, expected_ids: np.ndarray) -> None:
    _write(tmp_path, _features())
    with pytest.raises(ValueError, match=r"different images than requested"):
        FeatureStore(tmp_path, KEY, expected_ids)


def test_unfinished_cache_does_not_load(tmp_path: Path) -> None:
    writer = FeatureWriter(tmp_path, KEY, IDS)
    writer.append(_slice(_features(), 0, 3))

    with pytest.raises(ValueError, match=r"incomplete: 3 of 5 rows"):
        writer.close()
    with pytest.raises(FileNotFoundError, match=r"no complete feature cache"):
        FeatureStore(tmp_path, KEY, IDS)


def test_unfinished_cache_can_be_rewritten(tmp_path: Path) -> None:
    FeatureWriter(tmp_path, KEY, IDS).append(_slice(_features(), 0, 3))
    features = _features()

    _write(tmp_path, features)

    output = FeatureStore(tmp_path, KEY, IDS).read(np.arange(5))
    assert torch.equal(output.cls, _stored(features.cls))


def test_complete_cache_is_not_overwritten(tmp_path: Path) -> None:
    _write(tmp_path, _features())
    with pytest.raises(FileExistsError, match=r"already exists"):
        FeatureWriter(tmp_path, KEY, IDS)


def test_closed_writer_rejects_more_work(tmp_path: Path) -> None:
    writer = FeatureWriter(tmp_path, KEY, IDS)
    writer.append(_features())
    writer.close()
    with pytest.raises(RuntimeError, match=r"writer is closed"):
        writer.append(_features(n=1))
    with pytest.raises(RuntimeError, match=r"already closed"):
        writer.close()


@pytest.mark.parametrize(
    "batch, match",
    [
        pytest.param(_features(n=3), r"too many rows: 6", id="too_many_rows"),
        pytest.param(_features(n=1, grid=2), r"earlier batches had G=4", id="grid"),
        pytest.param(_features(n=1, dim=6), r"earlier batches had .*U=8", id="dim"),
        pytest.param(
            EncoderOutput(torch.zeros(1, 8), torch.zeros(2, 4, 4, 8)),
            r"expected cls \(B, U\)",
            id="batch_sizes_differ",
        ),
        pytest.param(
            EncoderOutput(torch.zeros(1, 8), torch.zeros(1, 4, 2, 8)),
            r"expected cls \(B, U\)",
            id="not_square",
        ),
        pytest.param(
            EncoderOutput(torch.zeros(1, 8), torch.full((1, 4, 4, 8), 1e6)),
            r"patches has values that are not finite",
            id="fp16_overflow",
        ),
        pytest.param(
            EncoderOutput(torch.full((1, 8), torch.nan), torch.zeros(1, 4, 4, 8)),
            r"cls has values that are not finite",
            id="nan",
        ),
    ],
)
def test_append_rejects(tmp_path: Path, batch: EncoderOutput, match: str) -> None:
    features = _features()
    writer = FeatureWriter(tmp_path, KEY, IDS)
    writer.append(_slice(features, 0, 3))

    with pytest.raises(ValueError, match=match):
        writer.append(batch)

    # the rejected batch wrote nothing: the cache can still be completed
    writer.append(_slice(features, 3, 5))
    writer.close()
    output = FeatureStore(tmp_path, KEY, IDS).read(np.arange(5))
    assert torch.equal(output.patches, _stored(features.patches))


@pytest.mark.parametrize(
    "image_ids, match",
    [
        pytest.param(np.array([1, 1]), r"duplicates", id="duplicate"),
        pytest.param(np.array([], dtype=np.int64), r"not empty", id="empty"),
        pytest.param(np.array([[1, 2]]), r"must be 1-D", id="two_dims"),
        pytest.param(np.array([1.0, 2.0]), r"must be integers", id="float"),
    ],
)
def test_writer_rejects_bad_ids(
    tmp_path: Path, image_ids: np.ndarray, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        FeatureWriter(tmp_path, KEY, image_ids)


@pytest.mark.parametrize(
    "rows, error, match",
    [
        pytest.param(np.array([-1]), IndexError, r"got min -1", id="negative"),
        pytest.param(np.array([5]), IndexError, r"max 5", id="past_end"),
        pytest.param(np.array([[0]]), ValueError, r"1-D integer", id="two_dims"),
        pytest.param(np.array([True]), ValueError, r"1-D integer", id="mask"),
    ],
)
def test_read_rejects(
    tmp_path: Path, rows: np.ndarray, error: type[Exception], match: str
) -> None:
    _write(tmp_path, _features())
    with pytest.raises(error, match=match):
        FeatureStore(tmp_path, KEY, IDS).read(rows)


def test_file_that_disagrees_with_manifest_raises(tmp_path: Path) -> None:
    _write(tmp_path, _features())
    np.save(tmp_path / "patches.npy", np.zeros((5, 2, 2, 8), dtype=np.float16))
    with pytest.raises(ValueError, match=r"patches.npy is float16 \(5, 2, 2, 8\)"):
        FeatureStore(tmp_path, KEY, IDS)


@pytest.mark.parametrize(
    "field, value",
    [
        pytest.param("format_version", 2, id="format_version"),
        pytest.param("dtype", "float32", id="dtype"),
    ],
)
def test_unsupported_manifest_raises(tmp_path: Path, field: str, value: object) -> None:
    _write(tmp_path, _features())
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), field: value}))
    with pytest.raises(ValueError, match=r"unsupported cache"):
        FeatureStore(tmp_path, KEY, IDS)
