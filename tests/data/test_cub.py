import os
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from retrieval.data.cub import CubMeta, DmlSplit, dml_split, read_cub_meta

TOY_IMAGES = "1 001.A/a_1.jpg\n2 001.A/a_2.jpg\n3 002.B/b_1.jpg\n"


def _write(root: Path, images: str, labels: str) -> None:
    (root / "images.txt").write_text(images)
    (root / "image_class_labels.txt").write_text(labels)


def test_read_cub_meta_parses_toy_files(tmp_path: Path) -> None:
    _write(tmp_path, TOY_IMAGES, "1 1\n2 1\n3 2\n")

    meta = read_cub_meta(tmp_path)

    assert meta.image_ids.dtype == np.int64
    assert meta.labels.dtype == np.int64
    np.testing.assert_array_equal(meta.image_ids, [1, 2, 3])
    np.testing.assert_array_equal(meta.labels, [1, 1, 2])
    assert meta.paths == [
        tmp_path / "images" / "001.A" / "a_1.jpg",
        tmp_path / "images" / "001.A" / "a_2.jpg",
        tmp_path / "images" / "002.B" / "b_1.jpg",
    ]


@pytest.mark.parametrize(
    "labels",
    [
        pytest.param("1 1\n3 1\n2 2\n", id="reordered_ids"),  # ids 1,3,2 vs 1,2,3
        pytest.param("1 1\n2 1\n", id="one_label_missing"),  # 2 lines vs 3
        pytest.param("1 1\n2 1\n\n", id="blank_label_line"),  # 3 lines, last is blank
    ],
)
def test_read_cub_meta_rejects(tmp_path: Path, labels: str) -> None:
    _write(tmp_path, TOY_IMAGES, labels)

    with pytest.raises(ValueError, match=r"image_class_labels\.txt"):
        read_cub_meta(tmp_path)


def test_dml_split_toy() -> None:
    # positions:  0   1   2    3  4    5
    labels = np.array([1, 1, 101, 2, 200, 100], dtype=np.int64)

    split = dml_split(labels)

    assert split.train_idx.dtype == np.int64
    assert split.eval_idx.dtype == np.int64
    np.testing.assert_array_equal(split.train_idx, [0, 1, 3, 5])
    np.testing.assert_array_equal(split.eval_idx, [2, 4])


@pytest.mark.parametrize(
    ("label", "in_train"),
    [
        pytest.param(1, True, id="first_train_class"),
        pytest.param(100, True, id="last_train_class"),
        pytest.param(101, False, id="first_eval_class"),
        pytest.param(200, False, id="last_eval_class"),
    ],
)
def test_dml_split_boundary_labels(label: int, in_train: bool) -> None:
    split = dml_split(np.array([label], dtype=np.int64))

    assert split.train_idx.tolist() == ([0] if in_train else [])
    assert split.eval_idx.tolist() == ([] if in_train else [0])


def test_dml_split_partitions_unsorted_labels() -> None:
    # positions:  0    1  2    3   4    5    6
    labels = np.array([200, 1, 150, 50, 101, 100, 2], dtype=np.int64)

    split = dml_split(labels)

    # train: positions 1, 3, 5, 6; eval: positions 0, 2, 4 (both ascending)
    np.testing.assert_array_equal(split.train_idx, [1, 3, 5, 6])
    np.testing.assert_array_equal(split.eval_idx, [0, 2, 4])
    # together they cover every position exactly once
    both = np.sort(np.concatenate([split.train_idx, split.eval_idx]))
    np.testing.assert_array_equal(both, np.arange(len(labels)))


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        pytest.param(
            np.array([[1, 2], [3, 4]], dtype=np.int64),
            r"labels has 2 dimensions, expected 1",
            id="two_dimensional",
        ),
        pytest.param(
            np.array([], dtype=np.int64),
            r"labels is empty",
            id="empty",
        ),
        pytest.param(
            np.array([1, 0, 5], dtype=np.int64),
            r"labels must be in \[1, 200\], got min 0 and max 5",
            id="label_zero",
        ),
        pytest.param(
            np.array([1, 201], dtype=np.int64),
            r"labels must be in \[1, 200\], got min 1 and max 201",
            id="label_201",
        ),
    ],
)
def test_dml_split_rejects(labels: NDArray[np.int64], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        dml_split(labels)


@pytest.fixture(scope="module")
def cub_root() -> Path:
    data_root = os.environ.get("RETRIEVAL_DATA_ROOT")
    if data_root is None:
        pytest.skip("RETRIEVAL_DATA_ROOT is not set")
    return Path(data_root) / "cub" / "CUB_200_2011"


@pytest.fixture(scope="module")
def cub_meta(cub_root: Path) -> CubMeta:
    return read_cub_meta(cub_root)


@pytest.fixture(scope="module")
def cub_split(cub_meta: CubMeta) -> DmlSplit:
    return dml_split(cub_meta.labels)


@pytest.mark.slow
def test_real_cub_meta_counts(cub_meta: CubMeta) -> None:
    n = 11_788
    assert len(cub_meta.image_ids) == n, (
        f"image_ids: expected {n}, got {len(cub_meta.image_ids)}"
    )
    assert len(cub_meta.paths) == n, f"paths: expected {n}, got {len(cub_meta.paths)}"
    assert len(cub_meta.labels) == n, (
        f"labels: expected {n}, got {len(cub_meta.labels)}"
    )
    # CUB ids run 1..11788 with no gaps, so arange(1, n + 1)
    np.testing.assert_array_equal(cub_meta.image_ids, np.arange(1, n + 1))
    n_classes = np.unique(cub_meta.labels).size
    assert n_classes == 200, f"classes: expected 200, got {n_classes}"


@pytest.mark.slow
def test_real_cub_paths(cub_root: Path, cub_meta: CubMeta) -> None:
    first = (
        cub_root
        / "images"
        / "001.Black_footed_Albatross"
        / "Black_Footed_Albatross_0046_18.jpg"
    )
    assert cub_meta.paths[0] == first, (
        f"first path: expected {first}, got {cub_meta.paths[0]}"
    )
    missing = [p for p in cub_meta.paths if not p.exists()]
    assert not missing, f"{len(missing)} paths do not exist, first 3: {missing[:3]}"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("which", "size", "first", "last"),
    [
        pytest.param("train", 5_864, 1, 100, id="train"),
        pytest.param("eval", 5_924, 101, 200, id="eval"),
    ],
)
def test_real_dml_split_classes(
    cub_meta: CubMeta, cub_split: DmlSplit, which: str, size: int, first: int, last: int
) -> None:
    idx = getattr(cub_split, f"{which}_idx")
    assert idx.size == size, f"{which}: expected {size} images, got {idx.size}"
    classes = np.unique(cub_meta.labels[idx])
    # classes first..last inclusive, e.g. train 1..100 -> 100 classes
    np.testing.assert_array_equal(classes, np.arange(first, last + 1))


@pytest.mark.slow
def test_real_dml_split_partitions(cub_meta: CubMeta, cub_split: DmlSplit) -> None:
    # 5_864 + 5_924 == 11_788
    both = np.sort(np.concatenate([cub_split.train_idx, cub_split.eval_idx]))
    np.testing.assert_array_equal(both, np.arange(len(cub_meta.labels)))
