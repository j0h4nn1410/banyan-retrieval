from pathlib import Path

import numpy as np
import pytest

from retrieval.data.cub import read_cub_meta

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
