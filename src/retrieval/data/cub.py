from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class CubMeta:
    """Per-image CUB-200-2011 metadata, one entry per image, in file order

    Attributes:
        image_ids: (N,) int64, CUB image id (1...N), as in images.txt.
        paths: N absolute paths, ``root / "images" / <relative path>``.
        labels: (N,) int64, class id 1..200.
    """

    image_ids: NDArray[np.int64]
    paths: list[Path]
    labels: NDArray[np.int64]


def read_cub_meta(root: Path) -> CubMeta:
    """Parse images.txt and image_class_labels.txt under ``root``.

    Args:
        root: the CUB_200_2011 directory (contains images.txt, images/ ...).

    Returns:
        CubMeta with N entries; labels[i] belongs to image_ids[i] and paths[i].

    Raises:
        ValueError: if image_class_labels.txt has a different number of lines
            than images.txt, or its ids differ from images.txt's in value or order.
    """

    images_ids_path = root / "images.txt"
    labels_path = root / "image_class_labels.txt"

    paths = []
    image_ids = []
    labels = []

    with (
        open(images_ids_path, "r", encoding="utf-8") as imgs_f,
        open(labels_path, "r", encoding="utf-8") as lbls_f,
    ):
        for line_num, (img_line, lbl_line) in enumerate(
            zip_longest(imgs_f, lbls_f), start=1
        ):
            if img_line is None or lbl_line is None:
                raise ValueError(
                    "image_class_labels.txt has a different number of lines than images.txt"
                )

            if img_line.strip():
                img_id, img_path = img_line.strip().split(maxsplit=1)
            else:
                raise ValueError(f"line number {line_num} in images.txt is blank")

            if lbl_line.strip():
                lbl_id, lbl = lbl_line.strip().split(maxsplit=1)
            else:
                raise ValueError(
                    f"line number {line_num} in image_class_labels.txt is blank"
                )

            if img_id != lbl_id:
                raise ValueError(
                    f"image_class_labels.txt id {lbl_id} at line {line_num} does not match images.txt id {img_id}"
                )

            paths.append(root / "images" / img_path)
            image_ids.append(img_id)
            labels.append(lbl)

    cub_data = CubMeta(
        np.array(image_ids, dtype=np.int64),
        paths,
        np.array(labels, dtype=np.int64),
    )

    return cub_data
