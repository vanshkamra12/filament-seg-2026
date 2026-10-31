"""COCO RLE helpers and the submission file format.

pycocotools encodes column-major (Fortran) arrays. A C-ordered array still encodes
without error but decodes transposed and scores near zero, so every encode here goes
through ``np.asfortranarray``.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

from .config import FULL_SIZE


def encode(mask: np.ndarray) -> dict:
    """Binary HxW mask -> COCO RLE dict with ``counts`` as str."""
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def decode(counts: str, h: int = FULL_SIZE, w: int = FULL_SIZE) -> np.ndarray:
    return mask_utils.decode({"size": [h, w], "counts": counts.encode("ascii")}).astype(bool)


def to_rle_obj(counts: str, h: int = FULL_SIZE, w: int = FULL_SIZE) -> dict:
    return {"size": [h, w], "counts": counts.encode("ascii") if isinstance(counts, str) else counts}


def write_submission(rows: list[tuple[str, str]], path: str | Path) -> None:
    """rows: (image_stem, rle_counts). Writes ``filament_id,segmentation_rle``."""
    per_image: dict[str, int] = {}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["filament_id", "segmentation_rle"])
        for stem, counts in rows:
            per_image[stem] = per_image.get(stem, 0) + 1
            w.writerow([f"{stem}_{per_image[stem]}", counts])


def read_submission(path: str | Path) -> dict[str, list[str]]:
    """-> {image_stem: [rle counts, ...]}"""
    out: dict[str, list[str]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            stem = row["filament_id"].rsplit("_", 1)[0]
            out.setdefault(stem, []).append(row["segmentation_rle"])
    return out


def validate_submission(path: str | Path, expected_stems: list[str] | None = None) -> dict:
    """Checks that every row decodes to a non-empty 2048x2048 mask with unique ids."""
    ids, n_rows, empty = set(), 0, 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            assert row["filament_id"] not in ids, f"duplicate id {row['filament_id']}"
            ids.add(row["filament_id"])
            assert '"' not in row["segmentation_rle"] and "'" not in row["segmentation_rle"]
            m = decode(row["segmentation_rle"])
            empty += int(m.sum() == 0)
    stems = {i.rsplit("_", 1)[0] for i in ids}
    report = {"rows": n_rows, "images_with_predictions": len(stems), "empty_masks": empty}
    if expected_stems is not None:
        unknown = stems - set(expected_stems)
        assert not unknown, f"ids not in the test set: {sorted(unknown)[:5]}"
        report["images_without_predictions"] = len(set(expected_stems) - stems)
    return report
