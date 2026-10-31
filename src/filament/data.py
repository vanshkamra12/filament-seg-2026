"""Reading the competition data and building leak-free folds.

The training JSON is COCO. The same physical observation (one JPEG) appears under
several image ids, one per annotator ("annotation set"). Everything here is keyed by
the observation stem (file name without extension), and folds are grouped by week,
because the same filament persists for days and same-day frames are near-duplicates.
"""
from __future__ import annotations

import datetime as dt
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

from .config import FULL_SIZE


@dataclass
class Observation:
    stem: str
    image_path: Path
    gt_rles: list  # one list of COCO RLE dicts per annotation set

    @property
    def n_sets(self) -> int:
        return len(self.gt_rles)

    @property
    def date(self) -> dt.date:
        return stem_date(self.stem)


def stem_of(file_name: str) -> str:
    return Path(file_name).stem


def stem_date(stem: str) -> dt.date:
    m = re.search(r"(19|20)\d{6}", stem)
    if not m:
        return dt.date(2000, 1, 1)
    s = m.group(0)
    return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def find_annotation_json(data_root: Path) -> Path:
    hits = sorted(Path(data_root).rglob("*Annotations*train*.json")) or \
        sorted((Path(data_root) / "train").glob("*.json"))
    if not hits:
        raise FileNotFoundError(f"no training annotation JSON under {data_root}")
    return hits[0]


def find_image_dir(data_root: Path, split: str) -> Path:
    for cand in [Path(data_root) / split / f"{split}_images", Path(data_root) / split]:
        if cand.exists() and any(cand.glob("*.jp*g")):
            return cand
    hits = [p.parent for p in Path(data_root).rglob("*.jpg") if split in str(p.parent)]
    if hits:
        return hits[0]
    raise FileNotFoundError(f"no {split} images under {data_root}")


def load_train(data_root: Path) -> list[Observation]:
    """Observations with one list of ground-truth RLEs per annotation set.

    Only segmentation masks are read; bounding boxes, spines and chirality labels are
    deliberately ignored (the rules forbid training on other ground-truth metadata).
    """
    coco = COCO(str(find_annotation_json(data_root)))
    img_dir = find_image_dir(data_root, "train")
    by_stem: dict[str, list[int]] = {}
    for img_id, info in coco.imgs.items():
        by_stem.setdefault(stem_of(info["file_name"]), []).append(img_id)

    obs = []
    for stem, img_ids in sorted(by_stem.items()):
        sets = []
        for img_id in sorted(img_ids):
            anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id], iscrowd=None))
            rles = []
            for a in anns:
                rle = coco.annToRLE(a)
                if isinstance(rle["counts"], list):  # uncompressed RLE
                    h, w = rle["size"]
                    rle = mask_utils.frPyObjects(rle, h, w)
                rles.append(rle)
            sets.append(rles)
        path = img_dir / Path(coco.imgs[img_ids[0]]["file_name"]).name
        obs.append(Observation(stem, path, sets))
    return obs


def list_test(data_root: Path) -> list[tuple[str, Path]]:
    img_dir = find_image_dir(data_root, "test")
    return [(p.stem, p) for p in sorted(img_dir.glob("*.jp*g"))]


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"cannot read {path}")
    if img.shape != (FULL_SIZE, FULL_SIZE):
        img = cv2.resize(img, (FULL_SIZE, FULL_SIZE), interpolation=cv2.INTER_AREA)
    return img


def soft_target(obs: Observation, size: int) -> np.ndarray:
    """Fraction of annotation sets marking each pixel as filament, resized to ``size``."""
    acc = np.zeros((FULL_SIZE, FULL_SIZE), np.float32)
    for rles in obs.gt_rles:
        if rles:
            union = mask_utils.decode(mask_utils.merge(rles, intersect=False))
            acc += union.astype(np.float32)
    acc /= max(obs.n_sets, 1)
    if size != FULL_SIZE:
        acc = cv2.resize(acc, (size, size), interpolation=cv2.INTER_AREA)
    return acc


def make_folds(obs: list[Observation], n_folds: int = 5, seed: int = 42) -> dict[str, int]:
    """Week-grouped folds balanced by number of observations. -> {stem: fold}"""
    groups: dict[int, list[str]] = {}
    for o in obs:
        groups.setdefault(o.date.toordinal() // 7, []).append(o.stem)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))  # largest first, ties stay shuffled
    sizes = [0] * n_folds
    fold_of: dict[str, int] = {}
    for k in keys:
        f = int(np.argmin(sizes))
        for s in groups[k]:
            fold_of[s] = f
        sizes[f] += len(groups[k])
    return fold_of


def save_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)
