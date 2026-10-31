"""Preprocessed cache and the random-crop training dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import Observation, read_gray, soft_target
from .preprocess import make_planes


def cache_paths(cache: Path, stem: str, size: int) -> tuple[Path, Path]:
    d = cache / f"s{size}"
    return d / "planes" / f"{stem}.npy", d / "target" / f"{stem}.npy"


def build_cache(obs: list[Observation], cache: Path, size: int, verbose: bool = True) -> dict:
    """Preprocess every training observation once (float16 planes + soft target)."""
    disk_file = cache / f"s{size}" / "disks.npy"
    disks = np.load(disk_file, allow_pickle=True).item() if disk_file.exists() else {}
    changed = False
    for i, o in enumerate(obs):
        p_path, t_path = cache_paths(cache, o.stem, size)
        if p_path.exists() and t_path.exists() and o.stem in disks:
            continue
        p_path.parent.mkdir(parents=True, exist_ok=True)
        t_path.parent.mkdir(parents=True, exist_ok=True)
        planes, disk = make_planes(read_gray(o.image_path), size)
        np.save(p_path, planes.astype(np.float16))
        np.save(t_path, soft_target(o, size).astype(np.float16))
        disks[o.stem] = (disk.cx, disk.cy, disk.r)
        changed = True
        if verbose and (i + 1) % 100 == 0:
            print(f"  cached {i + 1}/{len(obs)}")
    if changed:
        disk_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(disk_file, disks, allow_pickle=True)
    return disks


class CropDataset(Dataset):
    """Random crops; most are centred on a filament pixel so the rare class is seen often."""

    def __init__(self, stems: list[str], cache: Path, size: int, crop: int, length: int,
                 pos_frac: float = 0.75, augment: bool = True, seed: int = 0,
                 extra: list[str] | None = None, extra_frac: float = 0.0):
        self.stems, self.cache, self.size, self.crop = stems, cache, size, min(crop, size)
        self.extra, self.extra_frac = extra or [], extra_frac  # label-transferred neighbour frames
        self.length, self.pos_frac, self.augment, self.seed = length, pos_frac, augment, seed
        self._pos: dict[str, np.ndarray] = {}
        self.epoch = 0  # set by the training loop so every epoch sees new crops

    def __len__(self) -> int:
        return self.length

    def _load(self, stem: str):
        p, t = cache_paths(self.cache, stem, self.size)
        return np.load(p, mmap_mode="r"), np.load(t, mmap_mode="r")

    def _positives(self, stem: str, target) -> np.ndarray:
        if stem not in self._pos:
            self._pos[stem] = np.argwhere(np.asarray(target) > 0.25)[::7]
        return self._pos[stem]

    def __getitem__(self, idx: int):
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        pool = self.extra if self.extra and rng.random() < self.extra_frac else self.stems
        stem = pool[rng.integers(len(pool))]
        planes, target = self._load(stem)
        c, s = self.crop, self.size
        pos = self._positives(stem, target)
        if len(pos) and rng.random() < self.pos_frac:
            cy, cx = pos[rng.integers(len(pos))]
            y0 = int(np.clip(cy - c // 2 + rng.integers(-c // 4, c // 4 + 1), 0, s - c))
            x0 = int(np.clip(cx - c // 2 + rng.integers(-c // 4, c // 4 + 1), 0, s - c))
        else:
            y0, x0 = int(rng.integers(0, s - c + 1)), int(rng.integers(0, s - c + 1))
        x = np.array(planes[y0:y0 + c, x0:x0 + c], dtype=np.float32)
        y = np.array(target[y0:y0 + c, x0:x0 + c], dtype=np.float32)
        if self.augment:
            k = int(rng.integers(4))
            x, y = np.rot90(x, k), np.rot90(y, k)
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            a, b = rng.uniform(0.8, 1.25), rng.uniform(-0.2, 0.2)
            x[..., :2] = x[..., :2] * a + b
            if rng.random() < 0.3:
                x[..., :2] += rng.normal(0, 0.05, x[..., :2].shape).astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        y = torch.from_numpy(np.ascontiguousarray(y))[None]
        return x, y
