"""Paths and default settings. Everything can be overridden from the notebook or CLI."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

FULL_SIZE = 2048  # competition masks are always 2048 x 2048


def find_data_root(start: str | os.PathLike | None = None) -> Path:
    """Locate the folder that holds ``train/`` and ``test/`` of the competition data.

    Looks at $MAGFILO_ROOT first, then searches below ``start`` (default: common
    Kaggle and local locations) for the training annotation JSON.
    """
    if os.environ.get("MAGFILO_ROOT"):
        return Path(os.environ["MAGFILO_ROOT"])
    candidates = [start] if start else ["/kaggle/input", "data", "."]
    for c in candidates:
        if c is None or not Path(c).exists():
            continue
        for p in Path(c).rglob("*Annotations*train*.json"):
            return p.parent.parent  # .../train/<json> -> data root
    raise FileNotFoundError(
        "Competition data not found. Set MAGFILO_ROOT to the folder containing train/ and test/."
    )


@dataclass
class TrainConfig:
    encoder: str = "efficientnet-b3"      # any segmentation_models_pytorch encoder
    encoder_weights: str | None = "imagenet"
    img_size: int = 1024                  # full disk is resized to this before training
    crop: int = 768                       # random training crop (context matters more than resolution)
    batch_size: int = 8
    epochs: int = 30
    steps_per_epoch: int = 300
    lr: float = 4e-4
    weight_decay: float = 1e-4
    dice_weight: float = 0.5
    pos_crop_frac: float = 0.75           # share of crops centred on a filament pixel
    num_workers: int = 4
    amp: bool = True
    seed: int = 42
    val_every: int = 2                    # epochs between validation PQ checks
    tta: int = 8                          # views for out-of-fold predictions (1, 4 or 8)
    max_hours: float | None = None        # stop a fold early (best checkpoint kept) to fit a session
    neighbor_frac: float = 0.0            # share of crops drawn from label-transferred neighbour frames
    lovasz_weight: float = 0.0            # + Lovasz hinge (per image, target > 0.5): IoU surrogate
    init_dir: str | None = None           # fine-tune: start from <init_dir>/fold<k>.pt

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PostConfig:
    """Turns a probability map into candidate filaments (tuned on out-of-fold PQ)."""
    t_high: float = 0.5     # a candidate needs at least one pixel above this
    t_low: float = 0.3      # candidate support (hysteresis)
    join_px: int = 8        # fragments closer than this are joined into one filament
    min_area: int = 30      # px at 2048 resolution
    t_core: float = 0.4     # final mask = candidate pixels with prob above this
    tau: float = 0.22       # rescorer keep threshold (expected PQ gain), ~PQ/2
    family_weights: dict | None = None  # {encoder: weight} for the probability blend; None = equal
    rel_core: float = 0.0   # core also needs prob > rel_core * (candidate max prob); 0 = off
    fill_holes: bool = False  # fill holes of the core (not over other candidates)
    close_px: int = 0       # morphological closing radius of the core (px at 2048); 0 = off

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Paths:
    data_root: Path = field(default_factory=lambda: Path("data"))
    work: Path = Path("work")            # caches, OOF maps
    weights: Path = Path("weights")      # trained models (committed with Git LFS)

    @property
    def cache(self) -> Path:
        return self.work / "cache"

    @property
    def oof(self) -> Path:
        return self.work / "oof"
