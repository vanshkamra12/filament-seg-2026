"""Second-stage ("stacking") U-Net: image planes + the first-stage families' probability maps
-> refined probability map.

Leak-free by construction: the model for fold k trains only on observations outside fold k,
whose input maps are their out-of-fold maps (made by first-stage models that never saw them),
and its fold-k output becomes the out-of-fold map of the "stack" family. At test time the
inputs are the first-stage test maps (5-fold averages, same resolution and TTA).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Paths, PostConfig, TrainConfig
from .dataset import CropDataset, cache_paths
from .model import BceDiceLoss, build_model, load_checkpoint, predict_prob, save_checkpoint


def stack_input(planes: np.ndarray, maps_dirs: list[Path], stem: str) -> np.ndarray:
    """HxWx3 planes + one HxW map per first-stage family -> HxWx(3 + n) float32."""
    maps = [np.load(d / f"{stem}.npy").astype(np.float32) for d in maps_dirs]
    return np.concatenate([np.asarray(planes, np.float32), np.stack(maps, axis=-1)], axis=-1)


class StackCropDataset(CropDataset):
    """CropDataset whose input also carries the first-stage maps (intensity jitter touches
    only the two image planes, so the maps stay probabilities)."""

    def __init__(self, *args, maps_dirs: list[Path], map_drop: float = 0.0, **kw):
        super().__init__(*args, **kw)
        self.maps_dirs, self.map_drop = maps_dirs, map_drop

    def _load(self, stem: str):
        p, t = cache_paths(self.cache, stem, self.size)
        return stack_input(np.load(p), self.maps_dirs, stem), np.load(t, mmap_mode="r")

    def __getitem__(self, idx: int):
        x, y = super().__getitem__(idx)
        if self.map_drop:
            # occasionally replace one family's map by the mean of the others (robustness to
            # the slightly different test maps, which are 5-fold averages)
            g = torch.Generator().manual_seed(hash((self.seed, self.epoch, idx)) & 0x7FFFFFFF)
            if torch.rand(1, generator=g).item() < self.map_drop:
                n = x.shape[0] - 3
                j = 3 + int(torch.randint(n, (1,), generator=g))
                others = [c for c in range(3, 3 + n) if c != j]
                x[j] = x[others].mean(0)
        return x, y


def _validate(model, va, paths: Paths, size: int, maps_dirs, dev: str) -> float:
    from .pipeline import _instances_simple
    from .metrics import pq_dataset
    model.eval()
    preds, gts = {}, {}
    for o in va:
        x = stack_input(np.load(cache_paths(paths.cache, o.stem, size)[0]), maps_dirs, o.stem)
        preds[o.stem] = _instances_simple(predict_prob([model], x, tta=1, device=dev), PostConfig())
        gts[o.stem] = o.gt_rles
    return pq_dataset(preds, gts).pq


def train_stack_fold(meta: dict, fold: int, cfg: TrainConfig, paths: Paths, families: list[str],
                     tag: str = "stack", map_drop: float = 0.15, log=print) -> dict:
    """Train the fold-k second stage and write its out-of-fold maps to work/oof/<tag>/."""
    from .pipeline import device, seed_everything
    dev = device()
    seed_everything(cfg.seed + fold)
    maps_dirs = [paths.oof / f for f in families]
    obs, folds = meta["obs"], meta["folds"]
    tr = [o.stem for o in obs if folds[o.stem] != fold]
    va = [o for o in obs if folds[o.stem] == fold]
    ds = StackCropDataset(tr, paths.cache, cfg.img_size, cfg.crop, cfg.steps_per_epoch * cfg.batch_size,
                          cfg.pos_crop_frac, seed=cfg.seed + 1000 * fold, maps_dirs=maps_dirs, map_drop=map_drop)
    n_in = 3 + len(families)
    model = build_model(cfg.encoder, cfg.encoder_weights, in_channels=n_in).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, pct_start=0.1,
                                                total_steps=cfg.epochs * cfg.steps_per_epoch)
    use_amp = cfg.amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = BceDiceLoss(cfg.dice_weight)
    ck_path = paths.weights / tag / f"fold{fold}.pt"
    ck_meta = {"encoder": cfg.encoder, "img_size": cfg.img_size, "fold": fold, "in_channels": n_in,
               "families": families, "config": cfg.to_dict()}
    best, history, t_start = -1.0, [], time.time()
    for ep in range(cfg.epochs):
        ds.epoch = ep
        dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                        pin_memory=dev == "cuda", drop_last=True)
        model.train()
        t0, run = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        msg = f"[{tag} f{fold}] epoch {ep + 1}/{cfg.epochs} loss {run / max(len(dl), 1):.4f} {time.time() - t0:.0f}s"
        out_of_time = cfg.max_hours is not None and \
            time.time() - t_start + 1.5 * (time.time() - t0) > cfg.max_hours * 3600
        if (ep + 1) % cfg.val_every == 0 or ep == cfg.epochs - 1 or out_of_time:
            pq = _validate(model, va, paths, cfg.img_size, maps_dirs, dev)
            history.append((ep + 1, pq))
            msg += f" val PQ {pq:.4f}"
            if pq > best:
                best = pq
                save_checkpoint(model, ck_path, {**ck_meta, "val_pq": pq, "epoch": ep + 1})
                msg += " *"
        log(msg)
        if out_of_time and ep < cfg.epochs - 1:
            log(f"[{tag} f{fold}] time budget reached, stopping after epoch {ep + 1}")
            break

    model, _ = load_checkpoint(ck_path, dev)
    out = paths.oof / tag
    out.mkdir(parents=True, exist_ok=True)
    for o in va:
        x = stack_input(np.load(cache_paths(paths.cache, o.stem, cfg.img_size)[0]), maps_dirs, o.stem)
        np.save(out / f"{o.stem}.npy", predict_prob([model], x, cfg.tta, dev).astype(np.float16))
    # the first-stage input alone on the same images, for the log
    return {"fold": fold, "best_val_pq": best, "history": history, "checkpoint": str(ck_path)}


def predict_stack_test(weights_dir: Path, test_maps: Path, tests: list[tuple[str, Path]],
                       tag: str = "stack", tta: int = 8, log=print) -> None:
    """Average of the fold models on the first-stage test maps -> test_maps/<tag>/<stem>.npy."""
    from .data import read_gray
    from .pipeline import device
    from .preprocess import make_planes
    dev = device()
    members = [load_checkpoint(c, dev) for c in sorted((weights_dir / tag).glob("fold*.pt"))]
    fams, size = members[0][1]["families"], members[0][1]["img_size"]
    out = test_maps / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, (stem, path) in enumerate(tests):
        planes, _ = make_planes(read_gray(path), size)
        x = stack_input(planes, [test_maps / f for f in fams], stem)
        np.save(out / f"{stem}.npy", predict_prob([m for m, _ in members], x, tta, dev).astype(np.float16))
        if (i + 1) % 30 == 0:
            log(f"  stack test {i + 1}/{len(tests)} {time.time() - t0:.0f}s")
