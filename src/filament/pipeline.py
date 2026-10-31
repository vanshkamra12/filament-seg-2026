"""The steps the notebook calls: prepare, train, out-of-fold candidates, tuning,
rescorer, cross-validation and test prediction."""
from __future__ import annotations

import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import FULL_SIZE, Paths, PostConfig, TrainConfig
from .data import Observation, list_test, load_pickle, load_train, make_folds, read_gray, save_pickle
from .dataset import CropDataset, build_cache, cache_paths
from .metrics import pq_dataset
from .model import BceDiceLoss, build_model, load_checkpoint, predict_prob, save_checkpoint
from .postprocess import candidate_rles, candidates, features, upsample
from .preprocess import make_planes
from .rescorer import CandidateTable, Rescorer, candidate_targets, pq_of
from .rle import write_submission


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- 1. preparation

def prepare(paths: Paths, img_size: int = 1024, n_folds: int = 5, seed: int = 42) -> dict:
    """Read annotations, build week-grouped folds and the preprocessed cache."""
    meta_file = paths.work / "train_meta.pkl"
    if meta_file.exists():
        meta = load_pickle(meta_file)
    else:
        obs = load_train(paths.data_root)
        meta = {"obs": obs, "folds": make_folds(obs, n_folds, seed)}
        save_pickle(meta, meta_file)
    meta["disks"] = build_cache(meta["obs"], paths.cache, img_size)
    obs = meta["obs"]
    print(f"{len(obs)} observations, {sum(o.n_sets for o in obs)} annotation sets, "
          f"{sum(len(s) for o in obs for s in o.gt_rles)} filaments")
    return meta


# ---------------------------------------------------------------- 2. training

def _instances_simple(prob: np.ndarray, pc: PostConfig) -> list:
    return candidate_rles(candidates(upsample(prob), pc))


def validate(model, obs: list[Observation], paths: Paths, size: int, pc: PostConfig, dev: str) -> float:
    model.eval()
    preds, gts = {}, {}
    for o in obs:
        planes = np.load(cache_paths(paths.cache, o.stem, size)[0]).astype(np.float32)
        preds[o.stem] = _instances_simple(predict_prob([model], planes, tta=1, device=dev), pc)
        gts[o.stem] = o.gt_rles
    return pq_dataset(preds, gts).pq


def train_fold(meta: dict, fold: int, cfg: TrainConfig, paths: Paths, tag: str | None = None,
               log=print) -> dict:
    """Train one fold, keep the checkpoint with the best validation PQ, write OOF maps."""
    tag = tag or cfg.encoder
    dev = device()
    seed_everything(cfg.seed + fold)
    obs, folds = meta["obs"], meta["folds"]
    tr = [o.stem for o in obs if folds[o.stem] != fold]
    va = [o for o in obs if folds[o.stem] == fold]

    ds = CropDataset(tr, paths.cache, cfg.img_size, cfg.crop, cfg.steps_per_epoch * cfg.batch_size,
                     cfg.pos_crop_frac, seed=cfg.seed + 1000 * fold)
    model = build_model(cfg.encoder, cfg.encoder_weights).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, pct_start=0.1,
                                                total_steps=cfg.epochs * cfg.steps_per_epoch)
    use_amp = cfg.amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = BceDiceLoss(cfg.dice_weight)
    ck_path = paths.weights / tag / f"fold{fold}.pt"
    best, history = -1.0, []
    pc = PostConfig()
    t_start = time.time()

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
        # stop when another epoch (plus a validation) would not fit in the time budget
        out_of_time = cfg.max_hours is not None and \
            time.time() - t_start + 1.5 * (time.time() - t0) > cfg.max_hours * 3600
        if (ep + 1) % cfg.val_every == 0 or ep == cfg.epochs - 1 or out_of_time:
            pq = validate(model, va, paths, cfg.img_size, pc, dev)
            history.append((ep + 1, pq))
            msg += f" val PQ {pq:.4f}"
            if pq > best:
                best = pq
                save_checkpoint(model, ck_path, {"encoder": cfg.encoder, "img_size": cfg.img_size,
                                                 "fold": fold, "val_pq": pq, "epoch": ep + 1,
                                                 "config": cfg.to_dict()})
                msg += " *"
        log(msg)
        if out_of_time and ep < cfg.epochs - 1:
            log(f"[{tag} f{fold}] time budget of {cfg.max_hours:.2f} h reached, stopping after epoch {ep + 1}")
            break

    write_oof(ck_path, va, paths, tag, cfg.tta)
    return {"fold": fold, "best_val_pq": best, "history": history, "checkpoint": str(ck_path)}


def write_oof(ck_path: Path, va: list[Observation], paths: Paths, tag: str, tta: int) -> None:
    dev = device()
    model, meta = load_checkpoint(ck_path, dev)
    out = paths.oof / tag
    out.mkdir(parents=True, exist_ok=True)
    for o in va:
        planes = np.load(cache_paths(paths.cache, o.stem, meta["img_size"])[0]).astype(np.float32)
        np.save(out / f"{o.stem}.npy", predict_prob([model], planes, tta, dev).astype(np.float16))


# ---------------------------------------------------------------- 3. candidates + tuning

def oof_prob(stem: str, paths: Paths, tags: list[str]) -> np.ndarray:
    """Equal-weight blend of the out-of-fold maps of several model families."""
    return np.mean([np.load(paths.oof / t / f"{stem}.npy").astype(np.float32) for t in tags], axis=0)


def build_table(meta: dict, paths: Paths, tags: list[str], pc: PostConfig,
                stems: list[str] | None = None) -> tuple[CandidateTable, dict]:
    """Candidates, features and exact PQ bookkeeping for every OOF image."""
    obs = [o for o in meta["obs"] if stems is None or o.stem in set(stems)]
    X, s, t, n, g, st, rles_by_stem = [], [], [], [], [], [], {}
    G = 0
    for o in obs:
        prob = upsample(oof_prob(o.stem, paths, tags))
        cands = candidates(prob, pc)
        rles = candidate_rles(cands)
        rles_by_stem[o.stem] = rles
        f = features(prob, cands, read_gray(o.image_path), meta["disks"][o.stem], pc)
        si, ti = candidate_targets(rles, o.gt_rles)
        X.append(f), s.append(si), t.append(ti)
        n.append(np.full(len(rles), o.n_sets)), g.append(np.full(len(rles), meta["folds"][o.stem]))
        st.append(np.full(len(rles), o.stem, dtype=object))
        G += sum(len(x) for x in o.gt_rles)
    cat = lambda a, dt=None: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
    tab = CandidateTable(np.concatenate(X) if X else np.zeros((0, 18), np.float32),
                         cat(s, np.float64), cat(n, np.int32), cat(t, np.int32), cat(g, np.int32),
                         cat(st, object), G)
    return tab, rles_by_stem


def tune_postprocess(meta: dict, paths: Paths, tags: list[str], grid: dict | None = None,
                     n_images: int = 150, seed: int = 0, log=print) -> tuple[PostConfig, list]:
    """Grid search of candidate settings on a sample of OOF images, scored by the PQ
    reached with the best area-free keep rule (an oracle-free proxy: keep all candidates
    whose core area exceeds min_area)."""
    grid = grid or {"t_low": [0.25, 0.3, 0.35], "t_high": [0.5, 0.6], "join_px": [0, 6, 12],
                    "t_core": [0.35, 0.45], "min_area": [30, 100, 250]}
    rng = np.random.default_rng(seed)
    stems = [o.stem for o in meta["obs"]]
    stems = list(rng.choice(stems, size=min(n_images, len(stems)), replace=False))
    results = []
    keys = list(grid)
    for vals in itertools.product(*grid.values()):
        pc = PostConfig(**dict(zip(keys, vals)))
        if pc.t_low > pc.t_core or pc.t_core > pc.t_high:
            continue
        tab, _ = build_table(meta, paths, tags, pc, stems)
        pq = pq_of(np.ones(len(tab.y), bool), tab)
        results.append((pq, pc))
        log(f"  {pc.to_dict()} -> keep-all PQ {pq:.4f}")
    results.sort(key=lambda r: -r[0])
    return results[0][1], results


def fit_rescorer(meta: dict, paths: Paths, tags: list[str], pc: PostConfig) -> tuple[Rescorer, dict]:
    tab, rles = build_table(meta, paths, tags, pc)
    r = Rescorer()
    info = r.fit(tab)
    # cross-check the bookkeeping against the exact metric on the kept OOF candidates
    keep = info["oof_pred"] > r.tau
    preds = {s: [] for s in rles}
    idx = {s: 0 for s in rles}
    for k, s in zip(keep, tab.stem):
        if k:
            preds[s].append(rles[s][idx[s]])
        idx[s] += 1
    gts = {o.stem: o.gt_rles for o in meta["obs"] if o.stem in rles}
    exact = pq_dataset(preds, gts)
    info["exact_cv"] = exact.summary()
    pc.tau = r.tau
    return r, info


# ---------------------------------------------------------------- 4. test prediction

def load_families(weights_dir: Path, tags: list[str], dev: str) -> dict[str, list]:
    fam = {}
    for t in tags:
        cks = sorted((weights_dir / t).glob("fold*.pt"))
        if not cks:
            raise FileNotFoundError(f"no checkpoints in {weights_dir / t}")
        fam[t] = [load_checkpoint(c, dev) for c in cks]
    return fam


def predict_image(img: np.ndarray, families: dict, tta: int, dev: str) -> tuple[np.ndarray, tuple]:
    """Full-resolution probability (families averaged with equal weight) and the disk."""
    probs, disk, planes_by_size = [], None, {}
    for members in families.values():
        size = members[0][1]["img_size"]
        if size not in planes_by_size:
            planes_by_size[size], d = make_planes(img, size)
            disk = (d.cx, d.cy, d.r)
        probs.append(upsample(predict_prob([m for m, _ in members], planes_by_size[size], tta, dev)))
    return np.mean(probs, axis=0), disk


def predict_test(paths: Paths, tags: list[str], pc: PostConfig, rescorer: Rescorer,
                 out_csv: Path, tta: int = 8, limit: int | None = None, log=print) -> list:
    dev = device()
    families = load_families(paths.weights, tags, dev)
    rows, n_kept = [], 0
    tests = list_test(paths.data_root)[:limit]
    t0 = time.time()
    for i, (stem, path) in enumerate(tests):
        img = read_gray(path)
        prob, disk = predict_image(img, families, tta, dev)
        cands = candidates(prob, pc)
        keep = rescorer.keep(features(prob, cands, img, disk, pc))
        for (sl, core), k in zip(cands, keep):
            if k:
                rle = candidate_rles([(sl, core)])[0]
                rows.append((stem, rle["counts"].decode("ascii")))
                n_kept += 1
        if (i + 1) % 20 == 0:
            log(f"  {i + 1}/{len(tests)} images, {n_kept} filaments, {time.time() - t0:.0f}s")
    write_submission(rows, out_csv)
    log(f"wrote {out_csv}: {len(rows)} filaments on {len({r[0] for r in rows})}/{len(tests)} images "
        f"in {time.time() - t0:.0f}s")
    return rows


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
