"""The steps the notebook calls: prepare, train, out-of-fold candidates, tuning,
rescorer, cross-validation and test prediction."""
from __future__ import annotations

import itertools
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils
from torch.utils.data import DataLoader

from .config import FULL_SIZE, Paths, PostConfig, TrainConfig
from .data import Observation, find_image_dir, list_test, load_pickle, load_train, make_folds, read_gray, save_pickle
from .dataset import CropDataset, build_cache, cache_paths
from .metrics import pq_dataset
from .neighbors import build_neighbor_cache
from .model import BceDiceLoss, build_model, load_checkpoint, predict_prob, save_checkpoint
from .postprocess import candidate_rles, candidates, features, label_low, select, upsample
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

def prepare(paths: Paths, img_size: int = 1024, n_folds: int = 5, seed: int = 42,
            neighbor_dir: Path | None = None) -> dict:
    """Read annotations, build week-grouped folds and the preprocessed cache (plus, optionally,
    label-transferred neighbour frames for training)."""
    meta_file = paths.work / "train_meta.pkl"
    if meta_file.exists():
        meta = load_pickle(meta_file)
        if not meta["obs"][0].image_path.exists():  # cache made elsewhere: re-root the images
            img_dir = find_image_dir(paths.data_root, "train")
            for o in meta["obs"]:
                o.image_path = img_dir / o.image_path.name
    else:
        obs = load_train(paths.data_root)
        meta = {"obs": obs, "folds": make_folds(obs, n_folds, seed)}
        save_pickle(meta, meta_file)
    meta["disks"] = build_cache(meta["obs"], paths.cache, img_size)
    meta["neighbors"] = build_neighbor_cache(meta, neighbor_dir, paths.cache, img_size) if neighbor_dir else {}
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

    # neighbour frames only of training-fold observations, so validation stays unseen
    tr_set = set(tr)
    extra = [f for f, src in meta.get("neighbors", {}).items() if src in tr_set] if cfg.neighbor_frac else []
    ds = CropDataset(tr, paths.cache, cfg.img_size, cfg.crop, cfg.steps_per_epoch * cfg.batch_size,
                     cfg.pos_crop_frac, seed=cfg.seed + 1000 * fold, extra=extra, extra_frac=cfg.neighbor_frac)
    if extra:
        log(f"[{tag} f{fold}] {len(tr)} training observations + {len(extra)} neighbour frames")
    ck_path = paths.weights / tag / f"fold{fold}.pt"
    best, history = -1.0, []
    if cfg.init_dir:  # fine-tuning: the starting checkpoint is the one to beat
        model, init_meta = load_checkpoint(Path(cfg.init_dir) / f"fold{fold}.pt", dev)
        best = validate(model, va, paths, cfg.img_size, PostConfig(), dev)
        history.append((0, best))
        save_checkpoint(model, ck_path, {**init_meta, "val_pq": best, "epoch": 0, "config": cfg.to_dict()})
        log(f"[{tag} f{fold}] start from {cfg.init_dir}: val PQ {best:.4f}")
    else:
        model = build_model(cfg.encoder, cfg.encoder_weights).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, pct_start=0.1,
                                                total_steps=cfg.epochs * cfg.steps_per_epoch)
    use_amp = cfg.amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = BceDiceLoss(cfg.dice_weight, cfg.lovasz_weight)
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

def blend(maps: dict[str, np.ndarray], weights: dict | None = None) -> np.ndarray:
    """Weighted mean of per-family probability maps (equal weights when ``weights`` is None)."""
    w = {t: (1.0 if weights is None else float(weights.get(t, 0.0))) for t in maps}
    tot = sum(w.values())
    size = max(m.shape[0] for m in maps.values())
    if any(m.shape[0] != size for m in maps.values()):  # families trained at different resolutions
        maps = {t: upsample(m, size) for t, m in maps.items()}
    return sum(w[t] * maps[t].astype(np.float32) for t in maps) / max(tot, 1e-9)


def oof_maps(stem: str, paths: Paths, tags: list[str]) -> dict[str, np.ndarray]:
    return {t: np.load(paths.oof / t / f"{stem}.npy") for t in tags}


def oof_prob(stem: str, paths: Paths, tags: list[str], weights: dict | None = None) -> np.ndarray:
    """Blend of the out-of-fold maps of several model families."""
    return blend(oof_maps(stem, paths, tags), weights)


# Work shared with forked worker processes (set before the pool starts, read-only there).
_CTX: dict = {}


def _pool_map(fn, items: list, workers: int | None):
    workers = workers or min(os.cpu_count() or 1, 8)
    if workers <= 1 or len(items) < 2:
        return [fn(i) for i in items]
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(fn, items, chunksize=1)


def _table_rows(i: int):
    meta, paths, tags, pc = _CTX["meta"], _CTX["paths"], _CTX["tags"], _CTX["pc"]
    o = _CTX["obs"][i]
    prob = upsample(oof_prob(o.stem, paths, tags, pc.family_weights))
    cands = candidates(prob, pc)
    rles = candidate_rles(cands)
    f = features(prob, cands, read_gray(o.image_path), meta["disks"][o.stem], pc)
    si, ti = candidate_targets(rles, o.gt_rles)
    return o.stem, f, si, ti, rles


def build_table(meta: dict, paths: Paths, tags: list[str], pc: PostConfig,
                stems: list[str] | None = None, workers: int | None = None) -> tuple[CandidateTable, dict]:
    """Candidates, features and exact PQ bookkeeping for every OOF image."""
    keep = None if stems is None else set(stems)
    obs = [o for o in meta["obs"] if keep is None or o.stem in keep]
    _CTX.update(meta=meta, paths=paths, tags=tags, pc=pc, obs=obs)
    rows = _pool_map(_table_rows, list(range(len(obs))), workers)
    X, s, t, n, g, st, rles_by_stem = [], [], [], [], [], [], {}
    for o, (stem, f, si, ti, rles) in zip(obs, rows):
        rles_by_stem[stem] = rles
        X.append(f), s.append(si), t.append(ti)
        n.append(np.full(len(rles), o.n_sets)), g.append(np.full(len(rles), meta["folds"][stem]))
        st.append(np.full(len(rles), stem, dtype=object))
    G = sum(len(x) for o in obs for x in o.gt_rles)
    cat = lambda a, dt=None: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
    tab = CandidateTable(np.concatenate(X) if X else np.zeros((0, 18), np.float32),
                         cat(s, np.float64), cat(n, np.int32), cat(t, np.int32), cat(g, np.int32),
                         cat(st, object), G)
    return tab, rles_by_stem


DEFAULT_GRID = {"t_low": [0.2, 0.25, 0.3, 0.35], "t_high": [0.45, 0.5, 0.6, 0.7],
                "join_px": [0, 4, 8, 12, 16], "t_core": [0.3, 0.35, 0.4, 0.45, 0.5],
                "min_area": [30, 100, 250]}


def _grid_configs(grid: dict) -> list[PostConfig]:
    keys = list(grid)
    pcs = [PostConfig(**dict(zip(keys, v))) for v in itertools.product(*grid.values())]
    return [pc for pc in pcs if pc.t_low <= pc.t_core <= pc.t_high]


def _gt_label_maps(o: Observation) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per annotation set: a label map (0 = background) and the area of each label.
    Filaments of one set practically never overlap (~1e-5 of the pixels), so this is exact
    for tuning; the rescorer stage uses the exact RLE metric."""
    out = []
    for gt in o.gt_rles:
        lab = np.zeros((FULL_SIZE, FULL_SIZE), np.int32)
        for j, r in enumerate(gt, start=1):
            lab[mask_utils.decode(r).astype(bool)] = j
        out.append((lab, np.bincount(lab.ravel(), minlength=len(gt) + 1)))
    return out


def _sum_matched_iou(cands: list, gts: list) -> float:
    """Sum over candidates and annotation sets of the matched IoU (IoU > 0.5 is unique)."""
    tot = 0.0
    for sl, core in cands:
        a = core.sum()
        for lab, areas in gts:
            c = np.bincount(lab[sl][core], minlength=len(areas))
            c[0] = 0
            j = int(c.argmax())
            if c[j]:
                iou = c[j] / (a + areas[j] - c[j])
                if iou > 0.5:
                    tot += iou
    return tot


def _tune_image(i: int) -> np.ndarray:
    """-> (n_blends, n_configs, 2): summed matched IoU and summed n_sets of keep-all candidates."""
    o, pcs, blends = _CTX["obs"][i], _CTX["pcs"], _CTX["blends"]
    maps = oof_maps(o.stem, _CTX["paths"], _CTX["tags"])
    gts = _gt_label_maps(o)
    by_label: dict[tuple, list[int]] = {}
    for ci, pc in enumerate(pcs):
        by_label.setdefault((pc.t_low, pc.join_px), []).append(ci)
    out = np.zeros((len(blends), len(pcs), 2))
    for bi, w in enumerate(blends):
        prob = upsample(blend(maps, w))
        for (t_low, join_px), cis in by_label.items():
            labels, _ = label_low(prob, t_low, join_px)
            for ci in cis:
                cands = select(prob, labels, pcs[ci])
                out[bi, ci] = _sum_matched_iou(cands, gts), len(cands) * o.n_sets
    return out


def tune_postprocess(meta: dict, paths: Paths, tags: list[str], grid: dict | None = None,
                     n_images: int = 150, seed: int = 0, log=print, blends: list | None = None,
                     rerank: int = 0, workers: int | None = None) -> tuple[PostConfig, list]:
    """Grid search of candidate settings (and family blend weights) on a sample of OOF images.

    Every image is processed once for the whole grid; settings that share t_low and join_px
    share one labelling. The score is keep-all PQ (no rescorer). With ``rerank`` > 0 the best
    settings are re-scored by the rescorer's cross-validated PQ on all OOF images, which is
    the quantity that is finally optimised.
    """
    pcs = _grid_configs(grid or DEFAULT_GRID)
    blends = blends or [None]
    rng = np.random.default_rng(seed)
    obs = list(meta["obs"])
    if n_images and n_images < len(obs):
        obs = [obs[i] for i in sorted(rng.choice(len(obs), size=n_images, replace=False))]
    _CTX.update(paths=paths, tags=tags, obs=obs, pcs=pcs, blends=blends)
    t0 = time.time()
    acc = np.sum(_pool_map(_tune_image, list(range(len(obs))), workers), axis=0)
    G = sum(len(x) for o in obs for x in o.gt_rles)
    pq = acc[..., 0] / (0.5 * acc[..., 1] + 0.5 * G)
    log(f"  tuned {len(blends)} blends x {len(pcs)} settings on {len(obs)} images in {time.time() - t0:.0f}s")
    results = []
    for bi, w in enumerate(blends):
        for ci, pc in enumerate(pcs):
            results.append((float(pq[bi, ci]), PostConfig(**{**pc.to_dict(), "family_weights": w})))
    results.sort(key=lambda r: -r[0])
    for q, pc in results[:10]:
        log(f"  {pc.to_dict()} -> keep-all PQ {q:.4f}")
    if rerank:
        scored = []
        for q, pc in results[:rerank]:
            _, info = fit_rescorer(meta, paths, tags, pc, workers=workers)
            scored.append((info["cv_pq"], pc))
            log(f"  rerank {pc.to_dict()} keep-all {q:.4f} -> rescorer CV PQ {info['cv_pq']:.4f}")
        scored.sort(key=lambda r: -r[0])
        return scored[0][1], scored + results[rerank:]
    return results[0][1], results


def fit_rescorer(meta: dict, paths: Paths, tags: list[str], pc: PostConfig,
                 workers: int | None = None) -> tuple[Rescorer, dict]:
    tab, rles = build_table(meta, paths, tags, pc, workers=workers)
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


def predict_image(img: np.ndarray, families: dict, tta: int, dev: str,
                  weights: dict | None = None) -> tuple[np.ndarray, tuple]:
    """Full-resolution probability (families blended with ``weights``) and the disk."""
    probs, disk, planes_by_size = {}, None, {}
    for tag, members in families.items():
        size = members[0][1]["img_size"]
        if size not in planes_by_size:
            planes_by_size[size], d = make_planes(img, size)
            disk = (d.cx, d.cy, d.r)
        probs[tag] = upsample(predict_prob([m for m, _ in members], planes_by_size[size], tta, dev))
    return blend(probs, weights), disk


def predict_test(paths: Paths, tags: list[str], pc: PostConfig, rescorer: Rescorer,
                 out_csv: Path, tta: int = 8, limit: int | None = None, log=print) -> list:
    dev = device()
    families = load_families(paths.weights, tags, dev)
    rows, n_kept = [], 0
    tests = list_test(paths.data_root)[:limit]
    t0 = time.time()
    for i, (stem, path) in enumerate(tests):
        img = read_gray(path)
        prob, disk = predict_image(img, families, tta, dev, pc.family_weights)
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


def write_test_maps(paths: Paths, tags: list[str], out_dir: Path, tta: int = 8,
                    limit: int | None = None, log=print) -> None:
    """Per-family test probability maps at the training resolution (fold average, TTA), saved
    like the OOF maps (out_dir/<family>/<stem>.npy, float16), so blending, stacking and
    post-processing can run later without a GPU."""
    dev = device()
    tests = list_test(paths.data_root)[:limit]
    for t in tags:
        members = load_families(paths.weights, [t], dev)[t]
        size = members[0][1]["img_size"]
        (out_dir / t).mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for stem, path in tests:
            planes, _ = make_planes(read_gray(path), size)
            prob = predict_prob([m for m, _ in members], planes, tta, dev)
            np.save(out_dir / t / f"{stem}.npy", prob.astype(np.float16))
        log(f"  test maps {t}: {len(tests)} images in {time.time() - t0:.0f}s")
        del members
        if dev == "cuda":
            torch.cuda.empty_cache()


def predict_from_maps(paths: Paths, tags: list[str], pc: PostConfig, rescorer: Rescorer,
                      test_maps: Path, out_csv: Path, log=print) -> list:
    """predict_test, but from saved test maps (CPU only): blend, candidates, rescorer."""
    rows = []
    tests = list_test(paths.data_root)
    t0 = time.time()
    for stem, path in tests:
        img = read_gray(path)
        _, d = make_planes(img, 256)
        prob = upsample(blend({t: np.load(test_maps / t / f"{stem}.npy") for t in tags}, pc.family_weights))
        cands = candidates(prob, pc)
        keep = rescorer.keep(features(prob, cands, img, (d.cx, d.cy, d.r), pc))
        for (sl, core), k in zip(cands, keep):
            if k:
                rows.append((stem, candidate_rles([(sl, core)])[0]["counts"].decode("ascii")))
    write_submission(rows, out_csv)
    log(f"wrote {out_csv}: {len(rows)} filaments on {len({r[0] for r in rows})}/{len(tests)} images "
        f"in {time.time() - t0:.0f}s")
    return rows


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
