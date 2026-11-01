"""Probability map -> candidate filaments -> per-candidate features.

Candidates are found permissively (hysteresis + joining nearby fragments, which fights
the fragmentation penalty); the rescorer then decides which ones to keep.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .config import FULL_SIZE, PostConfig
from .rle import encode

FEATURE_NAMES = [
    "log_area", "log_area_low", "p_mean", "p_max", "p_p90", "persist_06", "persist_08",
    "n_frag", "log_bbox_h", "log_bbox_w", "extent", "elongation", "r_over_R",
    "local_contrast", "darkness", "edge_prob", "n_cands", "area_rank",
]


def upsample(prob: np.ndarray, size: int = FULL_SIZE) -> np.ndarray:
    if prob.shape[0] == size:
        return prob.astype(np.float32)
    return cv2.resize(prob.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)


def label_low(prob: np.ndarray, t_low: float, join_px: int) -> tuple[np.ndarray, int]:
    """Connected support regions (prob > t_low); fragments closer than join_px share a label."""
    low = prob > t_low
    if join_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * join_px + 1, 2 * join_px + 1))
        grouped = cv2.dilate(low.astype(np.uint8), k) > 0
        labels, n = ndi.label(grouped, structure=np.ones((3, 3)))
        labels = labels * low
    else:
        labels, n = ndi.label(low, structure=np.ones((3, 3)))
    return labels, n


def select(prob: np.ndarray, labels: np.ndarray, pc: PostConfig) -> list[tuple[tuple[slice, slice], np.ndarray]]:
    """Regions with a seed above t_high; core = pixels above t_core, at least min_area of them."""
    out = []
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        member = labels[sl] == i
        p = prob[sl]
        pmax = p[member].max()
        if pmax < pc.t_high:
            continue
        core = member & (p > max(pc.t_core, pc.rel_core * pmax))
        if pc.fill_holes or pc.close_px:
            free = (labels[sl] == 0) | member  # never grow over another candidate
            grown = core
            if pc.close_px:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pc.close_px + 1, 2 * pc.close_px + 1))
                grown = cv2.morphologyEx(np.pad(core, pc.close_px + 1).astype(np.uint8), cv2.MORPH_CLOSE, k)
                grown = grown[pc.close_px + 1:-pc.close_px - 1, pc.close_px + 1:-pc.close_px - 1] > 0
            if pc.fill_holes:
                grown = ndi.binary_fill_holes(grown)
            core = core | (grown & free)
        if core.sum() < pc.min_area:
            continue
        out.append((sl, core))
    return out


def candidates(prob: np.ndarray, pc: PostConfig) -> list[tuple[tuple[slice, slice], np.ndarray]]:
    """-> list of (bounding slices, core mask inside the slices), one per candidate."""
    return select(prob, label_low(prob, pc.t_low, pc.join_px)[0], pc)


def _elongation(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return 1.0
    cov = np.cov(np.vstack([xs, ys]).astype(np.float64))
    ev = np.sort(np.linalg.eigvalsh(cov))
    return float(np.sqrt((ev[1] + 1e-6) / (ev[0] + 1e-6)))


def features(prob: np.ndarray, cands: list, img: np.ndarray, disk: tuple[float, float, float],
             pc: PostConfig) -> np.ndarray:
    """One row of FEATURE_NAMES per candidate. ``img`` is the 2048 grayscale frame."""
    cx, cy, r = disk
    rows = []
    areas = np.array([c.sum() for _, c in cands], dtype=np.float64)
    ranks = (np.argsort(np.argsort(-areas)) + 1) if len(areas) else areas
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    for (sl, core), rank in zip(cands, ranks):
        ys, xs = sl
        pad = 10
        y0, y1 = max(ys.start - pad, 0), min(ys.stop + pad, prob.shape[0])
        x0, x1 = max(xs.start - pad, 0), min(xs.stop + pad, prob.shape[1])
        big = np.zeros((y1 - y0, x1 - x0), bool)
        big[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = core
        p = prob[y0:y1, x0:x1]
        im = img[y0:y1, x0:x1].astype(np.float32)
        pv = p[big]
        area = big.sum()
        ring = (cv2.dilate(big.astype(np.uint8), ring_k) > 0) & ~big
        edge = (cv2.dilate(big.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~big
        ring_mean = im[ring].mean() if ring.any() else im.mean()
        my, mx = np.argwhere(big).mean(axis=0)
        rr = np.hypot(mx + x0 - cx, my + y0 - cy) / max(r, 1.0)
        low_area = (p > pc.t_low)[big | edge].sum()
        rows.append([
            np.log1p(area), np.log1p(low_area), pv.mean(), pv.max(), np.percentile(pv, 90),
            (pv > 0.6).mean(), (pv > 0.8).mean(),
            ndi.label(big, structure=np.ones((3, 3)))[1],
            np.log1p(ys.stop - ys.start), np.log1p(xs.stop - xs.start),
            area / max((ys.stop - ys.start) * (xs.stop - xs.start), 1),
            _elongation(big), rr,
            im[big].mean() / max(ring_mean, 1.0), im[big].mean() / 255.0,
            p[edge].mean() if edge.any() else 0.0,
            len(cands), rank,
        ])
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURE_NAMES))


def to_full_mask(sl: tuple[slice, slice], core: np.ndarray, size: int = FULL_SIZE) -> np.ndarray:
    m = np.zeros((size, size), bool)
    m[sl] = core
    return m


def candidate_rles(cands: list, size: int = FULL_SIZE) -> list[dict]:
    """COCO RLEs (bytes counts, ready for pycocotools) of every candidate."""
    out = []
    for sl, core in cands:
        rle = encode(to_full_mask(sl, core, size))
        rle["counts"] = rle["counts"].encode("ascii")
        out.append(rle)
    return out
