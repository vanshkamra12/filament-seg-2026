"""Solar-disk fitting, limb-darkening removal and the 3 network input planes.

GONG H-alpha frames are darker towards the limb and vary in exposure between sites.
Dividing by the radial brightness profile flattens the disk so a filament looks the
same at the centre and near the limb.

Input planes (all roughly zero-centred):
  0. contrast  - intensity / radial profile (the main signal)
  1. intensity - intensity / disk median (keeps absolute darkness)
  2. radius    - r / R (lets the model learn limb effects)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Disk:
    cx: float  # in full-resolution (2048) pixels
    cy: float
    r: float


def _fit_circle(points: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle fit (Kasa)."""
    x, y = points[:, 0].astype(np.float64), points[:, 1].astype(np.float64)
    a = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    c, *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = c[0] / 2, c[1] / 2
    r = np.sqrt(c[2] + cx ** 2 + cy ** 2)
    return float(cx), float(cy), float(r)


def fit_disk(img: np.ndarray) -> Disk:
    """Fit the solar limb on a 512 px copy, return the circle in input coordinates."""
    h, w = img.shape
    s = 512 / max(h, w)
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (blur > 0.5 * t).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return Disk(w / 2, h / 2, 0.45 * min(h, w))
    pts = max(contours, key=cv2.contourArea)[:, 0, :]
    # drop points on the frame border (clipped disks)
    keep = (pts[:, 0] > 1) & (pts[:, 0] < small.shape[1] - 2) & (pts[:, 1] > 1) & (pts[:, 1] < small.shape[0] - 2)
    if keep.sum() > 50:
        pts = pts[keep]
    cx, cy, r = _fit_circle(pts)
    return Disk(cx / s, cy / s, r / s)


def radial_profile(img: np.ndarray, rr: np.ndarray, inside: np.ndarray, n_bins: int = 128) -> np.ndarray:
    """Median intensity per radius bin, smoothed; returns a per-pixel background."""
    bins = np.clip((rr * n_bins).astype(np.int32), 0, n_bins - 1)
    vals = img[inside].astype(np.float32)
    b = bins[inside]
    order = np.argsort(b, kind="stable")
    vals, b = vals[order], b[order]
    edges = np.searchsorted(b, np.arange(n_bins + 1))
    prof = np.full(n_bins, np.nan, np.float32)
    for i in range(n_bins):
        if edges[i + 1] - edges[i] > 20:
            prof[i] = np.median(vals[edges[i]:edges[i + 1]])
    valid = ~np.isnan(prof)
    if valid.sum() < 2:
        return np.full(img.shape, max(float(np.median(vals)) if vals.size else 1.0, 1.0), np.float32)
    prof = np.interp(np.arange(n_bins), np.flatnonzero(valid), prof[valid]).astype(np.float32)
    prof = np.convolve(np.pad(prof, 3, mode="edge"), np.ones(7) / 7, mode="valid").astype(np.float32)
    return np.maximum(prof[bins], 1.0)


def make_planes(img_full: np.ndarray, size: int) -> tuple[np.ndarray, Disk]:
    """uint8 2048x2048 image -> (size x size x 3 float32 planes, disk in 2048 px)."""
    disk = fit_disk(img_full)
    img = cv2.resize(img_full, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    s = size / img_full.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rr = np.hypot(xx - disk.cx * s, yy - disk.cy * s) / max(disk.r * s, 1.0)
    inside = rr < 0.995
    bg = radial_profile(img, rr, inside)
    contrast = np.where(inside, img / bg, 1.0)
    med = float(np.median(img[inside])) if inside.any() else 1.0
    planes = np.stack([
        np.clip((contrast - 1.0) / 0.15, -5, 5),
        np.where(inside, np.clip(img / max(med, 1.0), 0, 2) - 1.0, -1.0),
        np.clip(rr, 0, 1.2),
    ], axis=-1).astype(np.float32)
    return planes, disk
