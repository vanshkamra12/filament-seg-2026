"""Label transfer to unlabelled GONG archive frames taken minutes before/after a training frame.

Allowed by the organisers for training (discussion 748045); never used at inference. A filament
does not change in a few minutes and the Sun rotates < 0.08 deg in 8 minutes (under a pixel), so
the source frame's soft target is valid for the neighbour after correcting the telescope pointing:
both disks are fitted and the target is mapped centre-to-centre with the radius ratio. Frames whose
contrast plane does not correlate with the source after alignment (clouds, bad seeing, a failed
disk fit) are dropped.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import FULL_SIZE
from .data import read_gray
from .dataset import cache_paths
from .preprocess import make_planes


def disk_affine(src: tuple, dst: tuple, size: int) -> np.ndarray:
    """2x3 affine (in ``size`` px) mapping the source disk onto the destination disk."""
    s = size / FULL_SIZE
    (cx0, cy0, r0), (cx1, cy1, r1) = src, dst
    k = r1 / max(r0, 1.0)
    return np.array([[k, 0, cx1 * s - k * cx0 * s], [0, k, cy1 * s - k * cy0 * s]], np.float32)


def build_neighbor_cache(meta: dict, neighbor_dir: Path, cache: Path, size: int,
                         min_corr: float = 0.6, max_dr: float = 0.02, verbose: bool = True) -> dict:
    """Cache planes + transferred targets for neighbour frames. -> {frame: source stem}"""
    neighbor_dir = Path(neighbor_dir)
    index_file = cache / f"s{size}" / "neighbors.json"
    if index_file.exists():
        return json.loads(index_file.read_text())
    manifest = json.loads((neighbor_dir / "manifest.json").read_text())
    obs = {o.stem: o for o in meta["obs"]}
    kept, dropped = {}, {"missing": 0, "disk": 0, "corr": 0}
    for i, m in enumerate(manifest):
        frame, src = m["frame"], m["source"]
        path = neighbor_dir / "gong" / f"{frame}.jpg"
        if src not in obs or not path.exists():
            dropped["missing"] += 1
            continue
        planes, disk = make_planes(read_gray(path), size)
        d_src, d_dst = meta["disks"][src], (disk.cx, disk.cy, disk.r)
        if abs(d_dst[2] / d_src[2] - 1) > max_dr:
            dropped["disk"] += 1
            continue
        p_src, t_src = cache_paths(cache, src, size)
        A = disk_affine(d_src, d_dst, size)
        src_planes = np.load(p_src).astype(np.float32)
        warped = cv2.warpAffine(src_planes[..., 0], A, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
        # the disk fit can be off by a few px when the limb is clipped: refine the translation by
        # phase correlation of the contrast planes (same scene minutes apart -> sub-pixel)
        win = cv2.createHanningWindow((size, size), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(warped, planes[..., 0].astype(np.float32), win)
        if abs(dx) < 0.02 * size and abs(dy) < 0.02 * size:
            A[0, 2] += dx
            A[1, 2] += dy
            warped = cv2.warpAffine(src_planes[..., 0], A, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
        inside = planes[..., 2] < 0.95
        corr = float(np.corrcoef(warped[inside], planes[..., 0][inside])[0, 1]) if inside.any() else 0.0
        if not corr >= min_corr:
            dropped["corr"] += 1
            continue
        target = cv2.warpAffine(np.load(t_src).astype(np.float32), A, (size, size),
                                flags=cv2.INTER_LINEAR, borderValue=0)
        p_dst, t_dst = cache_paths(cache, frame, size)
        p_dst.parent.mkdir(parents=True, exist_ok=True)
        t_dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(p_dst, planes.astype(np.float16))
        np.save(t_dst, target.astype(np.float16))
        kept[frame] = src
        if verbose and (i + 1) % 200 == 0:
            print(f"  neighbours {i + 1}/{len(manifest)}: kept {len(kept)}, dropped {dropped}")
    index_file.parent.mkdir(parents=True, exist_ok=True)
    index_file.write_text(json.dumps(kept))
    print(f"neighbour frames: kept {len(kept)} of {len(manifest)}, dropped {dropped}")
    return kept
