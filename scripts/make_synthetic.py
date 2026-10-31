"""Write a tiny fake dataset with the competition's layout, for smoke tests without the
real data: a limb-darkened disk with dark elongated 'filaments', COCO polygons, 1-3
annotation sets per observation, and a few test images.

    python scripts/make_synthetic.py --out work/synthetic --n-train 16 --n-test 4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def frame(rng, n_fil):
    s = 2048
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    cx, cy, r = s / 2 + rng.uniform(-30, 30), s / 2 + rng.uniform(-30, 30), rng.uniform(880, 940)
    rr = np.hypot(xx - cx, yy - cy) / r
    img = np.where(rr < 1, 170 * (1 - 0.45 * rr ** 2), 5).astype(np.float32)
    masks = []
    for _ in range(n_fil):
        m = np.zeros((s, s), np.uint8)
        ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.75) * r
        c = (int(cx + rad * np.cos(ang)), int(cy + rad * np.sin(ang)))
        cv2.ellipse(m, c, (int(rng.uniform(25, 90)), int(rng.uniform(4, 10))), rng.uniform(0, 180), 0, 360, 1, -1)
        img[m > 0] *= 0.6
        masks.append(m)
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), masks


def polygon(m):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.flatten().astype(float).tolist() for c in cs if len(c) >= 3]


def main(out: Path, n_train: int, n_test: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    (out / "train" / "train_images").mkdir(parents=True, exist_ok=True)
    (out / "test" / "test_images").mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "filament"}]}
    img_id = ann_id = 0
    for i in range(n_train):
        stem = f"2015{1 + i // 4:02d}{1 + 2 * (i % 4):02d}172714Mh"
        img, masks = frame(rng, int(rng.integers(2, 6)))
        cv2.imwrite(str(out / "train" / "train_images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        for a in range(int(rng.integers(1, 4))):  # annotation sets
            img_id += 1
            coco["images"].append({"id": img_id, "file_name": f"{stem}.jpg", "height": 2048, "width": 2048})
            for m in masks:
                if a > 0 and rng.random() < 0.2:
                    continue  # annotators disagree
                if a > 0:
                    m = cv2.dilate(m, np.ones((3, 3), np.uint8)) if rng.random() < 0.5 else m
                ann_id += 1
                x, y, w, h = cv2.boundingRect(m)
                coco["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": 1, "iscrowd": 0,
                                            "segmentation": polygon(m), "bbox": [x, y, w, h], "area": int(m.sum())})
    (out / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json").write_text(json.dumps(coco))
    for i in range(n_test):
        img, _ = frame(rng, int(rng.integers(2, 6)))
        cv2.imwrite(str(out / "test" / "test_images" / f"2017050{i}024112Bh.jpg"), img)
    print(f"synthetic data in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("work/synthetic"))
    ap.add_argument("--n-train", type=int, default=16)
    ap.add_argument("--n-test", type=int, default=4)
    a = ap.parse_args()
    main(a.out, a.n_train, a.n_test)
