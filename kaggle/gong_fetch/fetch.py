"""Kaggle CPU session: fetch unlabelled GONG H-alpha archive frames taken a few minutes before and
after each training observation, from the same site, for label transfer (training only).

The organisers allowed this (discussion 748045): the competition's own training labels are copied
to archive frames within a few minutes of the labelled frame, no new annotations are used, and no
frame within +/- 1 hour of any test image is fetched. Over 8 minutes the Sun rotates < 0.08 deg,
under one pixel at the disk centre; the residual pointing difference is corrected later by
re-fitting the disk (filament.neighbors).

Output in /kaggle/working: gong/<frame>.jpg, manifest.json [{frame, source, dt_s}], check.json
(how the archive JPEG compares with the competition JPEG of the same frame).
"""
import datetime as dt
import glob
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import requests

MAX_DT_S = 8 * 60
PER_SIDE = 2
TEST_GUARD_S = 3600
SLEEP_S = 0.4
TIME_CAP_H = 10.0

T0 = time.time()
W = Path("/kaggle/working")
OUT = W / "gong"
BASE = "https://gong2.nso.edu/HA/hag"
session = requests.Session()
session.headers["User-Agent"] = "filament-seg-2026 research (label transfer; polite, throttled)"


def log(msg):
    print(f"[{(time.time() - T0) / 3600:5.2f} h] {msg}", flush=True)


def ts(stem: str) -> dt.datetime:
    return dt.datetime.strptime(stem[:14], "%Y%m%d%H%M%S")


def get(url: str, fails: list) -> bytes | None:
    for attempt in range(4):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 200:
                fails.clear()
                time.sleep(SLEEP_S)
                return r.content
            if r.status_code in (403, 429, 503):
                log(f"HTTP {r.status_code} on {url}, backing off")
                time.sleep(60 * (attempt + 1))
                continue
            return None
        except requests.RequestException as e:
            log(f"error {e!r} on {url}")
            time.sleep(10 * (attempt + 1))
    fails.append(url)
    return None


def main():
    OUT.mkdir(exist_ok=True)
    js = glob.glob("/kaggle/input/**/*Annotations*train*.json", recursive=True)[0]
    root = Path(js).parents[1]
    coco = json.load(open(js))
    train = sorted({Path(im["file_name"]).stem for im in coco["images"]})
    test = sorted(p.stem for p in (root / "test").rglob("*.jp*g"))
    test_t = np.array([ts(s).timestamp() for s in test])
    log(f"{len(train)} training observations, {len(test)} test images")

    fails: list = []
    # 1. does the archive JPEG match the competition JPEG of the same frame?
    checks = []
    for stem in train[::70][:10]:
        t = ts(stem)
        raw = get(f"{BASE}/{t:%Y%m}/{t:%Y%m%d}/{stem}.jpg", fails)
        if raw is None:
            continue
        a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(next((root / "train").rglob(f"{stem}.jp*g"))), cv2.IMREAD_GRAYSCALE)
        c = {"stem": stem, "archive_shape": list(a.shape), "comp_shape": list(b.shape)}
        if a.shape == b.shape:
            c.update(mae=float(np.abs(a.astype(float) - b).mean()),
                     corr=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
                     archive_mean=float(a.mean()), comp_mean=float(b.mean()))
        checks.append(c)
        log(f"check {c}")
    (W / "check.json").write_text(json.dumps(checks, indent=2))

    # 2. neighbours: same site, within MAX_DT_S, PER_SIDE nearest on each side, away from test frames
    listings: dict[str, list[str]] = {}
    manifest = []
    for i, stem in enumerate(train):
        if time.time() - T0 > TIME_CAP_H * 3600 or len(fails) >= 20:
            log("stopping early (time cap or repeated failures)")
            break
        t, site = ts(stem), stem[14:]
        day = f"{t:%Y%m}/{t:%Y%m%d}"
        if day not in listings:
            html = get(f"{BASE}/{day}/", fails)
            listings[day] = sorted(set(re.findall(r'href="(\d{14}[A-Z]h)\.jpg"', html.decode("latin-1")))) if html else []
        cands = [s for s in listings[day] if s[14:] == site and s != stem
                 and 0 < abs((ts(s) - t).total_seconds()) <= MAX_DT_S
                 and np.abs(test_t - ts(s).timestamp()).min() > TEST_GUARD_S]
        before = sorted([s for s in cands if ts(s) < t], key=lambda s: t - ts(s))[:PER_SIDE]
        after = sorted([s for s in cands if ts(s) > t], key=lambda s: ts(s) - t)[:PER_SIDE]
        for s in before + after:
            dst = OUT / f"{s}.jpg"
            if not dst.exists():
                raw = get(f"{BASE}/{day}/{s}.jpg", fails)
                if raw is None:
                    continue
                dst.write_bytes(raw)
            manifest.append({"frame": s, "source": stem, "dt_s": (ts(s) - t).total_seconds()})
        if (i + 1) % 50 == 0:
            log(f"{i + 1}/{len(train)} observations, {len(manifest)} neighbour frames")
            (W / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (W / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log(f"RESULT {len(manifest)} neighbour frames for {len({m['source'] for m in manifest})} observations")


if __name__ == "__main__":
    main()
