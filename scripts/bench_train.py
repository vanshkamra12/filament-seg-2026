"""Time training steps and validation on the current device, so a session can size its
epochs to fit Kaggle's time limit. Needs the cache from the prepare stage.

    python scripts/bench_train.py --encoder efficientnet-b3 --bs 8 --work work --out bench.json

Writes {"ok": true, "s_per_step": ..., "s_per_val_image": ..., "bs": ...} or {"ok": false, ...}
(e.g. on CUDA out-of-memory) so the caller can retry with a smaller batch.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from filament.config import Paths, PostConfig, TrainConfig  # noqa: E402
from filament import pipeline as P  # noqa: E402
from filament.data import load_pickle  # noqa: E402
from filament.dataset import CropDataset  # noqa: E402
from filament.model import BceDiceLoss, build_model  # noqa: E402


def bench(a) -> dict:
    paths = Paths(work=a.work)
    meta = load_pickle(paths.work / "train_meta.pkl")
    cfg = TrainConfig(encoder=a.encoder, encoder_weights=None, img_size=a.img_size, crop=a.crop,
                      batch_size=a.bs, num_workers=a.workers)
    dev = P.device()
    stems = [o.stem for o in meta["obs"]]
    n = a.warmup + a.steps
    ds = CropDataset(stems, paths.cache, cfg.img_size, cfg.crop, n * cfg.batch_size, cfg.pos_crop_frac)
    dl = DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=dev == "cuda",
                    drop_last=True)
    model = build_model(cfg.encoder, None).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = BceDiceLoss()
    model.train()
    t0 = None
    for i, (x, y) in enumerate(dl):
        if i == a.warmup:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            loss = loss_fn(model(x).float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss.item()
    s_step = (time.time() - t0) / a.steps
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0.0
    t1 = time.time()
    P.validate(model, meta["obs"][:a.val_images], paths, cfg.img_size, PostConfig(), dev)
    s_val = (time.time() - t1) / a.val_images
    return {"ok": True, "s_per_step": s_step, "s_per_val_image": s_val, "bs": a.bs, "max_mem_gb": mem,
            "device": torch.cuda.get_device_name() if dev == "cuda" else "cpu"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="efficientnet-b3")
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--img-size", type=int, default=1024)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--val-images", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("bench.json"))
    a = ap.parse_args()
    try:
        res = bench(a)
    except torch.OutOfMemoryError as e:
        res = {"ok": False, "bs": a.bs, "error": f"out of memory: {str(e)[:200]}"}
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
