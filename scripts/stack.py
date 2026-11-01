"""Second stage and test-map utilities (see src/filament/stack.py).

  # per-family test maps at training resolution (GPU)
  python scripts/stack.py test-maps --encoders efficientnet-b3 resnet34 --out work/test_maps
  # second-stage U-Net on image + first-stage OOF maps, folds 0-2, then its test maps
  python scripts/stack.py train --families efficientnet-b3 resnet34 --folds 0 1 2
  python scripts/stack.py predict --test-maps work/test_maps
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from filament import pipeline as P  # noqa: E402
from filament.config import Paths, TrainConfig, find_data_root  # noqa: E402
from filament.data import list_test  # noqa: E402
from filament.stack import predict_stack_test, train_stack_fold  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test-maps", "train", "predict"])
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--weights", type=Path, default=Path("weights"))
    ap.add_argument("--encoders", nargs="+", default=[])
    ap.add_argument("--families", nargs="+", default=[])
    ap.add_argument("--encoder", default="resnet34", help="second-stage encoder")
    ap.add_argument("--tag", default="stack")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=1024)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--map-drop", type=float, default=0.15)
    ap.add_argument("--fold-hours", type=float, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--test-maps", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("work/test_maps"))
    a = ap.parse_args()
    paths = Paths(data_root=a.data or find_data_root(), work=a.work, weights=a.weights)

    if a.cmd == "test-maps":
        P.write_test_maps(paths, a.encoders, a.out, tta=a.tta, limit=a.limit)
    elif a.cmd == "train":
        meta = P.prepare(paths, a.img_size)
        cfg = TrainConfig(encoder=a.encoder, encoder_weights=None if a.no_pretrained else "imagenet",
                          img_size=a.img_size, crop=a.crop, batch_size=a.bs, epochs=a.epochs,
                          steps_per_epoch=a.steps, lr=a.lr, tta=a.tta, num_workers=a.workers,
                          val_every=min(2, a.epochs), max_hours=a.fold_hours)
        for f in a.folds:
            print(train_stack_fold(meta, f, cfg, paths, a.families, tag=a.tag, map_drop=a.map_drop), flush=True)
    else:
        tests = list_test(paths.data_root)[:a.limit]
        predict_stack_test(paths.weights, a.test_maps, tests, tag=a.tag, tta=a.tta)


if __name__ == "__main__":
    main()
