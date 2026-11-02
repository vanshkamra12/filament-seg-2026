"""Command-line version of the notebook. Runs any subset of the stages.

  # full run on a Kaggle GPU notebook (train both families, all folds)
  python scripts/run_pipeline.py --stages prepare train tune rescore predict

  # train only some folds of one family (split work across Kaggle sessions)
  python scripts/run_pipeline.py --stages prepare train --encoders resnet34 --folds 0 1

  # quick end-to-end check on synthetic data (CPU, ~2 minutes)
  python scripts/make_synthetic.py --out work/synthetic
  python scripts/run_pipeline.py --smoke --data work/synthetic --work work/smoke --weights work/smoke/weights
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from filament.config import Paths, PostConfig, TrainConfig, find_data_root  # noqa: E402
from filament import pipeline as P  # noqa: E402
from filament.rescorer import Rescorer  # noqa: E402
from filament.rle import validate_submission  # noqa: E402
from filament.data import list_test  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["prepare", "train", "tune", "rescore", "predict"])
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--weights", type=Path, default=Path("weights"))
    ap.add_argument("--encoders", nargs="+", default=["efficientnet-b3", "resnet34"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--img-size", type=int, default=1024)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tune-images", type=int, default=150)
    ap.add_argument("--grid", type=Path, default=None,
                    help='JSON {"t_low": [...], ..., "blends": [{"efficientnet-b3": 0.5, ...}, ...]}')
    ap.add_argument("--rerank", type=int, default=0, help="re-score the top N settings by rescorer CV PQ")
    ap.add_argument("--cpu-workers", type=int, default=None, help="processes for tuning / candidate tables")
    ap.add_argument("--out", type=Path, default=Path("submission.csv"))
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-hours", type=float, default=None, help="time budget per fold (training stops early)")
    ap.add_argument("--neighbors", type=Path, default=None,
                    help="folder with gong/*.jpg + manifest.json (label transfer, training only)")
    ap.add_argument("--neighbor-frac", type=float, default=0.5)
    ap.add_argument("--no-pretrained", action="store_true", help="random encoder init (offline)")
    ap.add_argument("--smoke", action="store_true", help="tiny settings for a CPU check")
    ap.add_argument("--tag", default=None, help="weights/OOF folder name (default: the encoder)")
    ap.add_argument("--init-dir", default=None, help="fine-tune from <dir>/fold<k>.pt")
    ap.add_argument("--lovasz", type=float, default=0.0, help="weight of the Lovasz hinge term")
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.smoke:
        a.encoders, a.epochs, a.steps, a.bs = ["resnet18"], 2, 4, 2
        a.img_size, a.crop, a.tta, a.workers, a.tune_images = 256, 192, 1, 0, 8
    paths = Paths(data_root=a.data or find_data_root(), work=a.work, weights=a.weights)
    n_folds = 2 if a.smoke else a.n_folds
    if a.smoke:
        a.folds, a.no_pretrained = [0, 1], True

    meta = P.prepare(paths, a.img_size, n_folds=n_folds, neighbor_dir=a.neighbors)

    if "train" in a.stages:
        for enc in a.encoders:
            cfg = TrainConfig(encoder=enc, encoder_weights=None if a.no_pretrained else "imagenet",
                              img_size=a.img_size, crop=a.crop, batch_size=a.bs, epochs=a.epochs,
                              steps_per_epoch=a.steps, lr=a.lr, tta=a.tta, num_workers=a.workers,
                              val_every=a.val_every or (1 if a.smoke else min(2, a.epochs)), max_hours=a.fold_hours,
                              neighbor_frac=a.neighbor_frac if a.neighbors else 0.0,
                              lovasz_weight=a.lovasz, init_dir=a.init_dir, seed=a.seed)
            for f in a.folds:
                print(P.train_fold(meta, f, cfg, paths, tag=a.tag))

    pc_file = paths.weights / "postprocess.json"
    if "tune" in a.stages:
        grid = json.loads(a.grid.read_text()) if a.grid else None
        if a.smoke:
            grid = {"t_low": [0.3], "t_high": [0.5], "join_px": [0, 8], "t_core": [0.4], "min_area": [30]}
        blends = grid.pop("blends", None) if grid else None
        pc, results = P.tune_postprocess(meta, paths, a.encoders, grid=grid, n_images=a.tune_images,
                                         blends=blends, rerank=a.rerank, workers=a.cpu_workers)
        print("best post-processing:", pc.to_dict(), f"score {results[0][0]:.4f}")
        P.save_json(pc.to_dict(), pc_file)

    if "rescore" in a.stages:
        pc = PostConfig(**json.loads(pc_file.read_text())) if pc_file.exists() else PostConfig()
        r, info = P.fit_rescorer(meta, paths, a.encoders, pc, workers=a.cpu_workers)
        r.save(paths.weights / "rescorer.pkl")
        P.save_json(pc.to_dict(), pc_file)
        P.save_json({k: v for k, v in info.items() if k != "oof_pred"}, paths.weights / "cv_report.json")
        print(f"rescorer: tau {info['tau']:.2f}  CV PQ {info['cv_pq']:.4f}  "
              f"(keep-all {info['keep_all_pq']:.4f}, oracle {info['oracle_pq']:.4f})  exact {info['exact_cv']}")

    if "predict" in a.stages:
        pc = PostConfig(**json.loads(pc_file.read_text()))
        r = Rescorer.load(paths.weights / "rescorer.pkl")
        P.predict_test(paths, a.encoders, pc, r, a.out, tta=a.tta)
        print(validate_submission(a.out, [s for s, _ in list_test(paths.data_root)]))


if __name__ == "__main__":
    main()
