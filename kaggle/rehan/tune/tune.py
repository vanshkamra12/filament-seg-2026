"""Kaggle CPU session (no GPU quota): post-processing grid, family blend, PQ rescorer and
report figures, all from the training kernels' out-of-fold maps.

Output in /kaggle/working: weights/postprocess.json, weights/rescorer.pkl, weights/cv_report.json,
ablation.json (single families vs the blend), report/figures/*, report/numbers.tex.
The key numbers are also printed to the log.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ENCODERS = ["efficientnet-b3", "resnet34"]
TUNE_IMAGES = 300
RERANK = 6

T0 = time.time()
W = Path("/kaggle/working")
CODE, WORK, WEIGHTS = W / "code", W / "work", W / "weights"


def log(msg):
    print(f"[{(time.time() - T0) / 3600:5.2f} h] {msg}", flush=True)


def sh(cmd):
    log(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def find_code() -> Path:
    hits = [h for h in glob.glob("/kaggle/input/**/scripts/run_pipeline.py", recursive=True)
            if "filament-seg-code" in h]
    if hits:
        return Path(hits[0]).parents[1]
    root = Path(glob.glob("/kaggle/input/**/filament-seg-code", recursive=True)[0])
    tmp = Path("/tmp/code_unzipped")
    shutil.copytree(root, tmp, dirs_exist_ok=True)
    for z in tmp.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(tmp / z.stem)
        z.unlink()
    return tmp


def gather(encoders):
    """Out-of-fold maps (and the fold split) of each family from the training kernels."""
    for enc in encoders:
        oof = glob.glob(f"/kaggle/input/**/work/oof/{enc}", recursive=True)
        assert oof, f"no OOF maps for {enc}"
        shutil.copytree(oof[0], WORK / "oof" / enc, dirs_exist_ok=True)
        log(f"{enc}: {len(os.listdir(WORK / 'oof' / enc))} OOF maps")
    shutil.copy(glob.glob("/kaggle/input/**/work/train_meta.pkl", recursive=True)[0], WORK / "train_meta.pkl")


def main():
    global ENCODERS
    sh(f"{sys.executable} -m pip install -q segmentation-models-pytorch pycocotools")
    shutil.copytree(find_code(), CODE, dirs_exist_ok=True, ignore=shutil.ignore_patterns("work", "weights", ".git"))
    data_root = Path(glob.glob("/kaggle/input/**/*Annotations*train*.json", recursive=True)[0]).parents[1]
    grid = json.loads((CODE / "kaggle/rehan/tune/grid.json").read_text())
    ENCODERS = grid.pop("encoders", ENCODERS)
    gather(ENCODERS)
    sys.path.insert(0, str(CODE / "src"))
    from filament import pipeline as P
    from filament.config import Paths, PostConfig

    # disks only (any cache size gives the same full-resolution circle); 256 px is quick
    paths = Paths(data_root=data_root, work=WORK, weights=WEIGHTS)
    meta = P.prepare(paths, 256)
    blends = grid.pop("blends")

    # 0. the original configuration, for the ablation
    abl = {}
    for name, tags, pc in [("default settings, equal blend", ENCODERS, PostConfig())]:
        _, info = P.fit_rescorer(meta, paths, tags, pc, workers=4)
        abl[name] = {"cv_pq": info["cv_pq"], "keep_all_pq": info["keep_all_pq"], "exact": info["exact_cv"]}
        log(f"ablation {name}: {abl[name]}")

    # 1. wide grid x blends on a sample, top settings re-ranked by rescorer CV on all images
    pc, results = P.tune_postprocess(meta, paths, ENCODERS, grid=grid, n_images=TUNE_IMAGES,
                                     blends=blends, rerank=RERANK, workers=4, log=log)
    pc.tau = 0.22
    log(f"selected: {pc.to_dict()}")

    # 2. final rescorer + CV report with the selected settings
    r, info = P.fit_rescorer(meta, paths, ENCODERS, pc, workers=4)
    r.save(WEIGHTS / "rescorer.pkl")
    P.save_json(pc.to_dict(), WEIGHTS / "postprocess.json")
    P.save_json({k: v for k, v in info.items() if k != "oof_pred"}, WEIGHTS / "cv_report.json")
    abl["tuned settings + blend"] = {"cv_pq": info["cv_pq"], "keep_all_pq": info["keep_all_pq"],
                                     "exact": info["exact_cv"]}

    # 3. each family alone with the same settings
    for enc in ENCODERS:
        single = PostConfig(**{**pc.to_dict(), "family_weights": None})
        _, inf = P.fit_rescorer(meta, paths, [enc], single, workers=4)
        abl[f"{enc} alone"] = {"cv_pq": inf["cv_pq"], "keep_all_pq": inf["keep_all_pq"], "exact": inf["exact_cv"]}
        log(f"ablation {enc} alone: {abl[f'{enc} alone']}")
    (W / "ablation.json").write_text(json.dumps(abl, indent=2))

    # 4. report figures from the same OOF predictions
    sh(" ".join([sys.executable, str(CODE / "scripts/report_figures.py"), "--data", str(data_root),
                 "--work", str(WORK), "--weights", str(WEIGHTS), "--encoders", *ENCODERS,
                 "--img-size", "256", "--out", str(W / "report/figures")]))
    shutil.rmtree(WORK / "cache", ignore_errors=True)
    log("RESULT postprocess " + json.dumps(pc.to_dict()))
    log("RESULT cv " + json.dumps({k: info[k] for k in ("cv_pq", "keep_all_pq", "oracle_pq", "tau")}))
    log("RESULT exact " + json.dumps(info["exact_cv"]))
    log("RESULT ablation " + json.dumps(abl))


if __name__ == "__main__":
    main()
