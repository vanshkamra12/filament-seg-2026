"""Kaggle GPU session: post-processing, PQ rescorer and test prediction for a trained ensemble.

Inputs: the code dataset, the outputs of the training kernels (weights/<encoder>/fold*.pt and
work/oof/<encoder>/*.npy) and of the CPU tune kernel (weights/postprocess.json, chosen on
out-of-fold PQ). The rescorer is refitted here so its pickle matches this environment. Output in /kaggle/working: submission.csv, weights/ (checkpoints, postprocess.json,
rescorer.pkl, cv_report.json) and work/oof/.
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
TTA = 8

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


def main():
    sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv")
    sh(f"{sys.executable} -m pip install -q segmentation-models-pytorch pycocotools")
    shutil.copytree(find_code(), CODE, dirs_exist_ok=True, ignore=shutil.ignore_patterns("work", "weights", ".git"))
    data_root = Path(glob.glob("/kaggle/input/**/*Annotations*train*.json", recursive=True)[0]).parents[1]
    # the families are the ones the tune kernel blended
    pp = [h for h in glob.glob("/kaggle/input/**/weights/postprocess.json", recursive=True) if "filament-tune" in h]
    weights = json.loads(Path(pp[0]).read_text()).get("family_weights")
    encoders = [e for e, w in weights.items() if w > 0] if weights else ENCODERS

    # gather each family's checkpoints and out-of-fold maps from the training kernels' output
    for enc in encoders:
        ck = sorted(glob.glob(f"/kaggle/input/**/weights/{enc}/fold*.pt", recursive=True))
        oof = glob.glob(f"/kaggle/input/**/work/oof/{enc}", recursive=True)
        assert len(ck) == 5 and oof, f"{enc}: {len(ck)} checkpoints, oof {oof}"
        shutil.copytree(Path(ck[0]).parent, WEIGHTS / enc, dirs_exist_ok=True)
        shutil.copytree(oof[0], WORK / "oof" / enc, dirs_exist_ok=True)
        log(f"{enc}: {len(ck)} checkpoints, {len(os.listdir(WORK / 'oof' / enc))} OOF maps")
    meta = glob.glob("/kaggle/input/**/work/train_meta.pkl", recursive=True)
    shutil.copy(meta[0], WORK / "train_meta.pkl")  # same folds as training
    shutil.copy(pp[0], WEIGHTS / "postprocess.json")
    log(f"post-processing: {(WEIGHTS / 'postprocess.json').read_text()}")

    Path("/tmp/filament_cache").mkdir(exist_ok=True)
    if not (WORK / "cache").exists():
        os.symlink("/tmp/filament_cache", WORK / "cache")

    sh(" ".join([sys.executable, "-u", str(CODE / "scripts/run_pipeline.py"),
                 "--stages", "prepare", "rescore", "predict", "--encoders", *encoders,
                 "--data", str(data_root), "--work", str(WORK), "--weights", str(WEIGHTS),
                 "--img-size", "256", "--tta", str(TTA), "--cpu-workers", "4",
                 "--out", str(W / "submission.csv")]))
    (WORK / "cache").unlink()
    report = json.loads((WEIGHTS / "cv_report.json").read_text())
    log("RESULT cv " + json.dumps({k: report[k] for k in ("cv_pq", "keep_all_pq", "tau", "exact_cv")}))
    sh(f"cd {CODE} && {sys.executable} scripts/freeze_requirements.py && cp requirements.txt {W}/requirements.txt")


if __name__ == "__main__":
    main()
