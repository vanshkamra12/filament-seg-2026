"""Kaggle GPU (T4 x2): per-family test probability maps (1024 px, 5-fold average, TTA 8) for
every first-stage family, saved as float16 .npy in /kaggle/working/test_maps/<family>/.
Families are split over the two GPUs. Inputs: code dataset, the 3-family dataset, the two
training kernels of this account."""
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

FAMILIES = {0: ["efficientnet-b3", "tu-convnext_tiny", "resnext50_32x4d"], 1: ["mit_b2", "resnet34"]}
TTA = 8
T0 = time.time()
W = Path("/kaggle/working")
CODE, WEIGHTS = W / "code", Path("/tmp/weights")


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
    for enc in sum(FAMILIES.values(), []):
        ck = sorted(glob.glob(f"/kaggle/input/**/weights/{enc}/fold*.pt", recursive=True))
        assert len(ck) == 5, f"{enc}: {ck}"
        shutil.copytree(Path(ck[0]).parent, WEIGHTS / enc, dirs_exist_ok=True)
    procs = []
    for gpu, fams in FAMILIES.items():
        cmd = [sys.executable, "-u", str(CODE / "scripts/stack.py"), "test-maps", "--data", str(data_root),
               "--weights", str(WEIGHTS), "--work", "/tmp/work", "--encoders", *fams, "--tta", str(TTA),
               "--out", str(W / "test_maps")]
        log(f"GPU {gpu}: {fams}")
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}))
    codes = [p.wait() for p in procs]
    for f in sum(FAMILIES.values(), []):
        log(f"{f}: {len(list((W / 'test_maps' / f).glob('*.npy')))} maps")
    if any(codes):
        raise SystemExit(f"failed: {codes}")


if __name__ == "__main__":
    main()
