"""Kaggle GPU (T4 x2): fine-tune the 5 convnext_tiny fold models with BCE + Dice + Lovasz hinge
(IoU surrogate), low lr, a few epochs; the starting checkpoint is kept unless validation PQ
improves. Then OOF maps and test maps of the fine-tuned family.

Output: weights/<TAG>/fold*.pt, work/oof/<TAG>/*.npy, test_maps/<TAG>/*.npy, logs/.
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

ENCODER, TAG = "tu-convnext_tiny", "tu-convnext_tiny-lov"
EPOCHS, LR, LOVASZ, FOLD_HOURS, BS = 6, 5e-5, 0.5, 0.42, 8
GPU_FOLDS = {0: [0, 1, 2], 1: [3, 4]}
T0 = time.time()
W = Path("/kaggle/working")
CODE, WORK, WEIGHTS, LOGS = W / "code", W / "work", W / "weights", W / "logs"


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
    ck = sorted(glob.glob(f"/kaggle/input/**/weights/{ENCODER}/fold*.pt", recursive=True))
    assert len(ck) == 5, ck
    init = Path("/tmp/init") / ENCODER
    shutil.copytree(Path(ck[0]).parent, init, dirs_exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    shutil.copy(glob.glob("/kaggle/input/**/work/train_meta.pkl", recursive=True)[0], WORK / "train_meta.pkl")
    Path("/tmp/filament_cache").mkdir(exist_ok=True)
    os.symlink("/tmp/filament_cache", WORK / "cache")
    pipe = [sys.executable, "-u", str(CODE / "scripts/run_pipeline.py"), "--data", str(data_root),
            "--work", str(WORK), "--weights", str(WEIGHTS)]
    sh(" ".join(pipe + ["--stages", "prepare"]))

    procs = {}
    for gpu, folds in GPU_FOLDS.items():
        cmd = pipe + ["--stages", "train", "--encoders", ENCODER, "--tag", TAG, "--init-dir", str(init),
                      "--lovasz", str(LOVASZ), "--lr", str(LR), "--epochs", str(EPOCHS), "--val-every", "1",
                      "--bs", str(BS), "--workers", "3", "--fold-hours", str(FOLD_HOURS),
                      "--folds", *map(str, folds)]
        f = open(LOGS / f"gpu{gpu}.log", "w")
        procs[gpu] = (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                       env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}), f)
        log(f"GPU {gpu}: folds {folds}")
    seen = {g: 0 for g in procs}
    while True:
        for g in procs:
            lines = (LOGS / f"gpu{g}.log").read_text(errors="replace").splitlines()
            for line in lines[seen[g]:]:
                if "Warning" not in line and line.strip():
                    log(f"gpu{g} | {line}")
            seen[g] = len(lines)
        if all(p.poll() is not None for p, _ in procs.values()):
            break
        time.sleep(60)
    codes = {g: p.returncode for g, (p, _) in procs.items()}
    log(f"training return codes {codes}")
    sh(" ".join([sys.executable, "-u", str(CODE / "scripts/stack.py"), "test-maps", "--data", str(data_root),
                 "--work", str(WORK), "--weights", str(WEIGHTS), "--encoders", TAG, "--out", str(W / "test_maps")]))
    (WORK / "cache").unlink()
    summary = {"return_codes": codes, "checkpoints": sorted(p.name for p in (WEIGHTS / TAG).glob("*.pt")),
               "oof_maps": len(list((WORK / "oof" / TAG).glob("*.npy"))),
               "test_maps": len(list((W / "test_maps" / TAG).glob("*.npy"))),
               "hours": round((time.time() - T0) / 3600, 2)}
    (W / "finetune_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"summary {summary}")
    if any(codes.values()):
        raise SystemExit("fine-tuning failed, see logs/")


if __name__ == "__main__":
    main()
