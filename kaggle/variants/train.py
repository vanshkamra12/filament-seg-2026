"""Kaggle GPU (T4 x2) training session for one encoder family, all 5 folds.

Folds 0-2 train on GPU 0 and folds 3-4 on GPU 1 in parallel. Epochs are sized from a short
benchmark so the whole session ends well inside Kaggle's 12 h limit, and every fold also has a
hard time budget (training stops early, the best checkpoint is kept).

Variant template (kaggle/variants/): any encoder, resolution, seed and fold subset; the output
folder is TAG. Output left in /kaggle/working: weights/<TAG>/fold*.pt, work/oof/<TAG>/*.npy,
logs/, train_summary.json.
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

ENCODER = "tu-convnext_tiny"
TAG = "tu-convnext_tiny-1536"
SEED = 42
IMG, CROP = 1536, 1024
SESSION_HOURS = 8.0           # everything (setup + training + OOF) must end before this
MIN_EPOCHS, MAX_EPOCHS = 6, 30
LR = 2e-4
SAMPLES_PER_EPOCH = 300 * 8   # README setting: 300 steps of batch 8
GPU_FOLDS = {0: [0], 1: [3]}  # pilot: the two folds used for E12
NEIGHBORS = False             # label transfer: use the filament-gong-fetch output for training
WORKERS = 3                   # per training process (the T4 x2 machine has 4 CPUs)

T0 = time.time()
W = Path("/kaggle/working")
CODE, WORK, WEIGHTS, LOGS = W / "code", W / "work", W / "weights", W / "logs"


def log(msg):
    print(f"[{(time.time() - T0) / 3600:5.2f} h] {msg}", flush=True)


def sh(cmd, **kw):
    log(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True, **kw)


def find_code() -> Path:
    hits = glob.glob("/kaggle/input/**/scripts/run_pipeline.py", recursive=True)
    if hits:
        return Path(hits[0]).parents[1]
    # dataset uploaded with zipped sub-folders: unpack them next to the top-level files
    root = Path(glob.glob("/kaggle/input/**/filament-seg-code", recursive=True)[0])
    tmp = Path("/tmp/code_unzipped")
    shutil.copytree(root, tmp, dirs_exist_ok=True)
    for z in tmp.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(tmp / z.stem)
        z.unlink()
    return tmp


def run_bench(bs: int) -> list:
    procs = []
    for gpu in GPU_FOLDS:
        out = WORK / f"bench_bs{bs}_gpu{gpu}.json"
        cmd = [sys.executable, "-u", str(CODE / "scripts/bench_train.py"), "--encoder", ENCODER,
               "--bs", str(bs), "--workers", str(WORKERS), "--work", str(WORK), "--out", str(out),
               "--img-size", str(IMG), "--crop", str(CROP)]
        procs.append((subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}), out))
    res = []
    for p, out in procs:
        p.wait()
        res.append(json.loads(out.read_text()) if out.exists() else {"ok": False, "error": f"exit {p.returncode}"})
    log(f"benchmark bs={bs}: {res}")
    return res


def main():
    # 1. dependencies and code
    sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv")
    sh(f"{sys.executable} -m pip install -q segmentation-models-pytorch pycocotools")
    src = find_code()
    shutil.copytree(src, CODE, dirs_exist_ok=True, ignore=shutil.ignore_patterns("work", "weights", ".git"))
    data_root = Path(glob.glob("/kaggle/input/**/*Annotations*train*.json", recursive=True)[0]).parents[1]
    log(f"code {src} -> {CODE}, data {data_root}")

    # the preprocessed cache (~6 GB) stays out of the saved output
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    Path("/tmp/filament_cache").mkdir(exist_ok=True)
    if not (WORK / "cache").exists():
        os.symlink("/tmp/filament_cache", WORK / "cache")

    # 2. prepare once (annotations, folds, 1024 px cache), fetch ImageNet weights once
    pipe = [sys.executable, "-u", str(CODE / "scripts/run_pipeline.py"), "--data", str(data_root),
            "--work", str(WORK), "--weights", str(WEIGHTS)]
    if NEIGHBORS:
        nb = Path(glob.glob("/kaggle/input/**/manifest.json", recursive=True)[0]).parent
        pipe += ["--neighbors", str(nb)]
        log(f"neighbour frames from {nb}")
    sh(" ".join(pipe + ["--stages", "prepare", "--img-size", str(IMG)]))
    sh(f"{sys.executable} -c \"import sys; sys.path.insert(0, '{CODE / 'src'}'); "
       f"from filament.model import build_model; build_model('{ENCODER}', 'imagenet')\"")

    # 3. size the run: largest batch that fits, epochs that fit the time left
    for bs in (8, 6, 4):
        bench = run_bench(bs)
        if all(b.get("ok") for b in bench):
            break
    else:
        raise SystemExit("benchmark failed for every batch size")
    s_step = max(b["s_per_step"] for b in bench)
    s_val = max(b["s_per_val_image"] for b in bench)
    steps = SAMPLES_PER_EPOCH // bs
    n_val = 145  # images in the largest validation fold
    folds_per_gpu = max(len(f) for f in GPU_FOLDS.values())
    fold_hours = ((SESSION_HOURS * 3600 - (time.time() - T0)) / folds_per_gpu) / 3600 - 0.2  # OOF + margin
    per_epoch = 1.1 * steps * s_step + 0.5 * n_val * s_val  # validation every 2nd epoch
    epochs = int(max(MIN_EPOCHS, min(MAX_EPOCHS, fold_hours * 3600 // per_epoch)))
    plan = {"encoder": ENCODER, "bs": bs, "steps": steps, "epochs": epochs, "fold_hours": round(fold_hours, 2),
            "s_per_step": s_step, "s_per_val_image": s_val, "est_fold_hours": round(epochs * per_epoch / 3600, 2)}
    log(f"plan: {plan}")

    # 4. train both halves of the folds in parallel, one GPU each
    procs = {}
    for gpu, folds in GPU_FOLDS.items():
        cmd = pipe + ["--stages", "train", "--encoders", ENCODER, "--folds", *map(str, folds),
                      "--epochs", str(epochs), "--steps", str(steps), "--bs", str(bs),
                      "--workers", str(WORKERS), "--lr", str(LR), "--fold-hours", f"{fold_hours:.3f}",
                      "--img-size", str(IMG), "--crop", str(CROP), "--tag", TAG, "--seed", str(SEED)]
        f = open(LOGS / f"gpu{gpu}.log", "w")
        procs[gpu] = (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                       env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}), f)
        log(f"GPU {gpu}: folds {folds} -> logs/gpu{gpu}.log")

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
        time.sleep(120)

    # 5. summary; the cache symlink is removed so it is not part of the output
    codes = {g: p.returncode for g, (p, _) in procs.items()}
    (WORK / "cache").unlink()
    cks = sorted(str(p.relative_to(W)) for p in (WEIGHTS / TAG).glob("fold*.pt"))
    n_oof = len(list((WORK / "oof" / TAG).glob("*.npy")))
    summary = {**plan, "tag": TAG, "seed": SEED, "img": IMG, "crop": CROP, "return_codes": codes, "checkpoints": cks, "oof_maps": n_oof,
               "hours": round((time.time() - T0) / 3600, 2)}
    (W / "train_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"summary: {summary}")
    if any(codes.values()) or len(cks) != sum(map(len, GPU_FOLDS.values())):
        raise SystemExit("training incomplete, see logs/")


if __name__ == "__main__":
    main()
