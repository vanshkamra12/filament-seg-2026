"""Kaggle GPU (T4 x2): second-stage U-Net (image planes + the 5 first-stage OOF maps), 5 folds
(0-2 on GPU 0, 3-4 on GPU 1), then its test maps from the filament-test-maps output.

Output: weights/stack/fold*.pt, work/oof/stack/*.npy (707), test_maps/stack/*.npy (180), logs/.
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

FAMILIES = ["efficientnet-b3", "resnet34", "tu-convnext_tiny", "mit_b2", "resnext50_32x4d"]
ENCODER, LR, EPOCHS, FOLD_HOURS = "resnet34", 3e-4, 14, 1.15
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
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    for enc in FAMILIES:
        oof = glob.glob(f"/kaggle/input/**/work/oof/{enc}", recursive=True)
        assert oof, enc
        shutil.copytree(oof[0], Path("/tmp/oof") / enc, dirs_exist_ok=True)
        log(f"{enc}: {len(os.listdir(Path('/tmp/oof') / enc))} OOF maps")
    shutil.copy(glob.glob("/kaggle/input/**/work/train_meta.pkl", recursive=True)[0], WORK / "train_meta.pkl")
    # the inputs stay out of the saved output: cache and first-stage OOF maps live in /tmp
    Path("/tmp/filament_cache").mkdir(exist_ok=True)
    os.symlink("/tmp/filament_cache", WORK / "cache")
    (WORK / "oof").mkdir(exist_ok=True)
    for enc in FAMILIES:
        os.symlink(Path("/tmp/oof") / enc, WORK / "oof" / enc)

    base = [sys.executable, "-u", str(CODE / "scripts/stack.py")]
    common = ["--data", str(data_root), "--work", str(WORK), "--weights", str(WEIGHTS)]
    sh(" ".join([sys.executable, "-u", str(CODE / "scripts/run_pipeline.py"), "--stages", "prepare"] + common))
    sh(f"{sys.executable} -c \"import segmentation_models_pytorch as smp; smp.Unet('{ENCODER}', encoder_weights='imagenet')\"")

    procs = {}
    for gpu, folds in GPU_FOLDS.items():
        cmd = base + ["train"] + common + ["--families", *FAMILIES, "--encoder", ENCODER, "--lr", str(LR),
                                           "--epochs", str(EPOCHS), "--fold-hours", str(FOLD_HOURS),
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

    # test maps: first-stage maps from the filament-test-maps kernel, stack written next to them
    tm = Path(glob.glob("/kaggle/input/**/test_maps/efficientnet-b3", recursive=True)[0]).parent
    shutil.copytree(tm, "/tmp/test_maps", dirs_exist_ok=True)
    sh(" ".join(base + ["predict"] + common + ["--test-maps", "/tmp/test_maps"]))
    shutil.copytree("/tmp/test_maps/stack", W / "test_maps" / "stack", dirs_exist_ok=True)

    (WORK / "cache").unlink()
    for enc in FAMILIES:
        (WORK / "oof" / enc).unlink()
    summary = {"return_codes": codes, "checkpoints": sorted(map(str, (WEIGHTS / "stack").glob("*.pt"))),
               "oof_maps": len(list((WORK / "oof" / "stack").glob("*.npy"))),
               "test_maps": len(list((W / "test_maps" / "stack").glob("*.npy"))),
               "hours": round((time.time() - T0) / 3600, 2)}
    (W / "stack_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"summary {summary}")
    if any(codes.values()):
        raise SystemExit("training failed, see logs/")


if __name__ == "__main__":
    main()
