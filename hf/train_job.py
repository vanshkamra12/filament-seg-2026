"""Hugging Face Jobs: train one model family (any encoder / resolution / seed / folds) on a rented GPU,
with exactly the Kaggle protocol (same code, same week-grouped folds), and upload the result.

Launched from the Claude session (needs HF_TOKEN with write access and the Kaggle token):

  hf jobs run --flavor a100-large --secrets HF_TOKEN --secrets KAGGLE_API_TOKEN \
      pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime \
      bash -c "pip install -q huggingface_hub && python -c \"from huggingface_hub import hf_hub_download as d; \
      exec(open(d('<user>/filament-seg-code', 'hf/train_job.py', repo_type='dataset')).read())\" \
      --encoder tu-convnext_tiny --tag tu-convnext_tiny-1536 --img 1536 --crop 1024"

Inside the job: the code comes from the private dataset repo <user>/filament-seg-code (a copy of
this repository without weights), the competition data from Kaggle, and the output (weights/<tag>/,
work/oof/<tag>/, logs, summary) goes to the private model repo <user>/filament-runs under <tag>/.
Folds run one after another on the single GPU (an A100 is ~3-4x a T4).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 3600:5.2f} h] {msg}", flush=True)


def sh(cmd, **kw):
    log(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-repo", default=None, help="<user>/filament-seg-code (dataset repo)")
    ap.add_argument("--out-repo", default=None, help="<user>/filament-runs (model repo)")
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--img", type=int, default=1024)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    user = api.whoami()["name"]
    code_repo = a.code_repo or f"{user}/filament-seg-code"
    out_repo = a.out_repo or f"{user}/filament-runs"
    root = Path("/tmp/job")
    code = Path(snapshot_download(code_repo, repo_type="dataset", local_dir=root / "code"))
    sh(f"{sys.executable} -m pip install -q segmentation-models-pytorch timm pycocotools opencv-python-headless "
       f"scikit-learn scipy kaggle")
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    sh(f"kaggle competitions download filament-segmentation-2026 -p {data} -q && "
       f"cd {data} && python -m zipfile -e filament-segmentation-2026.zip raw && rm filament-segmentation-2026.zip")
    data_root = next((data / "raw").rglob("*Annotations*train*.json")).parents[1]

    work, weights = root / "work", root / "weights"
    work.mkdir(exist_ok=True)
    # prepare rebuilds the same week-grouped folds as every Kaggle run (deterministic, seed 42)
    pipe = [sys.executable, "-u", str(code / "scripts/run_pipeline.py"), "--data", str(data_root),
            "--work", str(work), "--weights", str(weights)]
    sh(" ".join(pipe + ["--stages", "prepare", "--img-size", str(a.img)]))
    log_path = root / f"{a.tag}.log"
    cmd = pipe + ["--stages", "train", "--encoders", a.encoder, "--tag", a.tag, "--seed", str(a.seed),
                  "--img-size", str(a.img), "--crop", str(a.crop), "--lr", str(a.lr), "--bs", str(a.bs),
                  "--epochs", str(a.epochs), "--workers", str(a.workers), "--folds", *map(str, a.folds)]
    with open(log_path, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(log_path.read_text()[-4000:], flush=True)

    summary = {"tag": a.tag, "encoder": a.encoder, "seed": a.seed, "img": a.img, "crop": a.crop, "lr": a.lr,
               "bs": a.bs, "epochs": a.epochs, "folds": a.folds, "return_code": p.returncode,
               "checkpoints": sorted(x.name for x in (weights / a.tag).glob("fold*.pt")),
               "oof_maps": len(list((work / "oof" / a.tag).glob("*.npy"))),
               "hours": round((time.time() - T0) / 3600, 2)}
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"summary {summary}")
    api.create_repo(out_repo, repo_type="model", private=True, exist_ok=True)
    for local, remote in [(weights / a.tag, f"{a.tag}/weights"), (work / "oof" / a.tag, f"{a.tag}/oof")]:
        if local.exists():
            api.upload_folder(folder_path=str(local), path_in_repo=remote, repo_id=out_repo)
    for f in (log_path, root / "summary.json"):
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{a.tag}/{f.name}", repo_id=out_repo)
    if p.returncode:
        raise SystemExit(f"training failed ({p.returncode}), log uploaded")


if __name__ == "__main__":
    main()
