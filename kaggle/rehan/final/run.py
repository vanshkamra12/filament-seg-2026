"""Kaggle CPU session (no GPU quota): tune post-processing + family blend (first-stage families
and the second-stage "stack") on out-of-fold PQ, fit the rescorer, and write submission.csv from
the saved test maps. Settings come from code/kaggle/rehan/final/grid.json.

Output: submission.csv, weights/{postprocess.json, rescorer.pkl, cv_report.json}, ablation.json.
Key numbers are printed as RESULT lines.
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

TUNE_IMAGES, RERANK = 300, 6
T0 = time.time()
W = Path("/kaggle/working")
CODE, WORK, WEIGHTS = W / "code", Path("/tmp/work"), W / "weights"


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
    sh(f"{sys.executable} -m pip install -q segmentation-models-pytorch pycocotools")
    shutil.copytree(find_code(), CODE, dirs_exist_ok=True, ignore=shutil.ignore_patterns("work", "weights", ".git"))
    data_root = Path(glob.glob("/kaggle/input/**/*Annotations*train*.json", recursive=True)[0]).parents[1]
    grid = json.loads((CODE / "kaggle/rehan/final/grid.json").read_text())
    families = grid.pop("encoders")
    blends = grid.pop("blends")
    reference = grid.pop("reference", None)  # blend whose CV is reported for comparison
    tm = Path("/tmp/test_maps")
    for enc in families:
        oof = glob.glob(f"/kaggle/input/**/work/oof/{enc}", recursive=True)
        tst = glob.glob(f"/kaggle/input/**/test_maps/{enc}", recursive=True)
        assert oof and tst, f"{enc}: oof {oof} test {tst}"
        shutil.copytree(oof[0], WORK / "oof" / enc, dirs_exist_ok=True)
        shutil.copytree(tst[0], tm / enc, dirs_exist_ok=True)
        log(f"{enc}: {len(os.listdir(WORK / 'oof' / enc))} OOF maps, {len(os.listdir(tm / enc))} test maps")
    shutil.copy(glob.glob("/kaggle/input/**/work/train_meta.pkl", recursive=True)[0], WORK / "train_meta.pkl")
    sys.path.insert(0, str(CODE / "src"))
    from filament import pipeline as P
    from filament.config import Paths, PostConfig
    from filament.data import list_test
    from filament.rle import validate_submission

    paths = Paths(data_root=data_root, work=WORK, weights=WEIGHTS)
    meta = P.prepare(paths, 256)
    abl = {}
    if reference:
        pc_ref = PostConfig(**reference)
        _, info = P.fit_rescorer(meta, paths, families, pc_ref, workers=4)
        abl["reference"] = {"settings": reference, "cv_pq": info["cv_pq"], "exact": info["exact_cv"]}
        log("RESULT reference " + json.dumps(abl["reference"]))

    pc, results = P.tune_postprocess(meta, paths, families, grid=grid, n_images=TUNE_IMAGES,
                                     blends=blends, rerank=RERANK, workers=4, log=log)
    r, info = P.fit_rescorer(meta, paths, families, pc, workers=4)
    r.save(WEIGHTS / "rescorer.pkl")
    P.save_json(pc.to_dict(), WEIGHTS / "postprocess.json")
    P.save_json({k: v for k, v in info.items() if k != "oof_pred"}, WEIGHTS / "cv_report.json")
    abl["selected"] = {"settings": pc.to_dict(), "cv_pq": info["cv_pq"], "exact": info["exact_cv"]}
    abl["rerank"] = [(q, p.to_dict()) for q, p in results[:RERANK]]
    (W / "ablation.json").write_text(json.dumps(abl, indent=2))
    log("RESULT selected " + json.dumps(abl["selected"]))

    out = W / "submission.csv"
    used = [f for f, w in (pc.family_weights or {f: 1 for f in families}).items() if w > 0]
    P.predict_from_maps(paths, used, pc, r, tm, out, log=log)
    log("RESULT submission " + json.dumps(validate_submission(out, [s for s, _ in list_test(data_root)]), default=str))


if __name__ == "__main__":
    main()
