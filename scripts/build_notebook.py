"""Generates notebooks/pipeline.ipynb (the single notebook the rules ask for)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# Solar filament instance segmentation — full pipeline

Solar Filament Segmentation Challenge 2026 (IEEE BigData Cup). This notebook runs the whole
method; all logic lives in `src/filament/` and is only *called* here.

**Pipeline**
1. **Preprocessing** — fit the solar disk, divide by the radial brightness profile (limb
   darkening), build 3 input planes (contrast, intensity, radius).
2. **Targets** — soft masks: the fraction of annotators who marked each pixel.
3. **Models** — U-Net (scSE decoder) with EfficientNet-B3, ResNet34, ConvNeXt-Tiny and MiT-B2
   (SegFormer) encoders, 5 week-grouped folds each, 1024 px images, 768 px crops, BCE + Dice.
4. **Inference** — 8-view dihedral TTA, folds averaged, the four families blended with weights
   tuned on out-of-fold PQ.
5. **Instances** — hysteresis candidates; fragments closer than `join_px` are one filament.
6. **PQ rescorer** — a gradient-boosted regressor predicts each candidate's expected matched
   IoU; it is kept when that exceeds τ, chosen exactly on out-of-fold PQ.

`MODE = "release"` reproduces the submission from the weights in `weights/` (no training).
`MODE = "train"` retrains everything (≈38 GPU-hours on Kaggle T4 x2; see `kaggle/`)."""),
    code("""MODE = "release"          # "release" | "train"
ENCODERS = ["efficientnet-b3", "resnet34", "tu-convnext_tiny", "mit_b2"]
LR = {"tu-convnext_tiny": 2e-4, "mit_b2": 2e-4}   # others use the default 4e-4
BS = {"mit_b2": 6}                                 # batch 8 does not fit a 16 GB T4
TTA = 8
N_TEST = None              # e.g. 2 for a quick check

import sys, json, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np, matplotlib.pyplot as plt, torch
from filament.config import Paths, PostConfig, TrainConfig, find_data_root
from filament import pipeline as P
from filament.data import list_test, read_gray
from filament.preprocess import make_planes
from filament.rescorer import Rescorer
from filament.rle import validate_submission, read_submission, decode

paths = Paths(data_root=find_data_root(), work=ROOT / "work", weights=ROOT / "weights")
print("data:", paths.data_root, "| device:", P.device(), "| torch", torch.__version__)"""),
    md("## 1. Data and leak-free folds\nThe same JPEG appears once per annotator, so folds are grouped by observation week."),
    code("""meta = P.prepare(paths, img_size=1024)
obs, folds = meta["obs"], meta["folds"]
print("annotation sets per image:", np.bincount([o.n_sets for o in obs])[1:])
print("images per fold:", np.bincount(list(folds.values())))"""),
    md("## 2. Preprocessing\nLimb darkening is removed so a filament looks the same near the limb and at disk centre."),
    code("""o = obs[0]
img = read_gray(o.image_path)
planes, disk = make_planes(img, 1024)
fig, ax = plt.subplots(1, 4, figsize=(20, 5))
ax[0].imshow(img, cmap="gray"); ax[0].set_title("H-alpha")
for i, t in enumerate(["contrast", "intensity", "radius"]):
    ax[i + 1].imshow(planes[..., i], cmap="gray"); ax[i + 1].set_title(t)
for a in ax: a.axis("off")
plt.show()"""),
    md("## 3. Training (only in `train` mode)"),
    code("""if MODE == "train":
    for enc in ENCODERS:
        cfg = TrainConfig(encoder=enc, lr=LR.get(enc, 4e-4), batch_size=BS.get(enc, 8))
        for fold in range(5):
            print(P.train_fold(meta, fold, cfg, paths))
else:
    for enc in ENCODERS:
        print(enc, sorted(p.name for p in (paths.weights / enc).glob("fold*.pt")))"""),
    md("## 4. Post-processing and PQ rescorer\nTuned on out-of-fold maps in `train` mode; in `release` mode the saved settings and CV report are loaded."),
    code("""pc_file, rs_file, cv_file = paths.weights / "postprocess.json", paths.weights / "rescorer.pkl", paths.weights / "cv_report.json"
if MODE == "train":
    pc, _ = P.tune_postprocess(meta, paths, ENCODERS)
    rescorer, info = P.fit_rescorer(meta, paths, ENCODERS, pc)
    rescorer.save(rs_file); P.save_json(pc.to_dict(), pc_file)
    P.save_json({k: v for k, v in info.items() if k != "oof_pred"}, cv_file)
pc = PostConfig(**json.loads(pc_file.read_text()))
rescorer = Rescorer.load(rs_file)
report = json.loads(cv_file.read_text())
print("post-processing:", pc.to_dict())
print(f"cross-validated PQ {report['cv_pq']:.4f} (keep all candidates {report['keep_all_pq']:.4f}, tau {report['tau']})")
print("exact metric on OOF:", report["exact_cv"])
t, q = zip(*report["curve"])
plt.plot(t, q); plt.axvline(report["tau"], ls="--"); plt.xlabel("tau"); plt.ylabel("OOF PQ"); plt.show()"""),
    md("## 5. Test predictions → `submission.csv`"),
    code("""t0 = time.time()
rows = P.predict_test(paths, ENCODERS, pc, rescorer, ROOT / "submission.csv", tta=TTA, limit=N_TEST)
print(validate_submission(ROOT / "submission.csv", [s for s, _ in list_test(paths.data_root)][:N_TEST]))
print(f"end-to-end inference time: {time.time() - t0:.0f}s")"""),
    md("## 6. Predicted morphology on test images"),
    code("""sub = read_submission(ROOT / "submission.csv")
tests = dict(list_test(paths.data_root))
fig, axes = plt.subplots(1, 3, figsize=(21, 7))
for ax, stem in zip(axes, list(sub)[:3]):
    ax.imshow(read_gray(tests[stem]), cmap="gray")
    over = np.zeros((2048, 2048, 4))
    for i, c in enumerate(sub[stem]):
        over[decode(c)] = (*plt.cm.tab20(i % 20)[:3], 0.6)
    ax.imshow(over); ax.set_title(f"{stem}: {len(sub[stem])} filaments"); ax.axis("off")
plt.show()"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "pipeline.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
