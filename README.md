# Solar filament instance segmentation — Filament Segmentation Challenge 2026

Solution for the [Solar Filament Segmentation Challenge 2026](https://www.kaggle.com/competitions/filament-segmentation-2026)
(IEEE BigData Cup). Each GONG H-alpha full-disk image (2048 × 2048) gets one mask per filament,
scored by Panoptic Quality (PQ, a match needs IoU > 0.5).

| Result | Value |
|---|---|
| Cross-validated PQ (5 week-grouped folds, pooled over annotation sets) | **0.4466** (SQ 0.677, RQ 0.660) |
| Public leaderboard PQ (~50 % of test, 2 decimals) | 0.38 (4 families, CV 0.4466) / 0.38 (3 families, CV 0.4459) / 0.39 (2 families, CV 0.4393) |

Ablation (out-of-fold, rescorer included, same post-processing settings for single families):

| Configuration | CV PQ | SQ | RQ |
|---|---|---|---|
| EfficientNet-B3 alone | 0.4343 | 0.677 | 0.641 |
| ResNet34 alone | 0.4360 | 0.675 | 0.646 |
| MiT-B2 (SegFormer encoder) alone | 0.4361 | 0.674 | 0.647 |
| ConvNeXt-Tiny alone | 0.4414 | 0.675 | 0.654 |
| EfficientNet-B3 + ResNet34, tuned | 0.4393 | 0.677 | 0.649 |
| + ConvNeXt-Tiny, tuned (blend 0.4 / 0.2 / 0.4) | 0.4459 | 0.677 | 0.659 |
| All five trained families (incl. ResNeXt50), default settings, equal blend | 0.4437 | 0.676 | 0.656 |
| **All four, tuned (blend 0.3 / 0.15 / 0.3 / 0.25)** | **0.4466** | 0.677 | 0.660 |

Tuned settings: `t_low` 0.2, `t_high` 0.8, `join_px` 0, `t_core` 0.45, `min_area` 250, τ 0.20.
The public score is computed on ~90 images: its sampling noise alone is ±0.013 (1 sd), so the
public differences between the ensembles are not significant; the 707-image CV is the decision
metric. A ResNeXt50 family, a ConvNeXt-Small family, a second-stage stacking U-Net, Lovász
fine-tuning, logit blending, mask smoothing and multi-level candidates were tried and did not
help (see `EXPERIMENTS.md`). The settings of the 3-family submission are in `weights/three_family/`.

## Method

1. **Preprocessing** (`preprocess.py`) — fit the solar limb with a least-squares circle, divide
   by the median radial brightness profile (removes limb darkening and exposure differences),
   and feed 3 planes: contrast, intensity / disk median, and r / R.
2. **Targets** (`data.py`) — each training image has 1–3 independent annotation sets. The target
   is the fraction of annotators marking each pixel (two humans agree at only PQ ≈ 0.34, so a
   soft consensus target generalises better than any single annotator).
3. **Leak-free CV** — folds are grouped by observation *week*: the same JPEG appears once per
   annotator, and a filament persists for days.
4. **Models** (`model.py`, `pipeline.py`) — U-Net with scSE decoder attention, ImageNet encoders
   EfficientNet-B3, ResNet34, ConvNeXt-Tiny and MiT-B2 (the last two lr 2e-4, MiT-B2 batch 6), 5 folds each. Full disk resized to 1024, random 768 crops (75 %
   centred on filaments), dihedral flips/rotations, intensity jitter, BCE + 0.5 soft Dice, AdamW
   + one-cycle, AMP. The checkpoint with the best validation PQ is kept.
5. **Inference** — 8-view dihedral TTA, folds averaged, the four families blended (weights tuned
   on out-of-fold PQ), probability upsampled to 2048.
6. **Instances** (`postprocess.py`) — hysteresis candidates (seed > `t_high`, support >
   `t_low`); fragments closer than `join_px` form one filament (fights the fragmentation
   penalty); final mask = support pixels above `t_core`. Settings are tuned on out-of-fold PQ.
7. **PQ rescorer** (`rescorer.py`) — with disjoint candidates, keeping one adds its matched IoUs
   to PQ's numerator and exactly ½ per annotation set to the denominator, so it helps only when
   its expected mean matched IoU exceeds PQ/2. A gradient-boosted regressor predicts that from 18
   shape/probability/contrast features, and the keep threshold τ is chosen exactly on
   out-of-fold PQ (`fit_rescorer` cross-checks this against the full metric).

Only the competition training images and their segmentation masks are used. Bounding boxes,
spines and chirality labels are ignored, the public MAGFiLO release is **not** used (it contains
the test labels), and inference reads only the test H-alpha images.

## Repository layout

```
src/filament/   config, data, preprocess, dataset, model, postprocess, rescorer, metrics, rle, pipeline
notebooks/pipeline.ipynb   the whole pipeline (release mode reproduces submission.csv from weights/)
scripts/run_pipeline.py    command-line version of the notebook, any subset of stages
scripts/make_synthetic.py  fake data for a CPU smoke test
tests/                     RLE orientation, submission format, PQ hand cases, bookkeeping == exact PQ
weights/                   fold checkpoints (fp16, Git LFS), postprocess.json, rescorer.pkl, cv_report.json
```

## Reproduce the submission (no training)

```bash
git clone <this repo> && cd <repo> && git lfs pull
pip install -r requirements.txt
export MAGFILO_ROOT=/path/to/MAGFiLO_1.0_Kaggle_2026     # folder with train/ and test/
jupyter nbconvert --to notebook --execute notebooks/pipeline.ipynb   # writes submission.csv
```

## Train on Kaggle (free GPU)

Kaggle gives ~30 GPU hours a week and 12 hours per session, so split the work. Steps 1-3 are
automated by the script kernels in `kaggle/` (one per encoder, pushed with
`kaggle kernels push -p kaggle/train_<encoder>`; they size epochs from a GPU benchmark and train
folds 0-2 / 3-4 on the two T4s in parallel). `scripts/bench_train.py` and `--fold-hours` support that.

1. Upload this repo as a Kaggle **Dataset** (or `git clone` it in a notebook with Internet on).
2. New notebook → *Add data* → the competition data and your repo → Accelerator **GPU T4 ×2**,
   Internet **on** (for ImageNet weights) → *Save version → Save & Run All (background)*.
3. Session A (≈5–6 h):
   ```bash
   python scripts/run_pipeline.py --stages prepare train --encoders efficientnet-b3 \
       --work /kaggle/working/work --weights /kaggle/working/weights
   ```
   Session B: same with `--encoders resnet34`. Tip: use both T4s — run `--stages prepare` once,
   then two training processes in parallel:
   `CUDA_VISIBLE_DEVICES=0 python scripts/run_pipeline.py --stages train --folds 0 1 2 ... &` and
   `CUDA_VISIBLE_DEVICES=1 python scripts/run_pipeline.py --stages train --folds 3 4 ...`.
4. Save each session's `/kaggle/working/weights` and `/kaggle/working/work/oof` as a dataset.
5. Session C: copy both into `/kaggle/working`, then
   ```bash
   python scripts/run_pipeline.py --stages prepare tune rescore predict \
       --work /kaggle/working/work --weights /kaggle/working/weights
   ```
   and upload `submission.csv`.
6. Copy `weights/` into the repo, run `python scripts/freeze_requirements.py`, commit with Git LFS.

Quick check on CPU without any data (~1 min):
`python scripts/make_synthetic.py && python scripts/run_pipeline.py --smoke --data work/synthetic --work work/smoke --weights work/smoke/weights`

## Final-submission checklist (deadline Nov 15, 11:59 pm CDT)

- [ ] Repo public, `requirements.txt` frozen, `weights/` in Git LFS, notebook runs in release mode
- [ ] 4-page report on the Overleaf template (method above + CV table + figures from the notebook)
- [ ] Google form submitted with the repo link and the report PDF

## Data licence and acknowledgements

MAGFiLO is CC BY-NC 4.0 and is not redistributed here. Dataset: A. Ahmadzadeh et al., *A dataset
of manually annotated filaments from H-alpha observations*, Scientific Data 11 (2024),
doi:10.1038/s41597-024-03876-y. GONG data are obtained by the NSO Integrated Synoptic Program.
