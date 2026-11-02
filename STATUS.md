# Status — 2026-10-31

## Update 2026-11-02 07:35 UTC - Hugging Face Jobs attempt

- Code uploaded to the private HF dataset `vanshkamra12/filament-seg-code` (text files only: this environment
  blocks the Xet host `cas-server.xethub.hf.co`, so uploads need `HF_HUB_DISABLE_XET=1`; report images left out).
- Launched 3 jobs on `a100-large` (07:11 UTC) with `hf/train_job.py`: `tu-convnext_tiny-1536` (1536/1024, 30 ep),
  `tu-convnext_tiny-s7` and `mit_b2-s7` (seed 7, 1024/768, 30 ep, bs 8, lr 2e-4). All three reached the train
  stage, then were **CANCELED together at ~07:31 UTC** with no error message (not cancelled from this session:
  HF web UI or account billing/credit limit). Nothing was uploaded to `vanshkamra12/filament-runs`.
- Not relaunched until the cause is known. Relaunch with `hf jobs run -d --flavor a100-large --timeout 16h ...`
  (see `hf/train_job.py` docstring; note the default job timeout is only 30 min, so `--timeout` is required).
- Training stdout goes to a log file uploaded at the end; a job's only live signal is its stage.
- Best stays CV 0.4466; nothing submitted.

## Update 2026-11-02 06:50 UTC

- E23 Lovasz fine-tune of convnext_tiny (1.44 GPU-h): val PQ up at default settings, but tuned 0.4335 alone /
  0.4445-0.4468 in the blend vs 0.4462. Rejected.
- **Weights are in the repo** (Git LFS works now): 20 fp16 checkpoints (effb3, r34, convnext_tiny, mit_b2), 979 MB.
  Main configuration = the 4-family blend (CV 0.4466): weights/postprocess.json, rescorer.pkl, cv_report.json,
  notebook and README updated; 3-family settings in weights/three_family/. Release mode checked on one test image.
- Ready for the Nov 7 quota reset (scheduled check-in 2026-11-07 00:20 UTC): `kaggle/rehan/train_cnx1536`
  (convnext_tiny at 1536 px, pilot folds 0+3: boundary precision / SQ), `kaggle/vansh/train_cnx_s2` and
  `kaggle/vansh/train_mitb2_s2` (seed bagging). Code datasets on both accounts already versioned.
- Rehan's quota: 1.1 h left until Nov 7.

## Update 2026-11-02 03:20 UTC

- `rehab1233/filament-train-convnext-small` COMPLETE (7.05 h): mean val PQ 0.389; in the blend at best 0.4454
  vs 0.4462 (same local run). Rejected (E20), nothing submitted. Best stays CV 0.4466, public 0.38-0.39.
- Rehan's quota: 2.6 h until Nov 7. vanshh02: 0 until Nov 7. Then 30 h each until the Nov 15 deadline.

## Update 2026-11-01 20:30 UTC - overnight work

**Best verified:** CV PQ 0.4466 (5 families). Public: 0.39 (CV 0.4393), 0.38 (CV 0.4459), 0.38 (CV 0.4466, submitted
20:04 from Rehan's account). The public scores differ by less than their noise (sd ~0.013 on ~90 images).

About the 0.70 at the top: 104 teams sit at >= 0.55 and only ~3 between 0.45 and 0.55. That cliff is the public
notebook that uses the leaked test labels (public MAGFiLO release); the hosts will clean the board and judge
on a rubric. Honest teams: 0.40-0.45 public. We do not use the leak (it would disqualify the team).

Tried tonight (all in EXPERIMENTS.md, scripts in `experiments/`):
- E16 logit blend, E17 mask shape (fill / closing / relative core), E18 multi-level candidates with greedy or
  tree selection: all at or below 0.4462. Post-processing is saturated.
- E19 second-stage stacking U-Net (3.5 GPU-h): better at default thresholds (val PQ 0.403 vs 0.394) but
  0.4439 at best once tuned + rescored. Rejected.
- E22 CV/public gap: not site or year mix; PQ varies 0.40-0.52 across annotation groups (image-id prefix),
  so the public score depends on who labelled the test images. Nothing legitimate to tune there.
- New infrastructure: per-family test maps (`filament-test-maps`), CPU submission from saved maps
  (`filament-final`), so a new blend costs no GPU.

Running: `rehab1233/filament-train-convnext-small` (E20, 8 h session, ends ~04:00 UTC Nov 2). Then:
`filament-test-maps-cnxs` (GPU ~0.3 h), local 6-family tune; if CV > 0.4466 + 0.002, `filament-final` and submit.
Rehan's quota after that: ~0.8 h until Nov 7; then 30 h each account (deadline Nov 15).

## Update 2026-11-01 14:50 UTC - Rehan's runs done, no new submission

- `rehab1233/filament-train-mit-b2` and `rehab1233/filament-train-resnext50`: COMPLETE (8.2 h each, 5 folds,
  707 OOF maps each). Best val PQ per fold: mit_b2 0.387/0.410/0.391/0.396/0.384 (mean 0.394, best single
  family); resnext50 0.387/0.394/0.374/0.386/0.386 (mean 0.385).
- The 3 earlier families' weights + OOF are on Rehan's account as private dataset `rehab1233/filament-3fam-models`.
- `rehab1233/filament-tune` (5 families, CPU): CV PQ **0.4466** (blend effb3 0.3 / r34 0.15 / cnx 0.3 / mit_b2 0.25 /
  resnext50 0). That is +0.0007 over 0.4459, below the +0.002 bar, so `filament-infer` was not run and nothing
  was submitted. Final picks stay the 0.39 (CV 0.4393) and 0.38 (CV 0.4459) submissions. Outputs: `weights/five_family/`.
- Rehan's GPU quota: 13.6 h left until 2026-11-07. Kaggle rate-limits `kernels status` on his account (HTTP 429):
  poll at most every ~10 min.

## Update 2026-11-01 05:00 UTC - team with Rehan Baghla (rehab1233)

- Team "Rehan Baghla" (rehab1233 + vanshh02) confirmed on the leaderboard (rank 277, best 0.39). The
  merge happened before any code was shared, as the rules require (no private sharing outside teams).
- Rehan's Kaggle token is stored as the environment secret `REHAN_API_TOKEN` (needs a new session).
  Use it with `KAGGLE_API_TOKEN="$REHAN_API_TOKEN" KAGGLE_CONFIG_DIR=/tmp/kaggle_rehan kaggle ...`.
- Plan on Rehan's GPU quota (30 h now):
  1. upload the code as private dataset `rehab1233/filament-seg-code`;
  2. push `kaggle/rehan/train_mit-b2` and `kaggle/rehan/train_resnext50` (T4 x2, in parallel, ~8 h each);
  3. upload the 3 existing families' weights + OOF (from vanshh02's kernel outputs) as a private
     dataset on Rehan's account; 5-family CPU tune + GPU infer there; submit only if CV > 0.4459 + 0.002.
- Never re-push a running kernel (it runs both versions and burns quota twice).

## Update 2026-11-01 03:50 UTC

- Weekly GPU quota exhausted (the mit_b2 re-push ran two versions at once). Hourly check-ins stopped;
  a one-shot wake-up resumes the plan on 2026-11-07 00:40 UTC after the quota reset.

## Update 2026-11-01 02:30 UTC

- PR #2 merged (3-family ensemble, CV 0.4459). In flight: `filament-train-mit-b2` (probe of a
  transformer-encoder family with the last 3.6 GPU-h of this week; fewer epochs than the others).
  When it finishes: 4-family tune on CPU; submit only if CV > 0.4459 + 0.002.
- After the quota reset (2026-11-07 00:00 UTC, 30 GPU-h): full runs of the most useful new families
  (mit_b2 if the probe adds diversity, efficientnet-b5 / resnext50 otherwise), then final tune + infer,
  weights to Git LFS (needs `lfs.github.com` allowed), final PR.

## Update 2026-11-01 02:00 UTC

- Best CV: **0.4459** (3 families: effb3 + r34 + convnext, blend 0.4/0.2/0.4). Submitted:
  public 0.38 (2-family submission: 0.39). Public PQ is on ~90 images: sd 0.013 from sampling alone,
  so the difference is noise; CV decides. Select both as the two final submissions.
- Long-training pilot: no gain once post-processing is tuned (E12). Label transfer: blocked (E9).
- In the repo: frozen requirements from the Kaggle run, settings, rescorer refit table, report figures
  from the 3-family OOF. **Not yet in the repo:** the 15 fp16 checkpoints + rescorer.pkl (Git LFS,
  671 MB, ready locally in weights/): `lfs.github.com` is blocked by this environment's network policy.
  They can also be re-downloaded from the Kaggle kernel outputs (see Commands).
- GPU quota: 4.7 h left until the 2026-11-07 reset (then 30 h). Plan: 2-3 more diverse families.

## Plan for the check-ins (2026-10-31 19:30 UTC) - see EXPERIMENTS.md for the ledger

Best verified: OOF PQ 0.4393, public LB 0.39 (rank 274). Realistic honest target: LB ~0.45+
(forum: honest teams 0.40-0.49; the 0.55-0.70 entries are leaks/old metric, see EXPERIMENTS.md).
Daily submission limit 5; submit only when OOF PQ beats the best submitted one.

Kernels and what to do when each finishes:
1. ~~`filament-gong-fetch`~~ DONE: 0 frames, NSO hosts unreachable from Kaggle (see E9). Pilot on hold until
   `gong2.nso.edu` is allowed in this environment's network settings. Old plan: read the log (check.json: archive JPEG vs competition JPEG; number of
   frames). Then version the code dataset and push `kaggle/pilot_neighbors` (resnet34 folds 0 and 3
   with label transfer, ~4.5 GPU-h).
2. `filament-tune` v2 (CPU, extended grid): compare its CV with 0.4393 (v1). If better by > 0.002,
   push `filament-infer` again with it and submit.
3. ~~convnext~~ DONE 00:00: best val PQ 0.377/0.406/0.392/0.380/0.383 (mean 0.388). `filament-tune` v3
   (3 families) pushed 00:00; when it finishes: if CV > 0.4393 + 0.002, push `filament-infer` (its
   metadata already lists convnext) and submit. Old note: run the tune kernel with three
   families (ENCODERS + blends in tune.py/grid.json, infer.py ENCODERS) and, if CV improves, infer + submit.
4. `filament-pilot-long` (GPU, pushed 21:00): resnet34 folds 0 and 3 for 45 epochs. Compare those folds
   with the 30-epoch maps at the E1 settings (download OOF, keep-all + rescorer PQ on those folds); if
   better, use longer schedules for the retraining after the quota reset.
5. (on hold) `filament-pilot-neighbors` (GPU): compare folds 0 and 3 with the original resnet34 maps at fixed
   post-processing. If label transfer helps, retrain the best families with it after the quota resets
   (2026-11-07 00:00 UTC, 30 GPU-h); otherwise retrain with longer schedules only.

## Update 2026-10-31 18:38 UTC

- **Submitted** `filament-infer` v1 output from vanshh02 ("U-Net effb3+r34 ensemble + PQ rescorer"):
  public PQ **0.39**, rank **274 / 1309** (was 0.37, rank ~380). CV PQ 0.4393 (SQ 0.677, RQ 0.649), tau 0.19.
  The file validated: 1132 filaments on 177/180 test images, no empty masks.
- Downloads from `www.kaggleusercontent.com` now work.
- Still running: `filament-tune` v2 (CPU), `filament-train-convnext-tiny` (GPU).

## Update 2026-10-31 18:15 UTC

- `filament-tune` v1 **COMPLETE** (CPU). Cross-validated PQ **0.4393** (SQ 0.677, RQ 0.649, TP 5081,
  FP 2389, FN 3118, one-to-many 256, many-to-one 174), tau 0.19, keep-all 0.4280, oracle 0.4980.
  Settings: t_low 0.2, t_high 0.7, join_px 0, t_core 0.5, min_area 250, blend effb3 0.65 / r34 0.35.
  Ablation: default settings 0.4359, effb3 alone 0.4312, r34 alone 0.4355.
- In flight: `filament-infer` v1 (GPU, 2-family submission), `filament-tune` v2 (CPU, grid extended
  past the v1 edges), `filament-train-convnext-tiny` (GPU).
- Still blocked: downloads from `www.kaggleusercontent.com`, so nothing can be submitted yet.

## Update 2026-10-31 15:00 UTC

- `filament-train-efficientnet-b3`: **COMPLETE** in 7.5 h (batch 8, 30 epochs, ImageNet weights).
  Best validation PQ per fold: 0.387 / 0.407 / 0.387 / 0.393 / 0.388 (mean 0.392; resnet34 mean 0.381).
- In flight:
  - `vanshh02/filament-tune` (CPU, no GPU quota): grid + blend + rescorer + ablation + figures.
  - `vanshh02/filament-train-convnext-tiny` (GPU T4 x2): third family, tu-convnext_tiny, lr 2e-4,
    up to 40 epochs, 9 h session budget. https://www.kaggle.com/code/vanshh02/filament-train-convnext-tiny
- Planned: `vanshh02/filament-infer` (GPU) after the tune kernel; a 3-family tune + infer after convnext.
- Still blocked on downloads from `www.kaggleusercontent.com` (see below).

## Update 2026-10-31 12:55 UTC

- `filament-train-resnet34`: **COMPLETE** in 6.1 h (batch 8, 30 epochs, ImageNet weights loaded).
  Best validation PQ per fold (default post-processing, no TTA): 0.378 / 0.400 / 0.379 / 0.377 / 0.369.
  Validation PQ was still rising slowly at epoch 30.
- `filament-train-efficientnet-b3`: still running.
- Next: `vanshh02/filament-tune` (CPU kernel, no GPU quota): wide post-processing grid, family
  blend weights, rescorer, ablation and report figures. Then `vanshh02/filament-infer` (GPU):
  rescorer refit + test prediction (TTA 8).
- **Blocked:** this cloud environment's network policy denies `www.kaggleusercontent.com`, the host
  Kaggle serves kernel output files from. Until that host is allowed, kernel outputs (weights,
  submission.csv, figures) can't be downloaded here, so nothing can be submitted from here and
  the weights can't go into Git LFS.

## Running now (Kaggle, GPU T4 x2, internet on, private)

| Kernel | Encoder | URL | Pushed (UTC) |
|---|---|---|---|
| `vanshh02/filament-train-efficientnet-b3` | efficientnet-b3, folds 0-4 | https://www.kaggle.com/code/vanshh02/filament-train-efficientnet-b3 | 2026-10-31 06:36 |
| `vanshh02/filament-train-resnet34` | resnet34, folds 0-4 | https://www.kaggle.com/code/vanshh02/filament-train-resnet34 | 2026-10-31 06:37 |

Both were `RUNNING` right after the push. Each session:

1. installs `segmentation-models-pytorch`, copies the code from the private dataset
   [`vanshh02/filament-seg-code`](https://www.kaggle.com/datasets/vanshh02/filament-seg-code) to
   `/kaggle/working/code`, and finds the competition data under `/kaggle/input`;
2. runs the `prepare` stage once at 1024 px (cache kept in `/tmp`, so it's not part of the output);
3. benchmarks training on both GPUs (batch 8, falls back to 6 or 4 on out-of-memory) and picks the
   epoch count (6-30, 300 steps of batch 8 each) so 3 folds fit in about 10 h;
4. trains folds 0-2 on GPU 0 and folds 3-4 on GPU 1 in parallel (`CUDA_VISIBLE_DEVICES`). Each fold
   also has a hard time budget (`--fold-hours`): training stops early and keeps the best checkpoint.

Expected end: about 10 h after the push (around 16:40 UTC on Oct 31). The chosen plan (batch,
epochs, measured s/step) is printed in the log and saved in `train_summary.json`.

Output in `/kaggle/working`: `weights/<encoder>/fold{0..4}.pt`, `work/oof/<encoder>/*.npy`
(707 out-of-fold maps), `work/train_meta.pkl`, `logs/gpu{0,1}.log`, `train_summary.json`.

GPU quota: 30 h/week (refreshes 2026-11-07 00:00 UTC). These two runs use about 20 h, which leaves
about 10 h for the tune + rescore + predict session.

## Leaderboard (public, 2026-10-31 06:00 UTC)

- Team **Poker-Coder** (`vanshh02`): rank **376 / 1292**, best public PQ **0.37**
  (`submission_cascade_v2.csv` / `_v3.csv`, 2026-09-17). There are 8 submissions in total.
- Top of the board: 0.70 (IONode Online), 0.64, then 0.62 (four teams). 20th place is 0.56.
- Your other account `vanshkamra` ("Vansh Kamra") is at rank 783 with 0.33. Kaggle forbids
  submitting from multiple accounts, so make sure that account doesn't submit any more.

## Checks done in this session

- Real data: 707 observations, 1154 annotation sets, 8199 filaments, 180 test images. Decoded mask
  areas equal the JSON `area` sum exactly, all dates parse, folds are 142/142/141/141/141 and no
  week spans two folds. No loader change was needed (`.jpeg` files, string image ids and chirality
  category ids are handled as-is; categories, bboxes and spines are never read).
- `pytest`: 6 passed. CPU crash test (1 fold, 1 epoch, 4 steps, 256/192, no pretrained) passed
  for efficientnet-b3 and resnet34, and so did a local dry run of the kernel script with tiny settings.

## Commands

Status:
```bash
kaggle kernels status vanshh02/filament-train-efficientnet-b3
kaggle kernels status vanshh02/filament-train-resnet34
```

Logs (live or after the run):
```bash
kaggle kernels logs vanshh02/filament-train-efficientnet-b3 | grep -v Warning | tail -40
```

Download outputs once a kernel is `COMPLETE`:
```bash
kaggle kernels output vanshh02/filament-train-efficientnet-b3 -p work/kaggle_out/effb3
kaggle kernels output vanshh02/filament-train-resnet34 -p work/kaggle_out/r34
```

Re-upload the code after changing it, then re-run a kernel:
```bash
kaggle datasets version -p <staging dir with dataset-metadata.json> -r zip -m "update"
kaggle kernels push -p kaggle/train_efficientnet-b3
```

Quota and leaderboard:
```bash
kaggle quota
kaggle competitions submissions filament-segmentation-2026
kaggle competitions leaderboard filament-segmentation-2026 --show
```

## Rebuilding the local CPU environment (container may be reset)

```bash
pip install -U kaggle segmentation-models-pytorch timm pycocotools opencv-python-headless scikit-learn scipy matplotlib pytest
mkdir -p work/data && kaggle competitions download filament-segmentation-2026 -p work/data
cd work/data && unzip -q filament-segmentation-2026.zip -d raw && rm filament-segmentation-2026.zip && cd ../..
python scripts/run_pipeline.py --stages prepare --data work/data/raw/MAGFiLO_1.0_Kaggle_2026 --img-size 256
```

## Next step

When both kernels finish, put both outputs in one session (save them as a dataset, or attach the
two kernels' outputs as inputs) and run:
```bash
python scripts/run_pipeline.py --stages prepare tune rescore predict \
    --work /kaggle/working/work --weights /kaggle/working/weights
```
That needs `work/oof/{efficientnet-b3,resnet34}` and `weights/{efficientnet-b3,resnet34}` side by side.
