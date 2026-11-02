# Experiment ledger

All scores are pooled out-of-fold PQ over every (image, annotation set) pair, 5 week-grouped folds,
707 observations, exactly the host's self-evaluation protocol (verified against its notebook:
per annotator-image, IoU > 0.5 hits; with disjoint predictions this equals our one-to-one metric).
The rescorer's CV differs by ~0.001 between scikit-learn versions, so differences below ~0.002 are noise.
Public LB = ~50 % of the 180 test images, shown to 2 decimals.

## Facts that frame the target (research, 2026-10-31)

- Host announcements: "some participants are hacking the system"; "any PQ > 0.35 is of great value";
  the leaderboard will be cleaned after the deadline; final ranking = rubric (70 % quantitative incl.
  PQ, Dice/IoU distributions, one-to-many/many-to-one; 30 % qualitative: pipeline, mask morphology,
  code quality), reproducible notebook with weights in the repo.
- Forum: the 0.55 cluster comes from a public notebook that leaks test labels (MAGFiLO); the 0.70
  claim was not reproducible (old Dice metric). Honest teams report local 0.46-0.49, LB 0.40-0.41.
  Our LB/CV gap (0.39 vs 0.439) matches theirs.
- The self-evaluation metric counts every pair with IoU > 0.5 as a TP, so duplicated predictions would
  inflate PQ. Not used: it is exactly the kind of "shortcut" the hosts say they detect.
- Allowed by host rulings: label transfer to GONG frames minutes from a training frame (748045),
  unlabelled GONG frames for pretraining (744047), magnetograms as a training-only signal (743521);
  NOT allowed: extra frames at inference (743385), the public MAGFiLO annotations.
- Test images are interleaved with training dates (63/180 within 24 h of a training frame), so the
  week-grouped CV is conservative; LB is nevertheless lower, i.e. test annotations differ in some
  undisclosed way (hosts declined to say). Not probed.
- Working at 1024 px caps PQ at 0.976 (GT masks down/up-sampled vs themselves): resolution is not
  the bottleneck.

## Results

| ID | Change | OOF PQ | Public LB | Decision |
|---|---|---|---|---|
| E0 | effb3 + r34 U-Nets, default post-processing, equal blend | 0.4359 | | baseline |
| E1 | tuned grid (1080 settings x 3 blends, rerank by rescorer CV) | 0.4393 | 0.39 | submitted |
| E2 | effb3 alone / r34 alone (tuned settings) | 0.4312 / 0.4355 | | ensemble helps |
| E3 | grow/erode final masks by 1-2 px | 0.411-0.422 | | rejected |
| E4 | rescorer features v2 (family agreement, thinness, width, site, year) | +0.0006 | | rejected (noise) |
| E5 | rescorer: classifier target, slower lr, seed averaging | within 0.001 | | rejected |
| E6 | rescorer: shallow trees (15 leaves, 80/leaf) | +0.002 (both feature sets) | | adopted |
| E8 | tune v2: grid extended past v1 edges (t_high 0.8, t_core 0.45-0.6, min_area 150-600, blend 0.5-0.8) | 0.4398 | | not submitted (+0.0005 = noise; grid converged) |
| E9 | label transfer: fetch neighbouring GONG frames from Kaggle | - | | blocked: all NSO data hosts (gong2/gong/nispdata.nso.edu) time out from Kaggle; VSO finds no GONG provider. Needs gong2.nso.edu allowed in the Claude environment (download here, upload as a Kaggle dataset) |
| E10 | third family tu-convnext_tiny (lr 2e-4, 30-32 epochs) | best val PQ mean 0.388 (effb3 0.392, r34 0.381) | | adopted |
| E11 | 3-family tune (blend effb3 0.4 / r34 0.2 / cnx 0.4, t_high 0.8, t_core 0.45, tau 0.22) | **0.4459** (SQ 0.677, RQ 0.659); default settings 0.4407 | pending | submitting |
| E12 | resnet34 45 vs 30 epochs (folds 0+3, keep-all at fixed settings) | default +0.005; tuned 2-fam -0.001; tuned 3-fam +0.000 | | rejected: no gain once post-processing is tuned |
| E13 | mit_b2 probe on the last weekly quota | - | | likely lost: re-pushing the kernel ran two versions at once, which exhausted the quota (never re-push a running kernel) |
| E14 | mit_b2 (Rehan, bs 6, 25 epochs, lr 2e-4) + resnext50_32x4d (Rehan, bs 8, 28 epochs, lr 4e-4), 5 folds each | best val PQ mean 0.394 / 0.385; tuned alone 0.4361 / 0.4375 | | trained (8.2 h each) |
| E15 | 5-family tune (16 settings x 8 blends; picked effb3 0.3 / r34 0.15 / cnx 0.3 / mit_b2 0.25 / rx50 0, t_high 0.8, t_core 0.45, min_area 250, tau 0.20) | 0.4466 (SQ 0.677, RQ 0.660); default settings + equal blend 0.4437 | | not submitted: +0.0007 over 0.4459 is below the +0.002 bar; resnext50 got weight 0 |
| E16 | logit-space (geometric) blend of the 4 weighted families, 4 threshold sets (local CPU) | 0.4434-0.4447 vs 0.4462 probability blend (same local run) | | rejected |
| E17 | mask shape: fill holes / closing 2-8 px / relative core threshold 0.4-0.6 x candidate max (local CPU, 5-family settings) | fill 0.4459, close2 0.4458, close4 0.4446, close8 0.4427, rel0.5 0.4463, rel0.6 0.4421 vs 0.4462 | | rejected: post-processing stays saturated |
| E18 | multi-level candidates (hysteresis levels 0.2/0.35/0.5/0.65) scored by the rescorer, disjoint selection: greedy by score, or optimal over the containment tree | greedy 4 levels 0.4381; tree 4 levels 0.4384, 2 levels 0.4431; 1-level control 0.4461 | | rejected: splitting raises one-to-many (227 -> 350-430) more than it lowers many-to-one; annotators keep filaments whole (as E7) |
| E19 | second-stage U-Net (resnet34, input: 3 image planes + 5 first-stage OOF maps, 14 epochs, map dropout 0.15), leak-free by fold; 3.5 GPU-h (Rehan) | best val PQ (default post-processing, no TTA) 0.398/0.419/0.397/0.401/0.398 = mean 0.403 (best first stage 0.394); tuned + rescorer: alone 0.4383-0.4407, 0.7 stack + 0.3 blend 0.4431, 0.5/0.5 0.4439 vs 0.4462 blend | | rejected: better at default thresholds, but adds nothing once the blend is tuned and rescored |
| E20 | 6th family tu-convnext_small (Rehan, lr 2e-4, bs 8, 23 epochs, 7.05 GPU-h) | best val PQ 0.377/0.401/0.386/0.393/0.387 (mean 0.389, = convnext_tiny); tuned alone 0.4387; added to the blend at 0.15/0.25/0.35: 0.4443/0.4447/0.4438; replacing convnext_tiny 0.4454 vs 0.4462 | | rejected: no gain, not submitted |
| E21 | submission of the 5-family blend (E15), CPU kernel `rehab1233/filament-final` from saved test maps | CV 0.4466 (reproduced on Kaggle) | 0.38 | submitted 2026-11-01 20:04; same public score as the 3-family one (noise: sd 0.013 on ~90 images) |
| E23 | fine-tune the 5 convnext_tiny folds with + 0.5 Lovasz hinge (per image, target > 0.5), lr 5e-5, 4 epochs, start checkpoint kept unless val PQ improves; 1.44 GPU-h (Rehan) | val PQ (default settings) 0.385/0.407/0.392/0.389/0.400 vs 0.377/0.405/0.392/0.381/0.383; tuned: alone 0.4335 (re-tuned) vs 0.4419, in the blend 0.4445-0.4463, next to the original 0.4468 vs 0.4462 | | rejected: sharper probabilities merge filaments (many-to-one 167 -> 270); the val gain was epoch selection at default thresholds |
| E7 | watershed split of regions with 2+ seeds (split_t 0.8/0.9/0.95) | 0.433/0.431/0.428 vs 0.441 | | rejected: splits filaments annotators keep whole |

## CV vs public gap (E22, 5-family OOF, `experiments/exp_gap.py`, `experiments/exp_annot.py`)

- Test site and year mix matches training (6 sites ~ equal; years 2011-2022 in the same proportions): not the cause.
- By annotation sets per image: 1 set 0.4396 (411 images), 2 sets 0.4628, 3 sets 0.4419.
- Multi-set images scored against one set only: first set 0.4349, last set 0.4735. The image id prefix
  `AABBCC` (CC = set number) groups annotations: PQ by AA 0.427 (01) to 0.499 (02), by AABB 0.40-0.52.
  Annotation style varies by group, so the public score depends on which annotators labelled the test
  images, which is not disclosed. The ids are ground-truth metadata (not available at test time); they
  are used here only to explain the gap, never for training or inference.

## Error analysis (E1 settings)

34.7 % of GT filaments are unmatched: 1296 overlapped by one candidate with IoU <= 0.5 (478 partial,
453 too big of which 282 merge two GT), 1037 never fired (max prob < 0.7, median area 583 px),
327 fragmented (median area 4196 px), 189 fired but filtered. GT < 300 px: 76 % missed.
Conclusion: post-processing is saturated (~0.44); gains must come from better probability maps.

## Next (ranked by expected gain per GPU-hour, after the 2026-11-07 quota reset)

Model diversity is what pays (+0.0066 for a third architecture); longer schedules do not (E12).
Plan: 2-3 more architecturally different families (e.g. mit_b2 transformer encoder, efficientnet-b5,
resnext50), ~8 GPU-h each on T4 x2, then a final multi-family tune + infer.

Older list:

1. Label transfer to neighbouring GONG frames (more real views of every labelled filament): pilot on
   2 folds of resnet34, compare with the same folds without it.
2. Third family tu-convnext_tiny (running) -> 3-family blend.
3. Longer training (val PQ still rising at epoch 30 for resnet34).
4. Full-data refits for the final models (test is interleaved with training dates).
