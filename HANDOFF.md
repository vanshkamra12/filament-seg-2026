# Handoff: Solar Filament Segmentation 2026 (state on 2026-11-01, 05:00 UTC)

Read this first when you continue in a new session. Details live in `STATUS.md` (running log)
and `EXPERIMENTS.md` (every experiment, including what failed).

## 1. Where we are

| Item | Value |
|---|---|
| Team | **"Rehan Baghla"**: `rehab1233` (Rehan) + `vanshh02` (you), rank 277 of ~1310 |
| Best cross-validated PQ | **0.4459** (3 models: EfficientNet-B3 + ResNet34 + ConvNeXt-Tiny) |
| Public leaderboard | 0.39 (2 models, CV 0.4393) and 0.38 (3 models, CV 0.4459) |
| Pick as final submissions | **both** of the above (the 0.01 public difference is noise: ~90 images) |
| Deadline | **Nov 15, 11:59 pm CDT**: report PDF + public repo (with weights) via the Google form |
| GPU quota | `vanshh02`: 0 h until **Nov 7, 00:00 UTC** (then 30 h). Rehan: 30 h available now |

Facts that shaped the plan:
- The 0.55-0.70 scores at the top of the board come from leaked test labels or the old metric
  (host announcements + forum). Honest teams report 0.40-0.49. The hosts will clean the board and
  judge on a rubric (PQ, Dice/IoU distributions, mask quality, report, code), not on rank alone.
- What helped: tuning post-processing (+0.003) and **adding a different architecture (+0.0066)**.
- What did not help: longer training, growing/shrinking masks, more rescorer features, splitting
  merged filaments, a wider settings grid. Label transfer from neighbouring GONG frames is coded but
  blocked: the GONG archive is unreachable from Kaggle and from this environment.

## 2. What you need to do (exact)

### Add in the environment settings
(session title bar -> cloud environment menu -> **Edit**)

| Where | Name / value | Status | Why |
|---|---|---|---|
| Network secrets (or Environment variables) | **`REHAN_API_TOKEN`** = Rehan's Kaggle API token | **done** | run training on Rehan's GPU quota |
| Network access -> Allowed domains | **`lfs.github.com`** | **still needed** | upload the model weights (671 MB) to the repo with Git LFS. The hosts require weights in the repo |
| Network access -> Allowed domains | `gong2.nso.edu` | optional | only for the label-transfer idea |

Leave "Allow package managers" ticked. Keep `KAGGLE_API_TOKEN` (yours) as it is.

### Then start a NEW session
Secrets only load when a session starts. Open a **new session on this repository**
(`vanshkamra12/filament-seg-2026`, same environment) and paste this as the first message:

> Continue the Kaggle work from HANDOFF.md and STATUS.md (section "team with Rehan Baghla"): use
> REHAN_API_TOKEN to upload the code as a private dataset on Rehan's account, push
> kaggle/rehan/train_mit-b2 and kaggle/rehan/train_resnext50, then upload the 3 existing models'
> weights + OOF maps to his account, run the 5-model CPU tune and the GPU inference there, and submit
> only if CV beats 0.4459 + 0.002. If lfs.github.com is reachable, commit the weights with Git LFS.
> Work on branch claude/dazzling-feynman-rfdzfy and open + merge a PR at the end.

### Do NOT
- **Do not paste any token into the chat.** Only put tokens in the environment secrets.
- **Do not use the other account `vanshkamra`** for anything: no training, no submissions. Kaggle allows one
  account per person; multi-accounting can disqualify the whole team.
- **Do not let anyone outside the team** (`rehab1233`, `vanshh02`) get our code or models before the
  deadline. Private sharing outside teams is against the rules.
- **Do not re-push a Kaggle kernel while it is running.** Both versions run and burn quota twice. This
  is how the `mit_b2` probe was lost on Nov 1.
- Do not use the public MAGFiLO release (it contains the test labels). Do not use bbox, spine or
  chirality labels. Do not submit duplicated masks: the scorer would count them twice, which is
  exactly the "shortcut" the hosts say they detect.
- Do not chase the public leaderboard: submit only when the cross-validated PQ improves.

### Rehan's part
- Keep his token valid until Nov 15, then revoke it (Kaggle -> Settings -> API).
- Read `README.md`, `EXPERIMENTS.md` and `report/main.tex`. The hosts say every prize-eligible
  member must understand the solution. Add him as a co-author in the report.

## 3. Plan for the new session (Rehan's 30 GPU-h now, yours from Nov 7)

| Step | Where | Cost |
|---|---|---|
| Upload code as private dataset `rehab1233/filament-seg-code` | here -> Kaggle | no GPU |
| Train `mit_b2` + `resnext50_32x4d`, 5 folds each, in parallel (`kaggle/rehan/`) | Rehan | ~2 x 8 GPU-h |
| Upload the 3 existing models' weights + OOF (from `vanshh02` kernel outputs) to Rehan's account | here -> Kaggle | no GPU |
| 5-model tune (`kaggle/tune`, CPU) | Rehan | free |
| Inference with TTA 8 (`kaggle/infer`); validate; submit only if CV improves | Rehan | ~2 GPU-h |
| Weights to Git LFS, README/report/STATUS update, PR + merge | here | needs `lfs.github.com` |
| From Nov 7: spare runs with your quota if useful | `vanshh02` | up to 30 GPU-h |
| Before Nov 15: compile the report (Overleaf template), make the repo public, fill the Google form | you | - |

A one-shot reminder is also scheduled in the *old* session for Nov 7, 00:40 UTC. If the new session
has already done the work, it will just find it finished.

## 4. Useful commands

Your account:
```bash
kaggle competitions submissions filament-segmentation-2026
```

Rehan's account (inside a session that sees the secret):
```bash
KAGGLE_API_TOKEN="$REHAN_API_TOKEN" KAGGLE_CONFIG_DIR=/tmp/kaggle_rehan kaggle quota
```

Team leaderboard row:
```bash
kaggle competitions leaderboard filament-segmentation-2026 --download -p /tmp/lb && unzip -o -q /tmp/lb/*.zip -d /tmp/lb && grep vanshh02 /tmp/lb/*.csv
```
