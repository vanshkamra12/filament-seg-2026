"""Figures and numbers for the report, all from out-of-fold predictions (no test labels exist).

    python scripts/report_figures.py --data <data root> --work work --weights weights \
        --submission submission.csv --out report/figures

Writes PNGs plus figures.json:
  iou_dice.png       matched-pair IoU and Dice distributions (kept OOF candidates vs every set)
  errors.png         TP / FP / FN and one-to-many / many-to-one counts
  pq_by_group.png    PQ per fold and per number of annotation sets
  tau_curve.png      OOF PQ as a function of the rescorer threshold
  preprocess.png     H-alpha frame and the three input planes
  overlay_val_*.png  OOF predictions (orange) over every annotator's filaments (blue)
  overlay_test.png   test predictions from submission.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pycocotools import mask as mask_utils  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from filament import pipeline as P  # noqa: E402
from filament.config import Paths, PostConfig  # noqa: E402
from filament.data import list_test, read_gray  # noqa: E402
from filament.metrics import PQStats, pq_single  # noqa: E402
from filament.preprocess import make_planes  # noqa: E402
from filament.rescorer import Rescorer  # noqa: E402
from filament.rle import decode, read_submission  # noqa: E402

# reference categorical slots 1-3 (validated all-pairs), ink and grid tokens
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
})


def kept_oof(meta, paths, tags, pc, rescorer_path):
    """Kept OOF candidates per image, exactly as the CV report scores them."""
    tab, rles = P.build_table(meta, paths, tags, pc)
    r = Rescorer.load(rescorer_path) if rescorer_path.exists() else Rescorer()
    keep = r.oof_predict(tab) > pc.tau if len(tab.y) else np.zeros(0, bool)
    preds, idx = {s: [] for s in rles}, {s: 0 for s in rles}
    for k, s in zip(keep, tab.stem):
        if k:
            preds[s].append(rles[s][idx[s]])
        idx[s] += 1
    return preds


def contours(ax, rles, color, lw=0.8):
    for r in rles:
        m = mask_utils.decode(r).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            c = c[:, 0, :]
            ax.plot(np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1]), color=color, lw=lw)


def bare(ax):
    ax.axis("off")
    ax.grid(False)


def write_tex_macros(n: dict, path: Path) -> None:
    """LaTeX macros (\\oofPQ, \\cvPQ, ...) so the report never carries stale numbers."""
    o = n["oof"]
    m = {"oofPQ": f"{o['PQ']:.3f}", "oofSQ": f"{o['SQ']:.3f}", "oofRQ": f"{o['RQ']:.3f}",
         "oofTP": o["TP"], "oofFP": o["FP"], "oofFN": o["FN"],
         "oofOneToMany": o["one_to_many"], "oofManyToOne": o["many_to_one"],
         "medIoU": f"{n['matched_iou_median'] or 0:.2f}", "medDice": f"{n['matched_dice_median'] or 0:.2f}",
         "cvPQ": f"{n.get('cv_pq', o['PQ']):.3f}", "keepAllPQ": f"{n.get('keep_all_pq', float('nan')):.3f}",
         "tauStar": f"{n.get('tau', n['postprocess']['tau']):.2f}"}
    for k, v in n["postprocess"].items():
        if isinstance(v, (int, float)):
            m["pp" + k.replace("_", "").title().replace("Px", "px")] = v
    path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--weights", type=Path, default=Path("weights"))
    ap.add_argument("--encoders", nargs="+", default=None, help="default: every family in work/oof")
    ap.add_argument("--img-size", type=int, default=1024)
    ap.add_argument("--submission", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("report/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    paths = Paths(data_root=a.data, work=a.work, weights=a.weights)
    tags = a.encoders or sorted(p.name for p in paths.oof.iterdir() if p.is_dir())
    meta = P.prepare(paths, a.img_size)
    pc_file = paths.weights / "postprocess.json"
    pc = PostConfig(**json.loads(pc_file.read_text())) if pc_file.exists() else PostConfig()
    preds = kept_oof(meta, paths, tags, pc, paths.weights / "rescorer.pkl")
    obs = [o for o in meta["obs"] if o.stem in preds]

    # ---- per (image, set) statistics
    total, by_fold, by_sets, per_obs = PQStats(), {}, {}, {}
    for o in obs:
        st = PQStats()
        for gt in o.gt_rles:
            st.add(pq_single(preds[o.stem], gt))
        total.add(st)
        per_obs[o.stem] = st
        by_fold.setdefault(meta["folds"][o.stem], PQStats()).add(st)
        by_sets.setdefault(o.n_sets, PQStats()).add(st)
    ious = np.array(total.matched_ious)
    dices = 2 * ious / (1 + ious)
    numbers = {"encoders": tags, "postprocess": pc.to_dict(), "oof": total.summary(),
               "matched_iou_median": float(np.median(ious)) if len(ious) else None,
               "matched_dice_median": float(np.median(dices)) if len(dices) else None,
               "pq_by_fold": {int(k): round(v.pq, 4) for k, v in sorted(by_fold.items())},
               "pq_by_n_sets": {int(k): round(v.pq, 4) for k, v in sorted(by_sets.items())}}
    cv_file = paths.weights / "cv_report.json"
    if cv_file.exists():
        rep = json.loads(cv_file.read_text())
        numbers.update({k: rep[k] for k in ("cv_pq", "keep_all_pq", "oracle_pq", "tau") if k in rep})

    # ---- IoU / Dice distributions
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, v, name in [(axs[0], ious, "IoU"), (axs[1], dices, "Dice")]:
        ax.hist(v, bins=np.linspace(0.5 if name == "IoU" else 0.66, 1, 26), color=BLUE,
                edgecolor="white", linewidth=1)
        if len(v):
            ax.axvline(np.median(v), color=INK, lw=1, ls="--")
            ax.text(np.median(v), ax.get_ylim()[1] * 0.95, f" median {np.median(v):.2f}", color=INK, va="top")
        ax.set_xlabel(f"matched-pair {name}")
        ax.set_ylabel("pairs")
    axs[0].set_title("Matched filaments: IoU")
    axs[1].set_title("Matched filaments: Dice")
    fig.savefig(a.out / "iou_dice.png")
    plt.close(fig)

    # ---- error counts
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
    s = total.summary()
    for ax, keys, title in [(axs[0], ["TP", "FP", "FN"], "Detections (pooled over sets)"),
                            (axs[1], ["one_to_many", "many_to_one"], "Fragmentation and merging")]:
        vals = [s[k] for k in keys]
        bars = ax.bar([k.replace("_", "-") for k in keys], vals, color=BLUE, width=0.55)
        ax.bar_label(bars, labels=[str(v) for v in vals], color=INK, padding=2)
        ax.set_ylim(0, max(vals + [1]) * 1.18)
        ax.set_title(title)
        ax.set_ylabel("count")
        ax.grid(axis="x", visible=False)
    fig.savefig(a.out / "errors.png")
    plt.close(fig)

    # ---- PQ by group
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, d, xl in [(axs[0], by_fold, "fold"), (axs[1], by_sets, "annotation sets per image")]:
        ks = sorted(d)
        bars = ax.bar([str(k) for k in ks], [d[k].pq for k in ks], color=BLUE, width=0.55)
        ax.bar_label(bars, labels=[f"{d[k].pq:.3f}" for k in ks], color=INK, padding=2)
        ax.set_xlabel(xl)
        ax.set_ylabel("PQ")
        ax.set_ylim(0, max([d[k].pq for k in ks] + [0.01]) * 1.2)
        ax.grid(axis="x", visible=False)
    axs[0].set_title("Out-of-fold PQ per fold")
    axs[1].set_title("Out-of-fold PQ by annotator count")
    fig.savefig(a.out / "pq_by_group.png")
    plt.close(fig)

    # ---- tau curve
    if cv_file.exists() and rep.get("curve"):
        t, q = zip(*rep["curve"])
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        ax.plot(t, q, color=BLUE, lw=2)
        ax.axvline(rep["tau"], color=INK, lw=1, ls="--")
        ax.text(rep["tau"], min(q), f" tau = {rep['tau']:.2f}", color=INK, va="bottom")
        ax.set_xlabel("rescorer threshold tau")
        ax.set_ylabel("OOF PQ")
        ax.set_title("Keep threshold")
        fig.savefig(a.out / "tau_curve.png")
        plt.close(fig)

    # ---- preprocessing
    o = obs[0]
    img = read_gray(o.image_path)
    planes, _ = make_planes(img, a.img_size)
    fig, axs = plt.subplots(1, 4, figsize=(9, 2.5))
    for ax, im, t in zip(axs, [img] + [planes[..., i] for i in range(3)],
                         ["H-alpha", "contrast", "intensity", "radius"]):
        ax.imshow(im, cmap="gray")
        ax.set_title(t)
        bare(ax)
    fig.savefig(a.out / "preprocess.png")
    plt.close(fig)

    # ---- OOF overlays: full disk + zoom on the largest annotated filament, for the
    #      median-PQ busy image and the best-scoring image with three annotator sets
    busy = [o for o in obs if max(len(g) for g in o.gt_rles) >= 8] or obs
    ranked = sorted(busy, key=lambda o: per_obs[o.stem].pq)
    picks = [ranked[len(ranked) // 2]] + [o for o in ranked[::-1] if o.n_sets == 3][:1]
    for k, o in enumerate(picks):
        img = read_gray(o.image_path)
        allg = [r for g in o.gt_rles for r in g]
        x, y, w, h = mask_utils.toBbox(allg[int(np.argmax(mask_utils.area(allg)))])
        half = max(200, int(max(w, h) * 0.8))
        cx, cy = int(x + w / 2), int(y + h / 2)
        fig, axs = plt.subplots(1, 2, figsize=(8, 4.2))
        for ax, zoom in zip(axs, (False, True)):
            ax.imshow(img, cmap="gray")
            for gt in o.gt_rles:
                contours(ax, gt, BLUE, 0.6 if not zoom else 1.2)
            contours(ax, preds[o.stem], ORANGE, 0.8 if not zoom else 1.6)
            if zoom:
                ax.set_xlim(cx - half, cx + half)
                ax.set_ylim(cy + half, cy - half)
            bare(ax)
        fig.suptitle(f"{o.stem}: {o.n_sets} annotator set(s), out-of-fold PQ {per_obs[o.stem].pq:.2f} "
                     "(blue = annotators, orange = prediction)", fontsize=8)
        fig.savefig(a.out / f"overlay_val_{k}.png")
        plt.close(fig)

    # ---- test overlays
    if a.submission and a.submission.exists():
        sub = read_submission(a.submission)
        tests = dict(list_test(a.data))
        stems = [s for s in sub if s in tests][:3]
        fig, axs = plt.subplots(1, len(stems), figsize=(4 * len(stems), 4), squeeze=False)
        for ax, stem in zip(axs[0], stems):
            ax.imshow(read_gray(tests[stem]), cmap="gray")
            for c in sub[stem]:
                m = decode(c).astype(np.uint8)
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cc in cs:
                    cc = cc[:, 0, :]
                    ax.plot(np.append(cc[:, 0], cc[0, 0]), np.append(cc[:, 1], cc[0, 1]), color=ORANGE, lw=0.9)
            ax.set_title(f"{stem}: {len(sub[stem])} filaments", fontsize=8)
            bare(ax)
        fig.savefig(a.out / "overlay_test.png")
        plt.close(fig)
        numbers["test"] = {"filaments": sum(len(v) for v in sub.values()), "images_with_predictions": len(sub)}

    (a.out / "figures.json").write_text(json.dumps(numbers, indent=2, default=str))
    write_tex_macros(numbers, a.out.parent / "numbers.tex")
    print(json.dumps(numbers, indent=2, default=str))


if __name__ == "__main__":
    main()
