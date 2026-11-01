"""Local CPU experiment: multi-level candidates + rescorer + greedy disjoint selection.

Hypothesis: a single hysteresis level merges touching filaments (282 GT merges) and makes
masks too big; candidates from higher levels are subsets that can split / tighten them.
The rescorer scores every candidate of every level (target: mean matched IoU over the
annotation sets, as now); per image, candidates are taken greedily by predicted score,
skipping any that overlaps an accepted one by more than OVL of its area (overlapping pixels
are removed, so the final masks are disjoint). Exact pooled PQ, out-of-fold by week fold.
"""
import sys, json, time
import numpy as np
sys.path.insert(0, 'src')
from pathlib import Path
from filament import pipeline as P
from filament.config import Paths, PostConfig
from filament.data import read_gray
from filament.metrics import pq_dataset
from filament.postprocess import candidates, candidate_rles, features, upsample, to_full_mask, label_low, select
from filament.rescorer import Rescorer, candidate_targets
from filament.rle import encode

paths = Paths(data_root=Path('work/data/raw/MAGFiLO_1.0_Kaggle_2026'), work=Path('work'), weights=Path('/tmp/w'))
meta = P.prepare(paths, 256)
W = {"efficientnet-b3": 0.3, "resnet34": 0.15, "tu-convnext_tiny": 0.3, "mit_b2": 0.25}
LEVELS = [dict(t_low=0.2, t_core=0.45, t_high=0.8), dict(t_low=0.35, t_core=0.5, t_high=0.8),
          dict(t_low=0.5, t_core=0.6, t_high=0.85), dict(t_low=0.65, t_core=0.7, t_high=0.9)]
if len(sys.argv) > 1:
    LEVELS = LEVELS[:int(sys.argv[1])]
OBS = meta['obs']


def rows(i):
    """-> list of (level, features, sum_iou, cand, rle, parent index or -1)."""
    o = OBS[i]
    prob = upsample(P.oof_prob(o.stem, paths, list(W), W))
    img = read_gray(o.image_path)
    out, prev_labels, prev_map = [], None, {}
    for li, lv in enumerate(LEVELS):
        pc = PostConfig(join_px=0, min_area=250, family_weights=W, **lv)
        labels, _ = label_low(prob, pc.t_low, 0)
        cands = select(prob, labels, pc)
        cur_map = {}
        if cands:
            f = features(prob, cands, img, meta['disks'][o.stem], pc)
            rles = candidate_rles(cands)
            s, t = candidate_targets(rles, o.gt_rles)
            for c, fr, si, r in zip(cands, f, s, rles):
                sl, core = c
                yy, xx = np.argwhere(core)[0]
                gy, gx = yy + sl[0].start, xx + sl[1].start
                par = prev_map.get(int(prev_labels[gy, gx]), -1) if prev_labels is not None else -1
                cur_map[int(labels[gy, gx])] = len(out)
                out.append((li, np.append(fr, li), si, c, r, par))
        prev_labels, prev_map = labels, cur_map
    return out


t0 = time.time()
R = P._pool_map(rows, list(range(len(OBS))), 4)
print(f'candidates built in {time.time() - t0:.0f}s', flush=True)
X, y, g, img_idx, lev = [], [], [], [], []
for i, (o, rr) in enumerate(zip(OBS, R)):
    for li, fr, si, c, r, par in rr:
        X.append(fr); y.append(si / o.n_sets); g.append(meta['folds'][o.stem]); img_idx.append(i); lev.append(li)
X, y, g, img_idx, lev = map(np.asarray, (X, y, g, img_idx, lev))
print('candidates per level', np.bincount(lev), flush=True)
resc = Rescorer()
pred = np.zeros(len(y))
for k in np.unique(g):
    m = resc._new().fit(X[g != k], y[g != k])
    pred[g == k] = m.predict(X[g == k])

gts = {o.stem: o.gt_rles for o in OBS}
offs = np.cumsum([0] + [len(r) for r in R])


def select_image(i, tau, ovl):
    rr = R[i]
    p = pred[offs[i]:offs[i + 1]]
    order = np.argsort(-p)
    taken = np.zeros((2048, 2048), bool)
    out = []
    for j in order:
        if p[j] <= tau:
            break
        sl, core = rr[j][3]
        a = core.sum()
        inter = (taken[sl] & core).sum()
        if inter > ovl * a:
            continue
        m = core & ~taken[sl]
        if m.sum() < 250:
            continue
        taken[sl] |= m
        e = encode(to_full_mask(sl, m))
        e['counts'] = e['counts'].encode('ascii')
        out.append(e)
    return out


def select_tree(i, tau):
    """Keep the set of disjoint candidates maximising sum(pred - tau) over the containment tree."""
    rr = R[i]
    p = pred[offs[i]:offs[i + 1]] - tau
    kids = {j: [] for j in range(len(rr))}
    for j, row in enumerate(rr):
        if row[5] >= 0:
            kids[row[5]].append(j)
    best = {}
    def val(j):
        cs = sum(val(k)[0] for k in kids[j])
        v = max(p[j], cs, 0.0)
        best[j] = 'self' if v == p[j] and p[j] > 0 and p[j] >= cs else ('kids' if cs > 0 else 'none')
        return v, best[j]
    roots = [j for j, row in enumerate(rr) if row[5] < 0]
    for j in roots:
        val(j)
    out = []
    def collect(j):
        if best[j] == 'self':
            out.append(rr[j][4])
        elif best[j] == 'kids':
            for k in kids[j]:
                collect(k)
    for j in roots:
        collect(j)
    return out


res = {}
for tau in (0.18, 0.2, 0.22, 0.24, 0.26):
    preds = {o.stem: select_tree(i, tau) for i, o in enumerate(OBS)}
    s = pq_dataset(preds, gts).summary()
    res[f'tree tau {tau}'] = s
    print(f'levels {len(LEVELS)} tree tau {tau}: {s}', flush=True)
json.dump(res, open(f'work/exp_multilevel_tree_{len(LEVELS)}.json', 'w'), indent=1)
