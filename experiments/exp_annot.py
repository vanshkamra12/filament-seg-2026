"""Local CPU: out-of-fold PQ per annotation-set id digits (image id prefix AABBCC), 5-family settings."""
import sys, json, collections
sys.path.insert(0, 'src')
from pathlib import Path
from filament import pipeline as P
from filament.config import Paths, PostConfig
from filament.metrics import pq_dataset
from filament.rescorer import Rescorer
root = Path('work/data/raw/MAGFiLO_1.0_Kaggle_2026')
paths = Paths(data_root=root, work=Path('work'), weights=Path('/tmp/w'))
meta = P.prepare(paths, 256)
W = {"efficientnet-b3": 0.3, "resnet34": 0.15, "tu-convnext_tiny": 0.3, "mit_b2": 0.25}
pc = PostConfig(t_high=0.8, t_low=0.2, join_px=0, min_area=250, t_core=0.45, family_weights=W)
tab, rles = P.build_table(meta, paths, list(W), pc, workers=4)
r = Rescorer(); info = r.fit(tab)
keep = info['oof_pred'] > r.tau
preds = {s: [] for s in rles}; idx = {s: 0 for s in rles}
for k, s in zip(keep, tab.stem):
    if k: preds[s].append(rles[s][idx[s]])
    idx[s] += 1
d = json.load(open(next((root / 'train').glob('*.json'))))
by = collections.defaultdict(list)
for im in d['images']:
    by[Path(im['file_name']).stem].append(im['id'])
obs = {o.stem: o for o in meta['obs']}
sets = []  # (stem, prefix, gt rles)
for stem, ids in by.items():
    for k, i in enumerate(sorted(ids)):  # same order as load_train
        sets.append((stem, i.split('-')[0], obs[stem].gt_rles[k], obs[stem].n_sets))
out = {}
for name, key in [("AA", lambda p: p[:2]), ("BB", lambda p: p[2:4]), ("CC", lambda p: p[4:]),
                  ("AABB", lambda p: p[:4])]:
    groups = collections.defaultdict(list)
    for s in sets:
        groups[key(s[1])].append(s)
    for gk, items in sorted(groups.items()):
        gts = collections.defaultdict(list)
        for stem, _, g, _ in items:
            gts[stem].append(g)
        st = pq_dataset({s: preds[s] for s in gts}, gts)
        nf = sum(len(g) for _, _, g, _ in items)
        out[f"{name}={gk}"] = {"pq": round(st.pq, 4), "sets": len(items), "filaments_per_set": round(nf / len(items), 1),
                               "single_set_images": sum(1 for it in items if it[3] == 1)}
        print(f"{name}={gk}", out[f"{name}={gk}"], flush=True)
json.dump(out, open('work/exp_annot.json', 'w'), indent=1)
