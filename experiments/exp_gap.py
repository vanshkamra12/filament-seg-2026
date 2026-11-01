"""Local CPU: out-of-fold PQ split by the number of annotation sets, site and year
(5-family settings), to see which slice could explain the CV (0.446) vs public (0.38) gap."""
import sys, json, collections
import numpy as np
sys.path.insert(0, 'src')
from pathlib import Path
from filament import pipeline as P
from filament.config import Paths, PostConfig
from filament.metrics import pq_dataset
from filament.rescorer import Rescorer
paths = Paths(data_root=Path('work/data/raw/MAGFiLO_1.0_Kaggle_2026'), work=Path('work'), weights=Path('/tmp/w'))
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
obs = meta['obs']
def pq_of(sel):
    g = {o.stem: o.gt_rles for o in obs if sel(o)}
    st = pq_dataset({s: preds[s] for s in g}, g)
    return round(st.pq, 4), len(g)
out = {"all": pq_of(lambda o: True)}
for n in (1, 2, 3):
    out[f"n_sets={n}"] = pq_of(lambda o, n=n: o.n_sets == n)
# multi-set images scored against ONE set (first / random), as if test had one annotator
for which in ("first", "last"):
    g = {o.stem: [o.gt_rles[0 if which == "first" else -1]] for o in obs if o.n_sets > 1}
    out[f"multi-set images vs {which} set only"] = (round(pq_dataset({s: preds[s] for s in g}, g).pq, 4), len(g))
for site in sorted({o.stem[14:] for o in obs}):
    out[f"site {site}"] = pq_of(lambda o, site=site: o.stem[14:] == site)
for yr in sorted({o.stem[:4] for o in obs}):
    out[f"year {yr}"] = pq_of(lambda o, yr=yr: o.stem[:4] == yr)
for k, v in out.items():
    print(k, v)
json.dump(out, open('work/exp_gap.json', 'w'), indent=1)
