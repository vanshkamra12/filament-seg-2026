"""Local CPU: does tu-convnext_small add to the 5-family blend? (rescorer CV PQ)"""
import sys, json
sys.path.insert(0, 'src')
from pathlib import Path
from filament import pipeline as P
from filament.config import Paths, PostConfig
paths = Paths(data_root=Path('work/data/raw/MAGFiLO_1.0_Kaggle_2026'), work=Path('work'), weights=Path('/tmp/w'))
meta = P.prepare(paths, 256)
W = {"efficientnet-b3": 0.3, "resnet34": 0.15, "tu-convnext_tiny": 0.3, "mit_b2": 0.25}
base = dict(t_high=0.8, t_low=0.2, join_px=0, min_area=250, t_core=0.45)
res = {}
cands = {"cnxs alone": {"tu-convnext_small": 1.0}}
for s in (0.15, 0.25, 0.35):
    cands[f"blend + cnxs {s}"] = {**{k: v * (1 - s) for k, v in W.items()}, "tu-convnext_small": s}
cands["cnxs replaces cnx-tiny"] = {**W, "tu-convnext_tiny": 0.0, "tu-convnext_small": 0.3}
for name, w in cands.items():
    _, info = P.fit_rescorer(meta, paths, list(w), PostConfig(**base, family_weights=w), workers=4)
    res[name] = (info['cv_pq'], info['exact_cv'])
    print(name, round(info['cv_pq'], 4), info['exact_cv'], flush=True)
json.dump(res, open('work/exp_cnxs.json', 'w'), indent=1)
