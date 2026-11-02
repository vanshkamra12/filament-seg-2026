"""Local CPU: Lovasz fine-tuned convnext_tiny in place of / next to the original (rescorer CV PQ)."""
import sys, json
sys.path.insert(0, 'src')
from pathlib import Path
from filament import pipeline as P
from filament.config import Paths, PostConfig
paths = Paths(data_root=Path('work/data/raw/MAGFiLO_1.0_Kaggle_2026'), work=Path('work'), weights=Path('/tmp/w'))
meta = P.prepare(paths, 256)
L = "tu-convnext_tiny-lov"
base = dict(t_high=0.8, t_low=0.2, join_px=0, min_area=250, t_core=0.45)
cands = {
    "lov alone": {L: 1.0},
    "cnx alone (ref)": {"tu-convnext_tiny": 1.0},
    "5fam, lov replaces cnx": {"efficientnet-b3": 0.3, "resnet34": 0.15, L: 0.3, "mit_b2": 0.25},
    "5fam, lov 0.4": {"efficientnet-b3": 0.25, "resnet34": 0.1, L: 0.4, "mit_b2": 0.25},
    "5fam + both cnx": {"efficientnet-b3": 0.25, "resnet34": 0.1, "tu-convnext_tiny": 0.2, L: 0.2, "mit_b2": 0.25},
}
res = {}
for name, w in cands.items():
    for tc in (0.45, 0.5):
        _, info = P.fit_rescorer(meta, paths, list(w), PostConfig(**{**base, "t_core": tc}, family_weights=w), workers=4)
        res[f"{name} t_core {tc}"] = (info['cv_pq'], info['exact_cv'])
        print(f"{name} t_core {tc}", round(info['cv_pq'], 4), info['exact_cv'], flush=True)
json.dump(res, open('work/exp_lovasz.json', 'w'), indent=1)
