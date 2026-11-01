"""Local CPU: mask-shape options of select() at the 5-family settings (rescorer CV PQ)."""
import sys, json
sys.path.insert(0, 'src')
from pathlib import Path
from filament import pipeline as P
from filament.config import Paths, PostConfig
paths = Paths(data_root=Path('work/data/raw/MAGFiLO_1.0_Kaggle_2026'), work=Path('work'), weights=Path('/tmp/w'))
meta = P.prepare(paths, 256)
W = {"efficientnet-b3": 0.3, "resnet34": 0.15, "tu-convnext_tiny": 0.3, "mit_b2": 0.25}
base = dict(t_high=0.8, t_low=0.2, join_px=0, min_area=250, t_core=0.45, family_weights=W)
variants = {"base": {}, "fill": {"fill_holes": True}, "close2": {"close_px": 2}, "close4": {"close_px": 4},
            "close4+fill": {"close_px": 4, "fill_holes": True}, "rel0.4": {"rel_core": 0.4},
            "rel0.5": {"rel_core": 0.5}, "rel0.6": {"rel_core": 0.6}, "close8": {"close_px": 8}}
res = {}
for name, v in variants.items():
    _, info = P.fit_rescorer(meta, paths, list(W), PostConfig(**base, **v), workers=4)
    res[name] = (info['cv_pq'], info['exact_cv'])
    print(name, round(info['cv_pq'], 4), info['exact_cv'], flush=True)
json.dump(res, open('work/exp_shape.json', 'w'), indent=1)
