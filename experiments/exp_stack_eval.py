"""Local CPU: rescorer CV PQ of the stack family alone and blended with the 5-family blend."""
import sys, json
sys.path.insert(0, 'src')
from pathlib import Path
from filament import pipeline as P
from filament.config import Paths, PostConfig
paths = Paths(data_root=Path('work/data/raw/MAGFiLO_1.0_Kaggle_2026'), work=Path('work'), weights=Path('/tmp/w'))
meta = P.prepare(paths, 256)
W = {"efficientnet-b3": 0.3, "resnet34": 0.15, "tu-convnext_tiny": 0.3, "mit_b2": 0.25}
fams = list(W) + ["stack"]
res = {}
for s in (1.0, 0.7, 0.5):
    w = {**{k: v * (1 - s) for k, v in W.items()}, "stack": s}
    for tl, tc, th in [(0.2, 0.45, 0.8), (0.2, 0.4, 0.7), (0.25, 0.5, 0.8), (0.15, 0.4, 0.7)]:
        pc = PostConfig(t_low=tl, t_core=tc, t_high=th, join_px=0, min_area=250, family_weights=w)
        _, info = P.fit_rescorer(meta, paths, fams, pc, workers=4)
        res[f"stack {s} {tl}/{tc}/{th}"] = (info['cv_pq'], info['exact_cv'])
        print(f"stack {s} {tl}/{tc}/{th}", round(info['cv_pq'], 4), info['exact_cv'], flush=True)
json.dump(res, open('work/exp_stack_eval.json', 'w'), indent=1)
