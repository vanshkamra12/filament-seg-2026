"""Local CPU: compare probability-space vs logit-space / geometric blends of the 5 families
(rescorer CV PQ at the 5-family settings)."""
import sys, json, time, numpy as np
sys.path.insert(0, 'src')
from pathlib import Path
from filament import pipeline as P
from filament.config import Paths, PostConfig
paths = Paths(data_root=Path('work/data/raw/MAGFiLO_1.0_Kaggle_2026'), work=Path('work'), weights=Path('/tmp/w'))
meta = P.prepare(paths, 256)
W = {"efficientnet-b3": 0.3, "resnet34": 0.15, "tu-convnext_tiny": 0.3, "mit_b2": 0.25}
base = dict(t_high=0.8, t_low=0.2, join_px=0, min_area=250, t_core=0.45)
def make(tag, fn):
    out = paths.oof / tag; out.mkdir(exist_ok=True)
    for o in meta['obs']:
        m = {t: np.clip(np.load(paths.oof / t / f'{o.stem}.npy').astype(np.float32), 1e-4, 1 - 1e-4) for t in W}
        np.save(out / f'{o.stem}.npy', fn(m).astype(np.float16))
lg = lambda p: np.log(p / (1 - p))
sig = lambda z: 1 / (1 + np.exp(-z))
res = {}
t0 = time.time()
_, info = P.fit_rescorer(meta, paths, list(W), PostConfig(**base, family_weights=W), workers=4)
res['prob_blend'] = info['cv_pq']; print('prob', info['cv_pq'], time.time() - t0, flush=True)
make('x_logit', lambda m: sig(sum(W[t] * lg(m[t]) for t in W)))
for tl, tc, th in [(0.2, 0.45, 0.8), (0.15, 0.45, 0.8), (0.2, 0.5, 0.85), (0.25, 0.5, 0.8)]:
    pc = PostConfig(**{**base, 't_low': tl, 't_core': tc, 't_high': th})
    _, info = P.fit_rescorer(meta, paths, ['x_logit'], pc, workers=4)
    res[f'logit {tl}/{tc}/{th}'] = info['cv_pq']; print('logit', tl, tc, th, info['cv_pq'], flush=True)
json.dump(res, open('work/exp_blend.json', 'w'), indent=1)
