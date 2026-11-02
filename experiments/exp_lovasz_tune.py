"""Local CPU: thresholds re-tuned for the Lovasz-fine-tuned convnext_tiny (its probabilities are sharper)."""
import sys, json
sys.path.insert(0, 'src')
from pathlib import Path
from filament import pipeline as P
from filament.config import Paths
paths = Paths(data_root=Path('work/data/raw/MAGFiLO_1.0_Kaggle_2026'), work=Path('work'), weights=Path('/tmp/w'))
meta = P.prepare(paths, 256)
L = "tu-convnext_tiny-lov"
grid = {"t_low": [0.2, 0.3, 0.4, 0.5], "t_high": [0.6, 0.8, 0.9], "join_px": [0, 4], "t_core": [0.3, 0.4, 0.5, 0.6],
        "min_area": [150, 250]}
for name, fams, blends in [("lov alone", [L], None),
                           ("5fam lov", ["efficientnet-b3", "resnet34", L, "mit_b2"],
                            [{"efficientnet-b3": 0.3, "resnet34": 0.15, L: 0.3, "mit_b2": 0.25},
                             {"efficientnet-b3": 0.25, "resnet34": 0.1, L: 0.4, "mit_b2": 0.25}])]:
    pc, results = P.tune_postprocess(meta, paths, fams, grid=grid, n_images=300, blends=blends, rerank=4, workers=4,
                                     log=lambda m: print(m, flush=True))
    print("RESULT", name, results[0][0], pc.to_dict(), flush=True)
