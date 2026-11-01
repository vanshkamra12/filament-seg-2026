"""PQ rescorer: decides which candidate filaments to keep.

Because candidates are disjoint and matches need IoU > 0.5, each candidate's
contribution to pooled PQ is independent of the others:

    PQ(kept) = sum_kept(sum of matched IoUs) / (0.5 * sum_kept(n_sets) + 0.5 * G)

where G is the number of ground-truth filaments over all annotation sets. So the best
policy is to keep a candidate when its expected mean matched IoU (over annotation sets)
is above a threshold tau, and that threshold can be chosen exactly on out-of-fold data.
A gradient-boosted regressor predicts the expected mean matched IoU from shape and
probability features.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .metrics import iou_matrix, match


@dataclass
class CandidateTable:
    X: np.ndarray            # features
    sum_iou: np.ndarray      # sum over annotation sets of the matched IoU (0 if unmatched)
    n_sets: np.ndarray       # annotation sets of the candidate's image
    n_tp: np.ndarray         # number of sets in which the candidate is a true positive
    group: np.ndarray        # CV fold of the candidate's image
    stem: np.ndarray         # image of the candidate
    G: int                   # ground-truth filaments over all images and sets

    @property
    def y(self) -> np.ndarray:
        return self.sum_iou / np.maximum(self.n_sets, 1)


def candidate_targets(cand_rles: list, gt_sets: list[list]) -> tuple[np.ndarray, np.ndarray]:
    """Per candidate: (sum of matched IoUs over sets, number of sets matched)."""
    s = np.zeros(len(cand_rles))
    t = np.zeros(len(cand_rles), dtype=np.int32)
    for gt in gt_sets:
        for p, _, v in match(iou_matrix(cand_rles, gt)):
            s[p] += v
            t[p] += 1
    return s, t


def pq_of(keep: np.ndarray, tab: CandidateTable) -> float:
    den = 0.5 * tab.n_sets[keep].sum() + 0.5 * tab.G
    return float(tab.sum_iou[keep].sum() / den) if den else 0.0


def best_tau(pred: np.ndarray, tab: CandidateTable, grid=None) -> tuple[float, float, list]:
    grid = np.round(np.arange(0.0, 0.61, 0.01), 2) if grid is None else grid
    curve = [(float(t), pq_of(pred > t, tab)) for t in grid]
    t, pq = max(curve, key=lambda c: c[1])
    return t, pq, curve


class Rescorer:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.model = None
        self.tau = 0.22

    def _new(self):
        # shallow trees: +0.002 out-of-fold PQ over 31 leaves / 30 per leaf (same with 18 or 30 features)
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
                                             min_samples_leaf=80, l2_regularization=1.0,
                                             random_state=self.seed)

    def oof_predict(self, tab: CandidateTable) -> np.ndarray:
        """Predictions where each fold's candidates are scored by a model fit on the others."""
        pred = np.zeros(len(tab.y))
        for g in np.unique(tab.group):
            tr, va = tab.group != g, tab.group == g
            m = self._new().fit(tab.X[tr], tab.y[tr])
            pred[va] = m.predict(tab.X[va])
        return pred

    def fit(self, tab: CandidateTable) -> dict:
        """Choose tau on out-of-fold predictions, then fit on everything."""
        oof = self.oof_predict(tab)
        self.tau, pq, curve = best_tau(oof, tab)
        self.model = self._new().fit(tab.X, tab.y)
        self.table = (tab.X, tab.y)
        return {"tau": self.tau, "cv_pq": pq, "keep_all_pq": pq_of(np.ones(len(oof), bool), tab),
                "oracle_pq": pq_of(tab.y > 0, tab), "curve": curve, "oof_pred": oof}

    def keep(self, X: np.ndarray) -> np.ndarray:
        if self.model is None or len(X) == 0:
            return np.ones(len(X), bool)
        return self.model.predict(X) > self.tau

    def save(self, path: Path) -> None:
        """Pickle plus the (small) training table, so the model can be refitted when the pickle
        does not load under another scikit-learn version."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "tau": self.tau, "seed": self.seed}, f)
        if getattr(self, "table", None) is not None:
            save_table(path, *self.table, self.tau, self.seed)

    @classmethod
    def load(cls, path: Path) -> "Rescorer":
        try:
            with open(path, "rb") as f:
                d = pickle.load(f)
            r = cls(d["seed"])
            r.model, r.tau = d["model"], d["tau"]
            return r
        except (ImportError, AttributeError, ValueError, TypeError) as e:
            t = np.load(table_path(path))
            print(f"rescorer pickle not loadable here ({type(e).__name__}); refitting from {table_path(path).name}")
            r = cls(int(t["seed"]))
            r.model, r.tau = r._new().fit(t["X"], t["y"]), float(t["tau"])
            return r


def table_path(path: Path) -> Path:
    return Path(path).with_name(Path(path).stem + "_table.npz")


def save_table(path: Path, X: np.ndarray, y: np.ndarray, tau: float, seed: int = 0) -> None:
    np.savez_compressed(table_path(path), X=X.astype(np.float32), y=y.astype(np.float32), tau=tau, seed=seed)
