"""Panoptic Quality as used by the host, plus the rubric's diagnostics.

PQ = sum(IoU of matched pairs) / (|TP| + 0.5|FP| + 0.5|FN|), a pair matches when
IoU > 0.5 (such a match is unique). Training images carry 1-3 independent annotation
sets; the score is pooled over every (image, annotation set) pair.

Useful identity: if predictions are disjoint, keeping one prediction against n sets adds
the sum of its matched IoUs to the numerator and exactly n/2 to the denominator. A
prediction therefore raises PQ only when its mean matched IoU over the sets exceeds PQ/2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pycocotools import mask as mask_utils


@dataclass
class PQStats:
    iou_sum: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    matched_ious: list = field(default_factory=list)
    one_to_many: int = 0   # GT overlapped (IoU > 0.1) by 2+ predictions: fragmentation
    many_to_one: int = 0   # prediction overlapping 2+ GTs: over-merging

    def add(self, other: "PQStats") -> None:
        self.iou_sum += other.iou_sum
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.matched_ious += other.matched_ious
        self.one_to_many += other.one_to_many
        self.many_to_one += other.many_to_one

    @property
    def pq(self) -> float:
        d = self.tp + 0.5 * self.fp + 0.5 * self.fn
        return self.iou_sum / d if d else 0.0

    @property
    def sq(self) -> float:
        return self.iou_sum / self.tp if self.tp else 0.0

    @property
    def rq(self) -> float:
        d = self.tp + 0.5 * self.fp + 0.5 * self.fn
        return self.tp / d if d else 0.0

    def summary(self) -> dict:
        return {"PQ": round(self.pq, 4), "SQ": round(self.sq, 4), "RQ": round(self.rq, 4),
                "TP": self.tp, "FP": self.fp, "FN": self.fn,
                "one_to_many": self.one_to_many, "many_to_one": self.many_to_one}


def iou_matrix(pred_rles: list, gt_rles: list) -> np.ndarray:
    """IoU between every prediction (rows) and ground truth (cols), exact on RLEs."""
    if not pred_rles or not gt_rles:
        return np.zeros((len(pred_rles), len(gt_rles)), dtype=np.float64)
    return np.asarray(mask_utils.iou(pred_rles, gt_rles, [0] * len(gt_rles)), dtype=np.float64)


def match(iou: np.ndarray, thr: float = 0.5) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching above ``thr`` (unique for thr >= 0.5)."""
    pairs, used_p, used_g = [], set(), set()
    if iou.size == 0:
        return pairs
    order = np.dstack(np.unravel_index(np.argsort(-iou, axis=None), iou.shape))[0]
    for p, g in order:
        v = iou[p, g]
        if v <= thr:
            break
        if p in used_p or g in used_g:
            continue
        used_p.add(p)
        used_g.add(g)
        pairs.append((int(p), int(g), float(v)))
    return pairs


def pq_single(pred_rles: list, gt_rles: list) -> PQStats:
    iou = iou_matrix(pred_rles, gt_rles)
    pairs = match(iou)
    s = PQStats()
    s.tp = len(pairs)
    s.iou_sum = sum(v for _, _, v in pairs)
    s.matched_ious = [v for _, _, v in pairs]
    s.fp = len(pred_rles) - s.tp
    s.fn = len(gt_rles) - s.tp
    if iou.size:
        s.one_to_many = int(((iou > 0.1).sum(axis=0) >= 2).sum())
        s.many_to_one = int(((iou > 0.1).sum(axis=1) >= 2).sum())
    return s


def pq_dataset(preds: dict[str, list], gts: dict[str, list[list]]) -> PQStats:
    """preds: {stem: [pred RLE]}; gts: {stem: [[GT RLE of set 1], [set 2], ...]}.

    Pooled over every (image, annotation set) pair, like the host's self-evaluation.
    """
    total = PQStats()
    for stem, sets in gts.items():
        p = preds.get(stem, [])
        for gt in sets:
            total.add(pq_single(p, gt))
    return total


def dice(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    inter = np.logical_and(pred, gt).sum()
    return float((2 * inter + eps) / (pred.sum() + gt.sum() + eps))
