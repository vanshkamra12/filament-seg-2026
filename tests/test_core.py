"""Checks that need no competition data:  python -m pytest -q tests"""
import numpy as np
import pytest

from filament.config import PostConfig
from filament.metrics import pq_dataset, pq_single
from filament.postprocess import candidate_rles, candidates
from filament.preprocess import fit_disk, make_planes
from filament.rescorer import CandidateTable, candidate_targets, pq_of
from filament.rle import decode, encode, read_submission, validate_submission, write_submission


def _rle(m):
    r = encode(m)
    r["counts"] = r["counts"].encode()
    return r


def test_rle_roundtrip_is_not_transposed():
    m = np.zeros((2048, 2048), bool)
    m[10:20, 100:400] = True  # deliberately asymmetric
    assert np.array_equal(decode(encode(m)["counts"]), m)


def test_submission_roundtrip(tmp_path):
    m = np.zeros((2048, 2048), bool)
    m[5:50, 5:9] = True
    c = encode(m)["counts"]
    write_submission([("A", c), ("A", c), ("B", c)], tmp_path / "s.csv")
    sub = read_submission(tmp_path / "s.csv")
    assert len(sub["A"]) == 2 and len(sub["B"]) == 1
    rep = validate_submission(tmp_path / "s.csv", ["A", "B", "C"])
    assert rep["rows"] == 3 and rep["images_without_predictions"] == 1


def test_pq_hand_cases():
    gt = np.zeros((2048, 2048), bool); gt[0:10, 0:10] = True
    half = np.zeros_like(gt); half[0:10, 0:6] = True          # IoU 0.6 -> TP
    small = np.zeros_like(gt); small[0:10, 0:4] = True        # IoU 0.4 -> FP + FN
    s = pq_single([_rle(half)], [_rle(gt)])
    assert s.tp == 1 and abs(s.pq - 0.6) < 1e-9
    s = pq_single([_rle(small)], [_rle(gt)])
    assert s.tp == 0 and s.fp == 1 and s.fn == 1 and s.pq == 0
    assert pq_single([], [_rle(gt)]).fn == 1


def test_bookkeeping_equals_exact_pq():
    rng = np.random.default_rng(0)
    gts, preds = [], []
    for i in range(6):
        g = np.zeros((2048, 2048), bool); g[i * 100:i * 100 + 40, 0:40] = True
        gts.append(_rle(g))
        p = np.zeros_like(g); w = int(rng.integers(10, 40)); p[i * 100:i * 100 + 40, 0:w] = True
        preds.append(_rle(p))
    sets = [gts, gts[:4]]
    s, t = candidate_targets(preds, sets)
    tab = CandidateTable(np.zeros((6, 1)), s, np.full(6, 2), t, np.zeros(6, int), np.array(["a"] * 6, object),
                         sum(len(x) for x in sets))
    keep = s / 2 > 0.25
    exact = pq_dataset({"a": [p for p, k in zip(preds, keep) if k]}, {"a": sets}).pq
    assert abs(pq_of(keep, tab) - exact) < 1e-9


def test_candidates_join_fragments():
    prob = np.zeros((2048, 2048), np.float32)
    prob[100:110, 100:150] = 0.9
    prob[100:110, 155:200] = 0.9  # 5 px gap
    assert len(candidates(prob, PostConfig(join_px=0, min_area=10))) == 2
    assert len(candidates(prob, PostConfig(join_px=6, min_area=10))) == 1
    assert len(candidate_rles(candidates(prob, PostConfig(join_px=6, min_area=10)))) == 1


def test_disk_fit_and_planes():
    yy, xx = np.mgrid[0:2048, 0:2048]
    img = np.where(np.hypot(xx - 1000, yy - 1040) < 900, 160, 3).astype(np.uint8)
    d = fit_disk(img)
    assert abs(d.cx - 1000) < 8 and abs(d.cy - 1040) < 8 and abs(d.r - 900) < 10
    planes, _ = make_planes(img, 256)
    assert planes.shape == (256, 256, 3) and np.isfinite(planes).all()


def test_fast_tuning_iou_equals_exact():
    from filament.data import Observation
    from filament.pipeline import _gt_label_maps, _sum_matched_iou
    rng = np.random.default_rng(1)
    prob = np.zeros((2048, 2048), np.float32)
    sets = [[], []]
    for i in range(8):
        y, x = 100 + 200 * i, int(rng.integers(100, 1500))
        prob[y:y + 30, x:x + int(rng.integers(40, 200))] = 0.9
        for s in sets:
            g = np.zeros((2048, 2048), bool)
            g[y + int(rng.integers(-5, 6)):y + 30, x:x + int(rng.integers(30, 220))] = True
            s.append(_rle(g))
    cands = candidates(prob, PostConfig(join_px=0, min_area=10))
    exact = candidate_targets(candidate_rles(cands), sets)[0].sum()
    fast = _sum_matched_iou(cands, _gt_label_maps(Observation("x", None, sets)))
    assert abs(exact - fast) < 1e-9
