"""Tests for the LOSO ensemble building blocks (src/models/beat_vote.py, rhythm_tracker.gate_series)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from src.models.rhythm_tracker import CONTEXT, FS, enhance_series, gate_series  # noqa: E402

PARAMS = {"kind": "tracker", "s": 0.03, "mu": 3.0, "eps": 0.0}


def _pulses(n_s=40.0, rr=0.8, amp=4.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(n_s * FS)
    y = rng.normal(0, 1, n)
    beats = np.arange(int(0.3 * FS), n - 50, int(rr * FS))
    t = np.arange(n)
    for b in beats:
        y += amp * np.exp(-0.5 * ((t - b) / 3.0) ** 2)
    return y, beats


def test_gate_series_matches_enhance_series():
    y, _ = _pulses()
    g = gate_series(y, CONTEXT, PARAMS)
    assert g.shape == (len(y) - CONTEXT,) and np.all((g >= 0) & (g <= 1))
    assert np.allclose(enhance_series(y, CONTEXT, PARAMS), y[CONTEXT:] * g)


from src.models.beat_vote import detect_beats, score_subject, vote  # noqa: E402


def test_detect_beats_on_clean_pulses():
    y, beats = _pulses(seed=1)
    g = gate_series(y, CONTEXT, PARAMS)
    seg = y[CONTEXT:]
    loc = beats[beats >= CONTEXT] - CONTEXT
    det = detect_beats(seg, g)
    assert abs(len(det) - len(loc)) <= 1
    d = np.array([np.min(np.abs(loc - x)) for x in det])
    assert np.mean(d <= 5) > 0.9
    assert np.all(np.diff(det) >= int(0.33 * FS) - 1)


def test_detect_beats_empty_gate():
    assert detect_beats(np.zeros(1000), np.zeros(1000)).size == 0


def test_vote_majority_indeterminate_and_singletons():
    tau = 10                                                          # samples (20 ms)
    m = [np.array([100, 600, 1100]), np.array([102, 605, 1180]), np.array([98, 598, 1050]),
         np.array([101, 700]), np.array([99, 1500])]
    det, ind = vote(m, tau, min_votes=3)
    assert 100 in det or 101 in det                                   # 5 models agree at ~100
    assert any(abs(x - 601) <= 4 for x in det)                         # 3 models agree at ~600
    assert not any(abs(x - 1100) <= 60 for x in det)                   # spread > tau around 1100 → not determinate
    assert 1500 not in det and 700 not in det                          # single proposals → never determinate
    assert len(ind) >= 1
    det2, _ = vote(m, tau, min_votes=5)
    assert len(det2) == 1


def test_vote_one_vote_per_model():
    m = [np.array([100, 104]), np.array([102]), np.array([500])]
    det, ind = vote(m, 10, min_votes=3)
    assert det.size == 0                                              # only 2 distinct models near 100


def test_score_subject():
    r = np.array([0, 400, 800, 1200, 1600])                           # interior beats: 400, 800, 1200
    s = score_subject(np.array([405, 815, 1500]), r)                  # errors 10 and 30 ms; 1500 lies in no interior interval
    assert s["n_beats"] == 3 and s["n_answered"] == 2
    assert s["coverage"] == pytest.approx(2 / 3)
    assert s["acc50"] == pytest.approx(1.0) and s["median_ms"] == pytest.approx(20.0)
    s2 = score_subject(np.array([405, 420, 815]), r)                  # 420: extra answer in the same interval
    assert s2["spurious"] == pytest.approx(1 / 3)
    s3 = score_subject(np.array([], int), r)
    assert s3["coverage"] == 0 and np.isnan(s3["acc50"])


def test_solve_torch_equals_pooled_solve():
    import torch
    from pooled_decoder import solve
    from loso_ensemble import solve_torch
    rng = np.random.default_rng(0)
    D, n = 40, 5000
    X = rng.standard_normal((n, D)); y = X @ rng.standard_normal(D) + rng.standard_normal(n)
    st = {"XtX": X.T @ X, "Xty": X.T @ y, "sx": X.sum(0), "sy": float(y.sum()), "syy": float((y * y).sum()), "n": n}
    w_ref, _ = solve(st, 0.1)
    w = solve_torch(torch.as_tensor(st["XtX"]), st["Xty"], st["sx"], st["sy"], n, 0.1, torch.device("cpu"))
    assert np.allclose(w, w_ref, rtol=1e-8, atol=1e-10)


def test_group_split_deterministic_and_partition():
    from loso_ensemble import group_split
    others = [f"P{i:03d}" for i in range(1, 54)]
    g1 = group_split(others, "P099", 3, 5)
    g2 = group_split(others, "P099", 3, 5)
    assert g1 == g2 and len(g1) == 5 and sorted(sum(g1, [])) == sorted(others)
    assert {len(x) for x in g1} <= {10, 11}
    assert group_split(others, "P099", 4, 5) != g1


def test_summary_ci_on_fake_results(tmp_path):
    import json as _json
    from loso_summary import summarise
    rng = np.random.default_rng(0)
    subj = {}
    for s in ("P001", "P002", "P003"):
        rep = lambda: {str(t): {"coverage": float(rng.uniform(0.3, 0.9)), "acc50": float(rng.uniform(0.6, 0.95)),
                                "median_ms": 10.0, "spurious": 0.05, "n_answered": 50, "n_indeterminate": 5}
                       for t in (10, 20, 30, 50, 100)}
        subj[s] = {"reference": {"coverage": 0.95, "acc50": 0.6, "median_ms": 20.0, "spurious": 0.1, "argmax_acc50": 0.55},
                   "reps": [rep() for _ in range(10)]}
    out = summarise({"subjects": subj, "params": {"taus_ms": [10, 20, 30, 50, 100]}})
    r = out["tau"]["20"]
    assert 0 < r["coverage"]["mean"] < 100 and r["acc50"]["ci95"][0] <= r["acc50"]["mean"] <= r["acc50"]["ci95"][1]
    assert out["reference"]["acc50"] == pytest.approx(60.0)


def test_vote_is_monotone_when_an_extra_model_chains_in():
    tau = 10
    base = [np.array([100]), np.array([102]), np.array([104])]
    det, _ = vote(base, tau, min_votes=3)
    assert len(det) == 1 and det[0] == 102
    det2, ind2 = vote(base + [np.array([113])], tau, min_votes=3)      # 4th model chained within tau of 104
    assert len(det2) == 1 and det2[0] == 102 and ind2.size == 0


def test_summary_all_nan_tau_and_subject_ci():
    from loso_summary import summarise
    rep = lambda acc: {str(t): {"coverage": 0.0 if acc is None else 0.5, "acc50": float("nan") if acc is None else acc,
                                "median_ms": float("nan") if acc is None else 10.0, "spurious": float("nan"),
                                "n_answered": 0 if acc is None else 10, "n_indeterminate": 3} for t in (10, 20)}
    subj = {s: {"reference": {"coverage": 0.9, "acc50": 0.6, "median_ms": 20.0, "spurious": 0.1, "argmax_acc50": 0.5},
                "reps": [rep(None) for _ in range(3)]} for s in ("P001", "P002")}
    out = summarise({"subjects": subj, "params": {"taus_ms": [10, 20]}})
    assert np.isnan(out["tau"]["10"]["acc50"]["mean"]) and out["tau"]["10"]["coverage"]["mean"] == 0.0
    subj["P001"]["reps"] = [rep(0.8) for _ in range(3)]
    subj["P002"]["reps"] = [rep(0.6) for _ in range(3)]
    out = summarise({"subjects": subj, "params": {"taus_ms": [10, 20]}})
    assert out["tau"]["20"]["acc50"]["over_subjects"]["mean"] == pytest.approx(70.0)
    assert out["tau"]["20"]["acc50"]["over_subjects"]["n"] == 2


def test_cv5_cw7_vote_eval_subject_on_synthetic(tmp_path, monkeypatch):
    import cv5_cw7_vote as V
    rng = np.random.default_rng(3)
    T = 300 * FS
    start = int(0.7 * T)
    rp = np.arange(150, T, 400)
    data = tmp_path / "data"; work = tmp_path / "work"
    os.makedirs(data); os.makedirs(work / "yhat")
    np.save(data / "P001_rpeaks.npy", rp)
    t = np.arange(start - CONTEXT, T)
    def yhat(noise):
        y = rng.normal(0, noise, t.size)
        for r in rp[rp >= start - CONTEXT]:
            y += 4 * np.exp(-0.5 * ((t - r) / 3.0) ** 2)
        return y.astype(np.float32)
    np.savez(work / "yhat" / "P001.npz", fold=0, start=start, T=T, **{n: yhat(1.0) for n in V.NAMES})
    monkeypatch.setattr(V, "DATA", str(data)); monkeypatch.setattr(V, "WORK", str(work))
    sid, res = V.eval_subject("P001")
    assert sid == "P001" and len(res["reps"]) == 1 and set(res["reps"][0]) >= {"20", "single_models"}
    r20 = res["reps"][0]["20"]
    assert r20["coverage"] > 0.8 and r20["acc50"] > 0.9 and res["reference"]["acc50"] > 0.9
    assert os.path.exists(work / "eval" / "P001.json")
