"""Tests for the risk–coverage analysis (spec docs/superpowers/specs/2026-10-26-risk-coverage-design.md)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from src.models.beat_vote import detect_beats, vote, vote_support  # noqa: E402


def _signal(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 1, n)
    g = np.zeros(n)
    for b in range(300, n - 300, 400):
        g[b - 20:b + 20] = np.linspace(0.4, 0.95, 40) if b % 800 else np.linspace(0.3, 0.7, 40)
        y[b + 3] += 8.0
    return y, g


def test_detect_beats_return_conf_same_beats():
    y, g = _signal()
    b = detect_beats(y, g)
    b2, conf = detect_beats(y, g, return_conf=True)
    np.testing.assert_array_equal(b, b2)
    assert conf.shape == b.shape and np.all(conf >= 0.5)


def test_detect_beats_conf_is_gate_at_candidate():
    y = np.zeros(2000); y[1003] = 5.0
    g = np.zeros(2000); g[1000] = 0.8; g[999] = 0.6
    b, conf = detect_beats(y, g, return_conf=True)
    assert b.tolist() == [1003] and conf.tolist() == [0.8]


def test_detect_beats_empty_with_conf():
    b, conf = detect_beats(np.zeros(100), np.zeros(100), return_conf=True)
    assert b.size == 0 and conf.size == 0


def test_vote_support_matches_vote():
    rng = np.random.default_rng(3)
    for trial in range(200):
        base = np.sort(rng.choice(np.arange(0, 20000), 20, replace=False))
        beats = [np.unique(base + rng.integers(-30, 31, base.size))[: rng.integers(5, 21)] for _ in range(5)]
        tau = float(rng.choice([5, 10, 25, 50]))
        ans, n, span = vote_support(beats, tau)
        assert ans.shape == n.shape == span.shape
        for k in range(1, 6):
            det, ind = vote(beats, tau, k)
            np.testing.assert_array_equal(np.sort(ans[n >= k]), np.sort(det))
            assert len(ind) == int((n < k).sum())


def test_vote_support_empty():
    ans, n, span = vote_support([np.zeros(0, int)] * 5, 10.0)
    assert ans.size == n.size == span.size == 0


def test_yext_beats_return_conf():
    from cv5_cw7_vote import yext_beats
    from src.models.rhythm_tracker import CONTEXT, FS
    rng = np.random.default_rng(0)
    n = 40 * FS
    t = np.arange(n)
    y = rng.normal(0, 1, n)
    for b in range(150, n - 50, 400):
        y += 4.0 * np.exp(-0.5 * ((t - b) / 3.0) ** 2)
    b1, yp1 = yext_beats(y, n - CONTEXT)
    b2, yp2, conf = yext_beats(y, n - CONTEXT, return_conf=True)
    np.testing.assert_array_equal(b1, b2)
    np.testing.assert_allclose(yp1, yp2)
    assert conf.shape == b2.shape


def test_linear_beats_return_conf():
    from loso_ensemble import linear_beats
    from pooled_decoder import LAGS
    from src.models.rhythm_tracker import FS
    rng = np.random.default_rng(1)
    eeg = rng.normal(0, 1, (128, 120 * FS))
    w = rng.normal(0, 1e-3, 128 * len(LAGS))
    b1, _ = linear_beats(w, eeg, 80 * FS, 60 * FS)
    b2, _, conf = linear_beats(w, eeg, 80 * FS, 60 * FS, return_conf=True)
    np.testing.assert_array_equal(b1, b2)
    assert conf.shape == b2.shape


def test_rank_answers_lexicographic_and_time_ties():
    from src.evaluation.risk_coverage import rank_answers
    ans = np.array([100, 200, 300, 400])
    conf = np.array([[3, -10], [5, -40], [3, -2], [3, -10]])      # n first, then -span; tie -> earlier time
    assert rank_answers(ans, conf).tolist() == [1, 2, 0, 3]
    assert rank_answers(ans, np.array([0.6, 0.9, 0.6, 0.7])).tolist() == [1, 3, 0, 2]


def test_prefix_points_full_and_boundaries():
    from src.evaluation.risk_coverage import prefix_points
    from src.evaluation.vote_cost import counts_from_score
    from src.models.beat_vote import score_subject
    loc = np.arange(12) * 400 + 200
    ans = np.concatenate([loc[1:6] + 2, loc[6:9] + 60, [50 + 400 * 9]])
    conf = np.array([5, 5, 4, 4, 3, 2, 2, 1, 1], dtype=float)
    pts = prefix_points(ans, conf, loc, n_q=5, extra=[2, 4])
    ms = [p["m"] for p in pts]
    assert ms == sorted(set(ms)) and ms[0] == 0 and ms[-1] == len(ans) and {2, 4} <= set(ms)
    full = counts_from_score(score_subject(ans, loc))
    assert {k: pts[-1][k] for k in "NACWS"} == full
    top2 = counts_from_score(score_subject(ans[:2], loc))
    assert {k: [p for p in pts if p["m"] == 2][0][k] for k in "NACWS"} == top2
    cov = [p["A"] / p["N"] for p in pts]
    assert all(b >= a for a, b in zip(cov, cov[1:]))


def test_curve_on_grid_and_mean_risk():
    from src.evaluation.risk_coverage import GRID, curve_on_grid, mean_risk
    pts = [dict(m=i, N=100, A=a, C=a - w, W=w, S=0) for i, (a, w) in enumerate([(0, 0), (20, 2), (50, 10), (80, 24)])]
    r = curve_on_grid(pts)
    assert r.shape == GRID.shape
    assert r[GRID.tolist().index(0.5)] == pytest.approx(0.2)
    assert np.isnan(r[GRID.tolist().index(0.9)])
    lin = 0.1 + 0.2 * GRID
    assert mean_risk(lin, 0.05, 0.85) == pytest.approx(0.19)
    assert np.isnan(mean_risk(r, 0.05, 0.9))


def test_ensemble_curves_boundaries_match_vote():
    from risk_coverage import ensemble_curves
    from src.evaluation.vote_cost import counts_from_score
    from src.models.beat_vote import score_subject, vote
    loc = np.arange(15) * 400 + 200
    beats = [loc + 2, loc - 3, loc + 1, loc + 90, np.array([50, 1400, 3000])]
    out = ensemble_curves({"loc": loc, "reps": [beats, beats]}, taus_ms=(20, 50))
    for tau in ("20", "50"):
        assert len(out["curves"][tau]) == 2 and len(out["bounds"][tau]) == 2
        for k in (3, 4, 5):
            m = out["bounds"][tau][0][str(k)]
            pt = [p for p in out["curves"][tau][0] if p[0] == m][0]
            det, _ = vote(beats, float(tau) * 500 / 1000.0, k)
            c = counts_from_score(score_subject(det, loc))
            assert pt[1:] == [c["N"], c["A"], c["C"], c["W"], c["S"]]


def _fake_points(rng, M=60, N=100):
    pts, A, C, S = [], 0, 0, 0
    for m in range(0, M + 1, 6):
        pts.append([m, N, A, C, A - C, S])
        A = min(N, A + 6); C = min(A, C + int(rng.integers(3, 7))); S += int(rng.integers(0, 2))
    return pts


def test_summary_on_fake_curves(tmp_path):
    import json as _json
    from risk_coverage_summary import run_summary
    rng = np.random.default_rng(0)
    for kind, n_reps in (("cw7", 1), ("linear", 2)):
        subj = {}
        for i in range(6):
            curves = {t: [_fake_points(rng) for _ in range(n_reps)] for t in ("20", "50", "100")}
            bounds = {t: [{"5": 6, "4": 18, "3": 36, "2": 48} for _ in range(n_reps)] for t in ("20", "50", "100")}
            subj[f"P{i:03d}"] = {"single": _fake_points(rng), "curves": curves, "bounds": bounds}
        (tmp_path / kind).mkdir()
        _json.dump({"params": {"tau_r_ms": [20, 50, 100]}, "subjects": subj}, open(tmp_path / kind / "curves.json", "w"))
    out = run_summary(str(tmp_path), fig_dir=str(tmp_path / "fig"))
    for kind in ("cw7", "linear"):
        s = out[kind]
        assert {"aurc_primary", "aurc_own_range", "cost_points", "k_points", "mean_curves"} <= set(s)
        assert s["aurc_primary"]["n"] <= 6
    assert (tmp_path / "fig" / "rischio_copertura.png").exists()
    _json.loads((tmp_path / "summary.json").read_text())
