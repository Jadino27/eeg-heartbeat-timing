"""Tests for the CW-5 stage-1 evaluation helpers (src/evaluation/eval_subject_encoder.py)."""
import numpy as np
import pytest

from src.evaluation.eval_subject_encoder import (METHODS, acf_period, best_lag, cached_baseline_c,
                                                  summarise, true_rr)


# --------------------------------------------------------------------------- #
# best_lag / acf_period / true_rr
# --------------------------------------------------------------------------- #

def test_best_lag_finds_positive_shift():
    rng = np.random.RandomState(0)
    e = rng.randn(2500)
    y = np.roll(e, -10)                     # y(t) = e(t + 10): best at lag +10 samples = +20 ms
    c, lag_ms = best_lag(y, e)
    assert c > 0.99
    assert lag_ms == pytest.approx(20.0)


def test_best_lag_negative_when_anticorrelated_at_all_lags():
    t = np.arange(2500)
    e = np.sin(2 * np.pi * t / 1000)        # 2 s period: every |lag| <= 100 ms stays strongly correlated
    y = -e
    c, _ = best_lag(y, e)
    assert c < -0.5


def test_acf_period_on_periodic_signal():
    rng = np.random.RandomState(1)
    z = np.zeros(30000)
    z[::420] = 1.0                           # 0.84 s
    z = np.convolve(z, np.exp(-np.arange(30) / 5.0), mode="same") + 0.1 * rng.randn(30000)
    assert acf_period(z) == pytest.approx(0.84, abs=0.004)


def test_true_rr_uses_only_peaks_before_end():
    r = np.array([0, 400, 800, 1100, 1400, 1700, 2000])   # RR 0.8 s twice, then 0.6 s four times
    assert true_rr(r, 801) == pytest.approx(0.8)
    assert true_rr(r, 10000) == pytest.approx(0.6)
    assert true_rr(r, 300) is None


# --------------------------------------------------------------------------- #
# Baseline-C cache
# --------------------------------------------------------------------------- #

def test_baseline_cache_roundtrip(tmp_path):
    rng = np.random.RandomState(0)
    beat = np.zeros(10000); beat[::400] = 1.0
    x = rng.randn(8, 10000) + np.outer(rng.randn(8), np.convolve(beat, np.exp(-np.arange(30) / 5.0), "same")) * 2
    x = x.astype(np.float32)
    u1, tau1, p1, hit1 = cached_baseline_c(str(tmp_path / "c"), "P001", 20.0, x)
    u2, tau2, p2, hit2 = cached_baseline_c(str(tmp_path / "c"), "P001", 20.0, x)
    assert not hit1 and hit2
    np.testing.assert_allclose(u1, u2); assert tau1 == tau2 and p1 == p2
    _, _, _, hit3 = cached_baseline_c(str(tmp_path / "c"), "P001", 20.0, x[:, :8000])   # length mismatch
    assert not hit3


def test_baseline_cache_miss_on_different_data_dir(tmp_path):
    rng = np.random.RandomState(0)
    x = rng.randn(8, 10000).astype(np.float32)
    cdir = str(tmp_path / "c")
    _, _, _, h1 = cached_baseline_c(cdir, "P001", 20.0, x, data_dir=str(tmp_path / "a"))
    _, _, _, h2 = cached_baseline_c(cdir, "P001", 20.0, x, data_dir=str(tmp_path / "a"))
    _, _, _, h3 = cached_baseline_c(cdir, "P001", 20.0, x, data_dir=str(tmp_path / "b"))
    assert not h1 and h2 and not h3


def test_best_lag_all_nan_returns_nan():
    c, lag = best_lag(np.ones(500), np.ones(500), max_lag=10)     # constant -> NaN correlations
    assert np.isnan(c) and np.isnan(lag)


# --------------------------------------------------------------------------- #
# summarise + GO
# --------------------------------------------------------------------------- #

def _per(lag0s, ratio_oracle=None):
    """Context dict with every method; lag0s overrides per method (default 0)."""
    per = {m: {"lag0": lag0s.get(m, 0.0), "best_lag": 0.0, "period_s": 0.8, "period_ok": True}
           for m in METHODS}
    per["baseline_c"]["sign_agrees_with_ecg"] = True
    ora = per["oracle"]["lag0"]
    for m in METHODS:
        per[m]["ratio_to_oracle"] = per[m]["lag0"] / ora if ora >= 0.2 else None
    per["true_rr_ctx_s"] = 0.8
    return per


def _res(val_subjects):
    """val_subjects: list of (tier, {method: lag0}) -> res with context keys '30.0' and '60.0'."""
    res = {"val": {}}
    for i, (tier, l0) in enumerate(val_subjects):
        res["val"][f"P{i:03d}"] = {"tier": tier, "true_rr_s": 0.8,
                                   "context": {"60.0": _per(l0),
                                               "30.0": {k: v for k, v in _per(l0).items() if k != "oracle"}}}
    return res


def test_summarise_go_true():
    res = _res([("top", {"oracle": 0.5, "encoder": 0.4, "baseline_c": 0.1}),
                ("strong", {"oracle": 0.3, "encoder": 0.2, "baseline_c": 0.05}),
                ("null", {"oracle": 0.05, "encoder": 0.0, "baseline_c": 0.0})])   # ratio None
    s = summarise(res, 60.0)
    g = s["go_criteria"]
    assert g["n_informative"] == 2
    assert g["c3_informative_median_ratio"] == pytest.approx(np.median([0.8, 2 / 3]))
    assert g["c1_mean_ge_half_oracle"] and g["c2_above_baseline_c"] and g["c3_pass"] and g["GO"]
    assert set(s["val"]["context_sweep"]) == {"30.0", "60.0"}
    assert s["val"]["context_sweep"]["30.0"]["encoder"] == pytest.approx(0.2)
    assert s["val"]["by_tier"]["mid"]["encoder"] is None
    assert s["val"]["by_tier"]["top"]["encoder"] == pytest.approx(0.4)
    assert s["val"]["baseline_c_sign_agreement"] == 1.0


def test_summarise_go_false_when_below_baseline_c_and_low_ratio():
    res = _res([("top", {"oracle": 0.5, "encoder": 0.1, "baseline_c": 0.2}),
                ("strong", {"oracle": 0.4, "encoder": 0.1, "baseline_c": 0.2})])
    g = summarise(res, 60.0)["go_criteria"]
    assert not g["c1_mean_ge_half_oracle"] and not g["c2_above_baseline_c"] and not g["c3_pass"]
    assert not g["GO"]


def test_summarise_oraclesign_not_in_go_criteria():
    # encoder beats baseline_c but not the oracle-signed direction: GO is still decided against baseline_c
    res = _res([("top", {"oracle": 0.5, "encoder": 0.4, "baseline_c": 0.1, "baseline_c_oraclesign": 0.45})])
    g = summarise(res, 60.0)["go_criteria"]
    assert g["c2_above_baseline_c"] and g["GO"]
    assert g["baseline_c_oraclesign_mean"] == pytest.approx(0.45)


def test_summarise_no_informative_subjects():
    res = _res([("null", {"oracle": 0.1, "encoder": 0.08, "baseline_c": 0.0})])
    g = summarise(res, 60.0)["go_criteria"]
    assert g["n_informative"] == 0 and g["c3_informative_median_ratio"] is None
    assert not g["c3_pass"] and not g["GO"]
