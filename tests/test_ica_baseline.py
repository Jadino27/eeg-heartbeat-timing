"""Tests for the ICA baseline selection and scoring logic (scripts/ica_baseline.py)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from ica_baseline import (FS, beat_errors, cv_window_starts, detection_errors, periodicity_score,  # noqa: E402
                          local_acf, envelope, select_component, skew_sign, summarise_errors, windowed_errors)


def _spike_train(n, bpm=70, jitter=0.02, seed=0, amp=1.0):
    rng = np.random.default_rng(seed)
    rr = 60.0 / bpm
    t, peaks = 0.5, []
    while t < n / FS - 0.5:
        peaks.append(int(t * FS))
        t += rr * (1 + jitter * rng.standard_normal())
    x = np.zeros(n)
    k = np.exp(-0.5 * (np.arange(-25, 26) / 6.0) ** 2)
    for p in peaks:
        x[p - 25:p + 26] += amp * k
    return x, np.array(peaks)


def test_periodic_spikes_beat_alpha_and_noise():
    n = 120 * FS
    rng = np.random.default_rng(1)
    spikes, _ = _spike_train(n)
    spikes = spikes + 0.3 * rng.standard_normal(n)
    t = np.arange(n) / FS
    alpha = np.sin(2 * np.pi * 10 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.1 * t)) + 0.2 * rng.standard_normal(n)
    noise = rng.standard_normal(n)
    S = np.stack([noise, alpha, spikes])
    idx, scores, lags = select_component(S)
    assert idx == 2
    assert abs(lags[2] - 60 / 70) < 0.05
    assert scores[2] > 3 * max(scores[0], scores[1])


def test_no_local_max_scores_zero():
    acf = np.exp(-np.arange(800) / 100.0)          # monotone decay
    assert periodicity_score(acf) == (0.0, None)


def test_prominence_uses_trough_before_peak():
    lags = np.arange(800) / FS
    acf = np.cos(2 * np.pi * lags / 0.8)            # peak at 0.8 s, trough -1 at 0.4 s
    sc, lag = periodicity_score(acf)
    assert abs(lag - 0.8) < 0.01 and abs(sc - 2.0) < 1e-3


def test_local_acf_normalised():
    x = np.random.default_rng(2).standard_normal(30 * FS)
    a = local_acf(envelope(x))
    assert abs(a[0] - 1) < 1e-12 and len(a) == int(1.5 * FS) + 2


def test_skew_sign():
    x, _ = _spike_train(60 * FS)
    assert skew_sign(x) == 1.0 and skew_sign(-x) == -1.0


def test_beat_errors_known_case():
    rp = np.array([100, 600, 1100, 1600])
    sig = np.zeros(2000)
    sig[610] = 1          # +20 ms
    sig[1070] = 1         # -60 ms
    e = beat_errors(sig, rp)
    assert e == [20.0, -60.0]
    s = summarise_errors(e)
    assert s["n_beats"] == 2 and s["frac_within_50ms"] == 0.5 and s["median_abs_ms"] == 40.0


def test_detection_errors_missed_beat_is_failure():
    rp = np.array([100, 600, 1100, 1600])
    peaks = np.array([605, 900])          # beat 1: +10 ms; beat 2 interval [850, 1350): 900 -> -400 ms
    e = detection_errors(peaks, rp)
    assert e == [10.0, -400.0]
    e2 = detection_errors(np.array([605]), rp)
    assert e2[0] == 10.0 and np.isinf(e2[1])
    s = summarise_errors(e2)
    assert s["frac_within_50ms"] == 0.5 and s["n_missed"] == 1


def test_detection_nearest_of_several():
    rp = np.array([0, 500, 1000])
    e = detection_errors(np.array([300, 480, 690]), rp)
    assert e == [-40.0]


def test_cv_windows_reproducible_and_inside():
    st = cv_window_starts(66000, "P047")
    assert np.array_equal(st, cv_window_starts(66000, "P047"))
    assert len(st) == 20 and st.min() >= 0 and st.max() <= 66000 - 2500


def test_windowed_errors_perfect_signal():
    sig = np.zeros(20000)
    rp = np.arange(300, 20000, 450)
    sig[rp] = 1
    e = windowed_errors(sig, rp, np.array([0, 5000]))
    assert len(e) > 0 and all(x == 0.0 for x in e)
