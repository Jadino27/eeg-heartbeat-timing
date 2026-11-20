import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from src.evaluation.cw6_beats import (FS, cardiac_directions, detect_beats, detection_errors,
                                      signal_errors)


def _beat_train(T, rr_s=0.85, jitter_s=0.04, seed=0):
    rng = np.random.RandomState(seed)
    t, beats = 0.3 * FS, []
    while t < T - 0.3 * FS:
        beats.append(int(t))
        t += (rr_s + jitter_s * rng.randn()) * FS
    return np.array(beats)


def _pulse(T, beats, width=8):
    s = np.zeros(T)
    k = np.arange(-4 * width, 4 * width + 1)
    shape = np.exp(-0.5 * (k / width) ** 2)
    for b in beats:
        lo, hi = max(b - 4 * width, 0), min(b + 4 * width + 1, T)
        s[lo:hi] += shape[lo - (b - 4 * width):hi - (b - 4 * width)]
    return s


def test_detect_beats_recovers_jittered_train_in_noise():
    T = 240 * FS
    beats = _beat_train(T)
    rng = np.random.RandomState(1)
    z = 1.0 * _pulse(T, beats) + 0.5 * rng.randn(T)
    out = detect_beats(z, ctx_end=120 * FS, period_s=0.85)
    ev = beats[beats > 120 * FS]
    e = np.array(detection_errors(out["beats"], out["beat_score"], ev))
    assert np.mean(np.isfinite(e)) > 0.95
    assert np.nanmedian(np.abs(e)) <= 4.0          # within 2 samples
    assert abs(len(out["beats"]) - len(beats)) / len(beats) < 0.1


def test_cardiac_directions_find_the_periodic_source():
    T = 180 * FS
    beats = _beat_train(T, seed=2)
    rng = np.random.RandomState(3)
    C = 16
    a = rng.randn(C)
    x = np.outer(a, _pulse(T, beats)) + 2.0 * rng.randn(C, T)
    U, info = cardiac_directions(x, k=2)
    z = U[0] @ x
    assert abs(info["tau_s"] - 0.85) < 0.05
    out = detect_beats(z, ctx_end=60 * FS, period_s=info["period_s"][0])
    e = np.array(detection_errors(out["beats"], out["beat_score"], beats[beats > 60 * FS]))
    assert np.nanmedian(np.abs(e)) <= 4.0


def test_signal_errors_matches_cw4b_peak_error():
    from cw4b_peak_error import beat_errors
    rng = np.random.RandomState(4)
    sig = rng.randn(2500)
    rp = np.array([100, 520, 900, 1350, 1800, 2300])
    assert np.allclose(signal_errors(sig, rp), beat_errors(sig, rp))


def test_detection_errors_marks_misses_and_picks_highest():
    rp = np.array([0, 500, 1000, 1500])
    det = np.array([505, 480, 1100])
    sc = np.array([1.0, 2.0, 0.5])
    e = detection_errors(det, sc, rp)
    assert e[0] == (480 - 500) / FS * 1000
    assert e[1] == (1100 - 1000) / FS * 1000
    rp2 = np.array([0, 500, 1000])
    assert np.isnan(detection_errors(np.array([10]), np.array([1.0]), rp2)[0])
