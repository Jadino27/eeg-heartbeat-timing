"""Tests for the rhythm tracker (src/models/rhythm_tracker.py) and the comb filter (src/models/comb_filter.py)."""

import numpy as np
import pytest

from src.models.rhythm_tracker import BIN, FS, NR, ND, RMAX, RMIN, beat_posterior, bin_max, hazard, robust_z


def pulses(rr_s, dur_s=25.0, amp=6.0, noise=1.0, jitter_s=0.02, seed=0, width_s=0.006):
    """Synthetic ŷ: Gaussian pulses at quasi-periodic beats + smoothed noise (std `noise`). Returns (y, beat samples)."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * FS)
    beats, t = [], rng.uniform(0.1, rr_s)
    while t < dur_s - 0.05:
        beats.append(int(t * FS))
        t += rr_s + rng.normal(0, jitter_s)
    w = rng.normal(0, 1, n + 9)
    w = np.convolve(w, np.ones(10) / 10, mode="valid")[:n]
    y = noise * w / w.std()
    tt = np.arange(n)
    for b in beats:
        y += amp * np.exp(-0.5 * ((tt - b) / (width_s * FS)) ** 2)
    return y, np.asarray(beats)


def test_constants_and_hazard_shape():
    assert BIN == 5 and RMIN == 33 and RMAX == 150 and NR == 118 and ND == 150
    H = hazard(0.05)
    assert H.shape == (ND, NR)
    assert np.all((H >= 0) & (H <= 1))
    assert np.all(H[:RMIN - 1] == 0)              # intervals shorter than RMIN bins are impossible
    assert np.all(H[ND - 1] == 1)                  # an interval of RMAX bins always ends
    j = 80 - RMIN                                  # r = 80 bins: hazard rises around d + 1 = 80
    assert H[78, j] > H[60, j] and H[60, j] < 0.01


def test_robust_z_and_bin_max():
    z = robust_z(np.r_[np.zeros(99), 1e6])
    assert np.isfinite(z).all() and z.max() == 8.0
    b = bin_max(np.arange(12, dtype=float))
    assert len(b) == 3 and b[0] == 4 and b[1] == 9 and b[2] == 11


def test_strong_pulses_posterior_counts_and_locates_beats():
    y, beats = pulses(0.8, amp=8.0, noise=1.0, seed=1)
    gam = beat_posterior(y, 0.05, 3.0)
    assert gam.shape == (int(np.ceil(len(y) / BIN)),)
    assert np.all(gam >= -1e-9) and np.all(gam <= 1 + 1e-9)
    assert abs(gam.sum() - len(beats)) < 1.5
    for b in beats[1:-1]:
        k = b // BIN
        assert gam[max(0, k - 3):k + 4].sum() > 0.8


@pytest.mark.parametrize("rr_s", [1.45, 0.36])         # ~41 and ~167 bpm, near the ends of the range
def test_extreme_heart_rates_tracked(rr_s):
    y, beats = pulses(rr_s, amp=8.0, noise=1.0, jitter_s=0.005, seed=2)
    gam = beat_posterior(y, 0.05, 3.0)
    found = [gam[max(0, b // BIN - 3):b // BIN + 4].sum() > 0.5 for b in beats[1:-1]]
    assert np.mean(found) > 0.9


def test_flat_segment_is_finite():
    gam = beat_posterior(np.zeros(25 * FS), 0.05, 1.0)
    assert np.isfinite(gam).all()
    gam = beat_posterior(np.full(25 * FS, 3.0), 0.08, 2.0)
    assert np.isfinite(gam).all()

from src.models.comb_filter import comb, local_period  # noqa: E402


def test_local_period_on_sine_and_pulses():
    t = np.arange(25 * FS) / FS
    assert abs(local_period(np.sin(2 * np.pi * 1.2 * t)) / FS - 1 / 1.2) < 0.01
    y, _ = pulses(0.9, amp=6.0, noise=0.5, jitter_s=0.0, seed=3)
    assert abs(local_period(y) / FS - 0.9) < 0.02


def test_comb_keeps_periodic_peaks_and_scale():
    y, beats = pulses(0.8, amp=6.0, noise=1.0, jitter_s=0.0, seed=4)
    out = comb(y, 2)
    assert out.shape == y.shape and np.isfinite(out).all()
    mad = lambda v: np.median(np.abs(v - np.median(v)))
    assert abs(mad(out) / mad(y) - 1) < 1e-6
    for b in beats[3:-3]:
        assert abs(int(np.argmax(out[b - 100:b + 100])) - 100) <= 5

from src.models.rhythm_tracker import BLOCK, CONTEXT, enhance, enhance_block, enhance_series, gate  # noqa: E402
from src.training.peak_loss import beat_errors_ms  # noqa: E402


def test_gate_and_eps_one_identity():
    gam = np.zeros(500); gam[100] = 0.4; gam[102] = 0.4; gam[300] = 1.0
    g = gate(gam, 2500)
    assert g.shape == (2500,) and g.max() <= 1.0 and g[0] == 0.0
    assert g[100 * BIN + 2] == pytest.approx(0.8, abs=0.05) and g[300 * BIN + 2] == pytest.approx(1.0)
    y = np.random.default_rng(0).normal(size=2500)
    assert np.array_equal(enhance(y, gam, 1.0), y)
    out = enhance(y, gam, 0.0)
    assert np.allclose(out[:400], 0.0)


def test_tracker_beats_argmax_on_weak_beats():
    """Weak regime (raw argmax hit rate ≈ 0.5): with mu matched to the true per-beat strength (= pulse amplitude in noise-std units), the rhythm-informed ŷ′ hits more beats within 50 ms than ŷ."""
    amp = 2.2
    raw, trk = [], []
    for seed in range(12):
        y, beats = pulses(0.8, amp=amp, noise=1.0, jitter_s=0.02, seed=100 + seed)
        loc = beats[(beats >= CONTEXT) & (beats < CONTEXT + BLOCK)] - CONTEXT
        block = slice(CONTEXT, CONTEXT + BLOCK)
        yp = enhance(y, beat_posterior(y, 0.05, amp), 0.0)
        raw += list(np.abs(beat_errors_ms(y[block], loc)) <= 50)
        trk += list(np.abs(beat_errors_ms(yp[block], loc)) <= 50)
    assert 0.2 <= np.mean(raw) <= 0.75, np.mean(raw)       # the regime is really "weak"
    assert np.mean(trk) >= np.mean(raw) + 0.15, (np.mean(raw), np.mean(trk))


def test_underestimated_mu_does_not_help():
    """With mu far below the true strength the prior dominates and gating does not help (documents why mu is fitted)."""
    raw, trk = [], []
    for seed in range(12):
        y, beats = pulses(0.8, amp=2.2, noise=1.0, jitter_s=0.02, seed=100 + seed)
        loc = beats[(beats >= CONTEXT) & (beats < CONTEXT + BLOCK)] - CONTEXT
        block = slice(CONTEXT, CONTEXT + BLOCK)
        yp = enhance(y, beat_posterior(y, 0.05, 0.5), 0.0)
        raw += list(np.abs(beat_errors_ms(y[block], loc)) <= 50)
        trk += list(np.abs(beat_errors_ms(yp[block], loc)) <= 50)
    assert np.mean(trk) <= np.mean(raw)


def test_enhance_block_and_series_tiling():
    y, _ = pulses(0.8, dur_s=60.0, amp=4.0, seed=5)
    p1 = {"kind": "tracker", "s": 0.05, "mu": 1.0, "eps": 1.0}
    out = enhance_series(y, CONTEXT, p1)
    assert out.shape == (len(y) - CONTEXT,) and np.array_equal(out, y[CONTEXT:])   # eps = 1: identity
    p0 = dict(p1, eps=0.0)
    out0 = enhance_series(y, CONTEXT, p0)
    assert out0.shape == (len(y) - CONTEXT,)
    b = CONTEXT + 2 * BLOCK
    assert np.array_equal(out0[2 * BLOCK:3 * BLOCK], enhance_block(y, b, p0))
    tail = enhance_block(y, len(y) - 1000, p0)            # truncated forward context, short block
    assert tail.shape == (1000,)
    pc = {"kind": "comb", "K": 2}
    assert enhance_series(y, CONTEXT, pc).shape == (len(y) - CONTEXT,)
    with pytest.raises(ValueError):
        enhance_block(y, CONTEXT, {"kind": "other"})


def test_robust_z_constant_signal_floor():
    from src.models.rhythm_tracker import ZCLIP
    y = np.zeros(1000)
    y[::97] = np.random.default_rng(0).normal(0, 0.01, len(y[::97]))
    y[500] = 5.0
    z = robust_z(y)
    assert np.isfinite(z).all() and np.mean(np.abs(z) == ZCLIP) < 0.5


def test_gate_short_gamma():
    g = gate(np.ones(3), 15)
    assert g.shape == (15,) and g.max() <= 1.0


def _period_fraction(amp, **kw):
    ok = [abs(local_period(pulses(0.8, amp=amp, noise=1.0, jitter_s=0.02, seed=200 + s)[0], **kw) / FS - 0.8) < 0.03
          for s in range(20)]
    return float(np.mean(ok))


def test_local_period_strong_regime_with_jitter():
    f = _period_fraction(6.0)
    assert f >= 0.9, f


def test_local_period_smoothing_helps_weak_regime():
    assert _period_fraction(2.2) >= _period_fraction(2.2, smooth_ms=0)


import sys as _sys, os as _os  # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "scripts"))
from rhythm_tracker_fit import (EPS_GRID, K_GRID, base_index, choose_comb, choose_tracker, cv_gain,  # noqa: E402
                                scores, subject_counts, tracker_settings, window_starts)


def _counts(rate_fn, sids):
    trk = tracker_settings()
    return {s: {"n_beats": 100, "hits_tracker": [100 * rate_fn(s, *st) for st in trk],
                "hits_comb": [40.0] * len(K_GRID)} for s in sids}


def test_tie_rule_prefers_eps_one_then_large_s_then_small_mu():
    sc = np.full(len(tracker_settings()), 50.0)
    st = tracker_settings()[choose_tracker(sc)]
    assert st[2] == 1.0 and st[0] == max(s for s, _, _ in tracker_settings()) and st[1] == min(m for _, m, _ in tracker_settings())
    assert choose_comb(np.array([40.0, 40.3, 39.0, 41.0])) == 3 and choose_comb(np.array([41.0, 40.6, 0, 0])) == 0


def test_cv_gain_detects_a_real_gain_and_no_gain():
    sids = [f"P{i:03d}" for i in range(10)]
    folds = [sids[i::5] for i in range(5)]
    gain = _counts(lambda s, s_, mu, eps: 0.5 if eps == 1.0 else (0.6 if (s_, mu, eps) == (0.05, 1.0, 0.0) else 0.5), sids)
    g = cv_gain(gain, folds, "hits_tracker", choose_tracker)
    assert np.allclose(g, 10.0)
    none = _counts(lambda *a: 0.5, sids)
    assert np.allclose(cv_gain(none, folds, "hits_tracker", choose_tracker), 0.0)
    assert scores(gain, sids, "hits_tracker")[base_index()] == pytest.approx(50.0)


def test_window_starts_inside_first_70():
    rng = np.random.default_rng(0)
    st = window_starts(300 * FS, 20, rng)
    assert len(st) == 20 and min(st) >= 70 * FS and max(st) <= int(0.7 * 300 * FS) - 15 * FS
    assert window_starts(100 * FS, 20, rng) == []

def test_subject_counts_end_to_end_on_synthetic_subject(tmp_path):
    y, beats = pulses(0.8, dur_s=120.0, amp=6.0)
    sid = "S000"
    yp, rpth = tmp_path / f"{sid}_yhat.npy", tmp_path / f"{sid}_rpeaks.npy"
    np.save(yp, y.astype(np.float32))
    np.save(rpth, beats.astype(np.int64))
    sid_, c = subject_counts((sid, str(yp), str(rpth), [40 * FS, 60 * FS]))
    assert sid_ == sid and c["n_beats"] > 0
    assert len(c["hits_tracker"]) == len(tracker_settings())
    base = [h for h, (_, _, e) in zip(c["hits_tracker"], tracker_settings()) if e == 1.0]
    assert len(set(base)) == 1
    assert c["comb_period_n"] == 2 and c["comb_period_ok"] == 2


# --- heart-rate prior (octave-error fix) ---------------------------------------------------------------------

from src.models.rhythm_tracker import rr_prior_weights  # noqa: E402


def test_rr_prior_weights_shape_range_and_alpha_zero():
    rr = np.random.default_rng(0).normal(0.8, 0.08, 5000)
    w = rr_prior_weights(rr, 1.0)
    assert w.shape == (NR,) and w.max() == pytest.approx(1.0) and w.min() > 0
    assert int(np.argmax(w)) + RMIN in range(76, 85)                 # mode near 0.8 s = 80 bins
    assert np.all(rr_prior_weights(rr, 0.0) == 1.0)
    assert np.all(rr_prior_weights(rr, 2.0) <= w + 1e-12)


def test_unit_weights_leave_posterior_unchanged():
    y, _ = pulses(0.8, amp=2.2, seed=7)
    g0 = beat_posterior(y, 0.05, 2.2)
    g1 = beat_posterior(y, 0.05, 2.2, w=np.ones(NR))
    assert np.allclose(g0, g1, atol=1e-12)


def test_prior_suppresses_double_rate_lock():
    """Pulses at 0.8 s plus equally strong spurious pulses half-way: without a prior the tracker may follow the
    double rate; a prior centred on 0.8 s must reduce the expected number of tracked beats towards the truth."""
    rng = np.random.default_rng(11)
    y, beats = pulses(0.8, amp=3.0, noise=1.0, jitter_s=0.01, seed=11)
    tt = np.arange(len(y))
    for b in beats:
        y += 2.0 * np.exp(-0.5 * ((tt - b - 200) / 3.0) ** 2)   # spurious peaks at +0.4 s, a bit weaker
    w = rr_prior_weights(rng.normal(0.8, 0.06, 5000), 2.0)
    n_true = len(beats)
    n0 = beat_posterior(y, 0.05, 3.0).sum()
    n1 = beat_posterior(y, 0.05, 3.0, w=w).sum()
    assert n0 > 1.5 * n_true                                     # the regime really locks onto double rate
    assert abs(n1 - n_true) < 2.0


def test_enhance_block_with_prior_params():
    y, _ = pulses(0.8, dur_s=30.0, amp=3.0, seed=12)
    w1 = rr_prior_weights(np.full(100, 0.8), 1.0).tolist()
    p = {"kind": "tracker", "s": 0.05, "mu": 3.0, "eps": 0.0}
    out0 = enhance_block(y, CONTEXT, p)
    assert np.array_equal(out0, enhance_block(y, CONTEXT, dict(p, alpha=0.0, rr_prior=w1)))
    out2 = enhance_block(y, CONTEXT, dict(p, alpha=1.0, rr_prior=w1))
    assert out2.shape == out0.shape and np.isfinite(out2).all()


def test_prior_fit_choose_and_score():
    from rhythm_prior_fit import ALPHAS, choose, score
    assert choose(np.array([50.0, 50.4, 52.0, 51.8])) == 2
    assert choose(np.array([50.0, 50.4, 50.2, 49.0])) == 0
    res = {"A": {"n_beats": 10, "hits": {"p": [5, 6, 7, 8]}}, "B": {"n_beats": 0, "hits": {"p": [0, 0, 0, 0]}}}
    assert np.allclose(score(res, ["A", "B"], "p"), [50, 60, 70, 80]) and len(ALPHAS) == 4
