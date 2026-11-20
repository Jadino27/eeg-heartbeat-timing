"""Tests for CW-5 baselines."""
import numpy as np


def _synthetic(period_s=0.8, T=30000, C=16, seed=0):
    rng = np.random.RandomState(seed)
    t = np.arange(T) / 500
    beat = np.zeros(T)
    beat[(np.arange(0, T, int(period_s * 500)))] = 1.0
    pulse = np.convolve(beat, np.exp(-np.arange(40) / 5.0), mode="same")      # positive spikes
    mix = rng.randn(C); mix /= np.linalg.norm(mix)
    x = 0.5 * rng.randn(C, T) + np.outer(mix, pulse) * 3
    return x, mix, period_s


def test_detrended_period_picker_finds_period():
    from src.evaluation.cw5_baselines import baseline_c_direction
    x, mix, period = _synthetic()
    u, tau, _, period_refined = baseline_c_direction(x)
    assert abs(tau - period) / period < 0.05
    assert abs(period_refined - period) <= 0.010 + 1e-9
    assert abs(u @ mix) > 0.8


def test_sign_rule_makes_template_peak_positive():
    from src.evaluation.cw5_baselines import orient_by_template
    x, mix, period = _synthetic()
    u = -mix
    u2, _ = orient_by_template(u, x, period)
    z = u2 @ x
    n = int(period * 500)
    tmpl = z[: (len(z) // n) * n].reshape(-1, n).mean(0)
    assert tmpl[np.argmax(np.abs(tmpl))] > 0


def test_mean_kernel_is_plain_average(tmp_path):
    from src.evaluation.cw5_baselines import mean_kernel
    for i, sid in enumerate(("A", "B")):
        np.savez(tmp_path / f"{sid}.npz", w=np.full(51, float(i + 1)))
    np.testing.assert_allclose(mean_kernel(str(tmp_path), ["A", "B"]), np.full(51, 1.5))


# --------------------------------------------------------------------------- #
# Sign rule on off-grid, low-SNR periodic data (with / without RR jitter)
# --------------------------------------------------------------------------- #

def _synthetic_beats(rr_s=0.833, jitter_s=0.0, T=30000, C=16, seed=0, amp=1.0):
    """Off-grid pulse train (R deflection + small negative S) mixed into white noise.

    The cardiac source has unit noise per channel and amplitude `amp`; beat times
    are a regular grid of period rr_s with random phase plus N(0, jitter_s) jitter.
    """
    rng = np.random.RandomState(seed)
    nb = int(T / 500 / rr_s) + 2
    times = np.arange(nb) * rr_s + rng.uniform(0, rr_s) + jitter_s * rng.randn(nb)
    idx = np.round(times * 500).astype(int)
    beat = np.zeros(T)
    beat[idx[(idx >= 0) & (idx < T)]] = 1.0
    k = np.arange(-20, 41)
    shape = np.where(k >= 0, np.exp(-np.clip(k, 0, None) / 5.0), 0.0) - 0.3 * np.exp(-((k - 12) / 4.0) ** 2)
    pulse = np.convolve(beat, shape[::-1], mode="same")
    mix = rng.randn(C); mix /= np.linalg.norm(mix)
    return rng.randn(C, T) + amp * np.outer(mix, pulse), mix


def _legacy_rule(u, x, period_s):
    """Previous rule (fold at the grid period, no mean removal, no refinement)."""
    z = u @ x
    n = int(round(period_s * 500))
    tmpl = z[:(len(z) // n) * n].reshape(-1, n).mean(0)
    return u if tmpl[np.argmax(np.abs(tmpl))] >= 0 else -u


def _sign_success(jitter_s, n_seeds=50):
    from src.evaluation.cw5_baselines import orient_by_template
    new = old = 0
    for seed in range(n_seeds):
        x, mix = _synthetic_beats(jitter_s=jitter_s, seed=seed)
        u0 = (1 if seed % 2 else -1) * mix                 # true direction, random starting sign
        new += (orient_by_template(u0, x, 0.83)[0] @ mix) > 0   # 0.83 = nearest grid period
        old += (_legacy_rule(u0, x, 0.83) @ mix) > 0
    return new / n_seeds, old / n_seeds


def test_sign_rule_off_grid_period():
    new, old = _sign_success(jitter_s=0.0)
    print(f"\nsign rule, RR 0.833 s, no jitter: refined {new:.2f}, legacy {old:.2f}")
    assert new >= 0.8


def test_sign_rule_off_grid_with_rr_jitter_recorded():
    """Known limitation: with 30 ms beat-time jitter fold-based rules are near chance.

    Only recorded (printed), not asserted beyond sanity.
    """
    new, old = _sign_success(jitter_s=0.030)
    print(f"\nsign rule, RR 0.833 s, 30 ms jitter: refined {new:.2f}, legacy {old:.2f}")
    assert 0.0 <= new <= 1.0


def test_refine_period_recovers_fractional_period():
    from src.evaluation.cw5_baselines import refine_period
    x, mix = _synthetic_beats(seed=3, amp=3.0)
    z = mix @ x
    p, tmpl = refine_period(z - z.mean(), 0.83)
    assert abs(p - 416.5) <= 0.3
    assert tmpl[np.argmax(np.abs(tmpl))] > 0


def test_fold_template_integer_period_exact_bins():
    from src.evaluation.cw5_baselines import fold_template
    z = np.random.RandomState(1).randn(1000)          # 10 exact periods of 100
    tpl = fold_template(z, 100, 100)
    np.testing.assert_allclose(tpl, z.reshape(-1, 100).mean(0), atol=1e-12)
