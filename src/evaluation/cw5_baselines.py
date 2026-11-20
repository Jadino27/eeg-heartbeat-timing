"""
CW-5 baselines without ECG on the new subject.

Baseline C: spatial direction = most periodic direction of the context EEG
(generalised eigenproblem of P0, `periodic_direction`), period chosen by the
detrended argmax of the eigenvalue curve (best P0 picker); sign fixed without
ECG so that the beat-averaged template has a positive main peak, the folding
period being refined within +-10 ms of the picked one at 0.1-sample resolution
(largest template variance); kernel = plain (unaligned) mean of the training subjects' oracle kernels.
Null: random unit direction with the same mean kernel.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from p0_unsupervised_direction import periodic_direction  # noqa: E402

FS = 500
TAU_GRID_S = np.arange(0.50, 1.51, 0.01)
REFINE_HALF_WIDTH_S = 0.010               # period refinement for the sign rule: +-10 ms
REFINE_STEP_SAMPLES = 0.1                  # ... at 0.1-sample resolution


def detrended_argmax(curve, tau_grid=TAU_GRID_S):
    """Argmax of the eigenvalue curve after removing its linear trend in tau
    (slow components inflate long lags; P0: 74 % correct on strong subjects)."""
    trend = np.polyval(np.polyfit(tau_grid, curve, 1), tau_grid)
    return float(tau_grid[int(np.argmax(curve - trend))])


def fold_template(z, period_samples, n_bins):
    """Beat-averaged template of z folded at a (possibly fractional) period.

    Parameters
    ----------
    z : ndarray, shape (L,)
        Signal.
    period_samples : float
        Folding period in samples (need not be an integer).
    n_bins : int
        Number of phase bins of the template.

    Returns
    -------
    ndarray, shape (n_bins,)
        Mean of z in each phase bin (0 for empty bins).
    """
    t = np.arange(len(z), dtype=np.float64)
    # multiply before dividing (+1e-9) so exact-integer phases are not floored down by rounding
    phase = np.floor((t % period_samples) * n_bins / period_samples + 1e-9).astype(int)
    phase = np.clip(phase, 0, n_bins - 1)
    counts = np.bincount(phase, minlength=n_bins)
    return np.bincount(phase, weights=z, minlength=n_bins) / np.maximum(counts, 1)


def refine_period(z, period_s, half_width_s=REFINE_HALF_WIDTH_S, step_samples=REFINE_STEP_SAMPLES):
    """Folding period near period_s whose template has the largest variance.

    The period picker works on a 10 ms grid and real RR intervals are off-grid:
    folding at a period off by delta samples drifts the beat by delta samples per
    beat (~36 samples over 60 s for delta = 0.5) and smears the template. The
    period is therefore refined within +-half_width_s at sub-sample resolution
    (phase binning, so fractional periods are exact).

    Parameters
    ----------
    z : ndarray, shape (L,)
        Zero-mean signal.
    period_s : float
        Initial period (s).
    half_width_s : float
        Search half-width (s).
    step_samples : float
        Period resolution (samples).

    Returns
    -------
    period_samples : float
        Refined period in samples.
    template : ndarray
        Folded template at that period (round(period_s*FS) bins).
    """
    n0 = max(int(round(period_s * FS)), 2)
    hw = half_width_s * FS
    best_var, best_p, best_t = -np.inf, float(n0), None
    for p in np.arange(n0 - hw, n0 + hw + 1e-9, step_samples):
        if p < 2 or p > len(z):
            continue
        tmpl = fold_template(z, p, n0)
        v = float(tmpl.var())
        if v > best_var:
            best_var, best_p, best_t = v, float(p), tmpl
    if best_t is None:                                   # context shorter than one period
        best_t = fold_template(z, float(n0), n0)
    return best_p, best_t


def orient_by_template(u, x, period_s):
    """ECG-free sign rule: flip u so that the beat template of u^T x has a positive main peak.

    z = u^T x is mean-subtracted, the folding period is refined around period_s
    (`refine_period`), and u is flipped if the largest-|.| sample of the
    folded template is negative (R-peak-like deflection taken as positive).

    Parameters
    ----------
    u : ndarray, shape (C,)
        Direction.
    x : ndarray, shape (C, L)
        Context EEG.
    period_s : float
        Period picked on the eigenvalue curve (s).

    Returns
    -------
    u_oriented : ndarray, shape (C,)
    period_refined_s : float
        Refined folding period (s).

    Notes
    -----
    Known limitation: folding assumes a constant period. With realistic heart-rate
    variability (beat-time jitter of tens of ms) the template smears at any
    single period and the rule approaches chance on low-SNR directions
    (tests/test_cw5_baselines.py records the rate).
    """
    z = np.asarray(u @ x, dtype=np.float64)
    z = z - z.mean()
    if len(z) < 2:
        return u, float(period_s)
    p, tmpl = refine_period(z, period_s)
    u_out = u if tmpl[np.argmax(np.abs(tmpl))] >= 0 else -u
    return u_out, p / FS


def baseline_c_direction(x_ctx):
    """Baseline-C direction from the context EEG only.

    Parameters
    ----------
    x_ctx : ndarray, shape (C, L)
        Context EEG.

    Returns
    -------
    u : ndarray, shape (C,)
        Oriented unit direction.
    tau : float
        Period picked on the 10 ms grid (s).
    curve : ndarray
        Eigenvalue curve over TAU_GRID_S.
    period_refined : float
        Refined folding period used by the sign rule (s).
    """
    x = np.asarray(x_ctx, dtype=np.float64)
    _, _, curve = periodic_direction(x, TAU_GRID_S)
    tau = detrended_argmax(curve)
    u, _, _ = periodic_direction(x, np.array([tau]))
    u = u / np.linalg.norm(u)
    u, period_refined = orient_by_template(u, x, tau)
    return u, tau, curve, period_refined


def mean_kernel(params_dir, train_subjects):
    """Plain mean of the oracle CW-4b kernels of the training subjects."""
    return np.mean([np.load(os.path.join(params_dir, f"{s}.npz"))["w"] for s in train_subjects], axis=0)


def null_direction(sid, n_channels=128):
    """Random unit direction, reproducible per subject."""
    rng = np.random.RandomState(int(sid.lstrip("P")))
    u = rng.randn(n_channels)
    return u / np.linalg.norm(u)
