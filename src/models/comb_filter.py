"""
Comb-filter control for the rhythm tracker: average ŷ with copies shifted by ±1..±K local periods.
"""

import numpy as np
import scipy.signal as sps
from scipy.ndimage import gaussian_filter1d

from src.models.rhythm_tracker import robust_z

FS = 500
PERIOD_RANGE_S = (0.33, 1.5)
PERIOD_SMOOTH_MS = 25         # Gaussian sigma of the evidence before the autocorrelation


def _mad(v):
    return np.median(np.abs(v - np.median(v)))


def local_period(seg, smooth_ms=PERIOD_SMOOTH_MS):
    """Lag (samples) of the highest interior autocorrelation maximum of the robustly standardised segment within 0.33-1.5 s.

    Uses the same evidence as the tracker (``robust_z``), smoothed with a Gaussian of sigma PERIOD_SMOOTH_MS
    (25 ms: wider than typical successive-RR differences of 20-30 ms, so that consecutive beats overlap at lag ~ RR). If no interior local maximum exists in range,
    the lag of the global maximum in range is returned.

    Parameters
    ----------
    seg : numpy.ndarray, shape (n,)
    smooth_ms : float
        Gaussian sigma (ms) of the smoothing; 0 disables it.

    Returns
    -------
    int
    """
    lo, hi = int(PERIOD_RANGE_S[0] * FS), int(PERIOD_RANGE_S[1] * FS)
    assert len(seg) > hi + 1, "segment shorter than the maximum period"
    x = robust_z(seg)
    if smooth_ms > 0:
        x = gaussian_filter1d(x, sigma=smooth_ms * FS / 1000, mode="nearest")
    x = x - x.mean()
    ac = sps.correlate(x, x, mode="full", method="fft")[len(x) - 1:]
    idx = np.arange(lo + 1, hi)
    loc = idx[(ac[idx] > ac[idx - 1]) & (ac[idx] >= ac[idx + 1])]
    if len(loc):
        return int(loc[np.argmax(ac[loc])])
    return lo + int(np.argmax(ac[lo:hi + 1]))


def comb(seg, K):
    """out(t) = mean over k = -K..K of seg(t + k·T), T = local_period(seg); rescaled to seg's median and MAD.

    Parameters
    ----------
    seg : numpy.ndarray, shape (n,)
    K : int

    Returns
    -------
    numpy.ndarray, shape (n,)
    """
    seg = np.asarray(seg, dtype=np.float64)
    n, T = len(seg), local_period(seg)
    acc, cnt = np.zeros(n), np.zeros(n)
    for k in range(-K, K + 1):
        sh = k * T
        lo, hi = max(0, -sh), min(n, n - sh)
        if hi > lo:
            acc[lo:hi] += seg[lo + sh:hi + sh]
            cnt[lo:hi] += 1
    out = acc / np.maximum(cnt, 1)
    return (out - np.median(out)) * (_mad(seg) / max(_mad(out), 1e-8)) + np.median(seg)
