"""
CW-6 beat detection from raw EEG alone (no ECG on the subject).

Pipeline per subject:
  1. Cardiac direction: most periodic direction of the context EEG
     (`baseline_c_direction`, CW-5 baseline C), plus the next generalised
     eigenvectors at the same period as alternative components.
  2. Beat template, self-trained on the context: initial beats = peaks of the
     oriented channel z = u^T x, then `n_iter` rounds of
     (average epochs around the beats -> matched filter -> re-detect).
  3. Detection threshold by count matching: on the context, the threshold
     keeps as many peaks as the EEG-estimated period predicts
     (context length / period). The same threshold (in units of the context
     score std) is applied to the whole recording.

The beat time ("anchor") is the template centre, i.e. the extremum of z picked
at initialisation. Its latency relative to the ECG R-peak is subject- and
component-dependent; converting beats to R-peak estimates needs an offset,
estimated elsewhere (training subjects' ECG).

Also: the R-peak timing error of the supervisor's metric for a continuous
signal (argmax within each real beat interval, see scripts/cw4b_peak_error.py)
and for a discrete set of detections.
"""

import numpy as np
import scipy.linalg as sla
import scipy.signal as sps

from src.evaluation.cw5_baselines import FS, baseline_c_direction, orient_by_template

TEMPLATE_HALF_S = 0.25          # template spans +-250 ms around the beat anchor
MIN_DIST_FRAC = 0.6             # refractory distance = 0.6 x period
N_ITER = 3                      # template refinement rounds


def lagged_cov(x, lag):
    """sym(E[x(t) x(t+lag)^T]) for zero-mean x (C, T)."""
    T = x.shape[1]
    C = x[:, :T - lag] @ x[:, lag:].T / (T - lag)
    return 0.5 * (C + C.T)


def periodic_components(x_ctx, tau_s, k=3, ridge=1e-3):
    """Top-k generalised eigenvectors of (C_tau + C_2tau, C_0) at a fixed period.

    Same criterion as `periodic_direction` (P0, harmonic), but returning the
    k most periodic directions instead of the first only.

    Parameters
    ----------
    x_ctx : ndarray, shape (C, L)
        Context EEG.
    tau_s : float
        Period (s).
    k : int
        Number of components.
    ridge : float
        Relative ridge on C_0.

    Returns
    -------
    U : ndarray, shape (k, C)
        Unit directions, most periodic first.
    eig : ndarray, shape (k,)
        Generalised eigenvalues, descending.
    """
    x = x_ctx - x_ctx.mean(axis=1, keepdims=True)
    C0 = x @ x.T / x.shape[1]
    C0 += ridge * np.trace(C0) / len(C0) * np.eye(len(C0))
    lag = int(round(tau_s * FS))
    Ct = lagged_cov(x, lag) + lagged_cov(x, 2 * lag)
    n = len(C0)
    w, V = sla.eigh(Ct, C0, subset_by_index=[n - k, n - 1])
    order = np.argsort(w)[::-1]
    U = V[:, order].T
    return U / np.linalg.norm(U, axis=1, keepdims=True), w[order]


def cardiac_directions(x_ctx, k=3):
    """ECG-free cardiac directions from the context EEG.

    Returns
    -------
    U : ndarray, shape (k, C)
        Oriented unit directions (template sign rule of CW-5); U[0] is the
        baseline-C direction.
    info : dict
        ``tau_s`` (picked period), ``period_s`` (refined period of each
        component), ``eig`` (generalised eigenvalues).
    """
    x = np.asarray(x_ctx, dtype=np.float64)
    u0, tau, _, p0 = baseline_c_direction(x)
    U, eig = periodic_components(x, tau, k=k)
    out, periods = [u0], [p0]
    for u in U[1:]:
        u, p = orient_by_template(u, x, tau)
        out.append(u); periods.append(p)
    return np.stack(out), {"tau_s": float(tau), "period_s": [float(p) for p in periods],
                           "eig": eig.tolist()}


def _count_matched_peaks(score, dist, n_expected):
    """Peaks of `score` (min distance `dist`) keeping the n_expected highest.

    Returns
    -------
    peaks : ndarray
        Kept peak indices, sorted.
    thr : float
        Height of the lowest kept peak (the count-matched threshold).
    """
    cand, props = sps.find_peaks(score, distance=dist, height=-np.inf)
    if len(cand) == 0:
        return cand, np.inf
    h = props["peak_heights"]
    n = int(np.clip(n_expected, 1, len(cand)))
    keep = np.sort(np.argsort(h)[::-1][:n])
    return cand[keep], float(h[keep].min())


def build_template(z, beats, half):
    """Mean epoch of z around the beats, zero-mean. Beats too close to the edges are skipped."""
    beats = beats[(beats - half >= 0) & (beats + half < len(z))]
    if len(beats) == 0:
        return None
    idx = beats[:, None] + np.arange(-half, half + 1)[None, :]
    tmpl = z[idx].mean(axis=0)
    return tmpl - tmpl.mean()


def matched_filter(z, tmpl):
    """score[t] = sum_k z[t + k - half] tmpl[k]: template centre aligned with t."""
    return sps.correlate(z, tmpl, mode="same", method="fft")


def detect_beats(z, ctx_end, period_s, n_iter=N_ITER, half_s=TEMPLATE_HALF_S,
                 min_dist_frac=MIN_DIST_FRAC):
    """Self-trained matched-filter beat detection on one channel.

    Template and threshold are learned on z[:ctx_end] only and then applied to
    the whole signal.

    Parameters
    ----------
    z : ndarray, shape (T,)
        Cardiac channel (oriented so that the beat deflection is positive).
    ctx_end : int
        End of the context (samples).
    period_s : float
        Period estimated from the EEG (s).

    Returns
    -------
    dict
        ``score`` (T,) matched-filter output in units of the context score std,
        ``beats`` (detected anchor times over the whole recording),
        ``beat_score`` (their scores), ``template``, ``threshold``.
    """
    z = np.asarray(z, dtype=np.float64)
    z = z - np.median(z[:ctx_end])
    P = max(int(round(period_s * FS)), 2)
    dist = max(int(min_dist_frac * P), 1)
    half = int(round(half_s * FS))
    n_exp = ctx_end / P
    beats, _ = _count_matched_peaks(z[:ctx_end], dist, n_exp)
    tmpl = None
    for _ in range(n_iter):
        t_new = build_template(z[:ctx_end], beats, half)
        if t_new is None:
            break
        tmpl = t_new
        score_ctx = matched_filter(z[:ctx_end], tmpl)
        beats, _ = _count_matched_peaks(score_ctx, dist, n_exp)
    if tmpl is None:
        tmpl = np.zeros(2 * half + 1); tmpl[half] = 1.0
    score = matched_filter(z, tmpl)
    sd = score[:ctx_end].std() + 1e-12
    score = score / sd
    _, thr = _count_matched_peaks(score[:ctx_end], dist, n_exp)
    cand, props = sps.find_peaks(score, distance=dist, height=thr)
    return {"score": score, "beats": cand, "beat_score": props["peak_heights"],
            "template": tmpl, "threshold": thr}


# --------------------------------------------------------------------------- #
# R-peak timing error (supervisor's metric)
# --------------------------------------------------------------------------- #

def interior_intervals(rpeaks):
    """Midpoint-bounded intervals of the interior beats: list of (r, lo, hi)."""
    return [(rpeaks[j], (rpeaks[j - 1] + rpeaks[j]) // 2, (rpeaks[j] + rpeaks[j + 1]) // 2)
            for j in range(1, len(rpeaks) - 1)]


def signal_errors(signal, rpeaks):
    """Signed error (ms) of argmax(signal) within each interior beat interval
    (identical to scripts/cw4b_peak_error.py::beat_errors)."""
    return [((lo + int(np.argmax(signal[lo:hi]))) - r) / FS * 1000.0
            for r, lo, hi in interior_intervals(rpeaks)]


def detection_errors(det, det_score, rpeaks):
    """Signed error (ms) of the highest-scoring detection within each interior beat interval.

    A beat interval without any detection is a miss (NaN).
    """
    det, det_score = np.asarray(det), np.asarray(det_score)
    out = []
    for r, lo, hi in interior_intervals(rpeaks):
        m = (det >= lo) & (det < hi)
        out.append(((det[m][np.argmax(det_score[m])] - r) / FS * 1000.0) if m.any() else np.nan)
    return out
