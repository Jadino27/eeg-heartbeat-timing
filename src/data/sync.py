"""
Re-synchronisation of the ECG to the EEG time base (WP2).

The ECG of WP2 was recorded by a separate device and aligned to the EEG
upstream; the alignment is off by a fixed per-subject offset plus a clock drift
common to all subjects (EXPERIMENTS_CARDIOWAVE.md, "EEG-ECG synchronisation
offset"; table from src/data/estimate_sync.py).

Model: lat(t) = offset_ms + drift_ms_per_min * t_min is the time of the
cardiac event in the EEG minus its time in the ECG. Re-synchronising moves the
ECG (and its R-peak annotations) by lat(t) onto the EEG time base; no ECG or EEG
value is altered, only which ECG instant is paired with which EEG sample. The
EEG is untouched apart from cropping both signals to the span where the shifted
ECG exists.
"""

import numpy as np

FS = 500


def lat_samples(n, offset_ms, drift_ms_per_min):
    """lat(t) in samples at EEG sample indices n."""
    t_min = np.asarray(n, dtype=float) / FS / 60.0
    return (offset_ms + drift_ms_per_min * t_min) * FS / 1000.0


def resynchronise(eeg, ecg, rpeaks, offset_ms, drift_ms_per_min):
    """Move the ECG onto the EEG time base and crop both to the valid span.

    The cardiac event at ECG sample m appears in the EEG at m + lat(m), so the
    re-synchronised ECG is ecg_new[n] = ecg(n - lat(n)) (linear interpolation;
    lat changes by < 0.03 samples per second, so lat(n) ~ lat(m)).

    Parameters
    ----------
    eeg : ndarray, shape (C, T)
    ecg : ndarray, shape (T,)
    rpeaks : ndarray, shape (N,)
        R-peak sample indices on the original ECG.
    offset_ms, drift_ms_per_min : float
        Synchronisation model (src/data/estimate_sync.py).

    Returns
    -------
    eeg_c : ndarray, shape (C, T')
    ecg_c : ndarray, shape (T',)
    rpeaks_c : ndarray, shape (N',) int64
        R-peaks on the cropped EEG time base.
    info : dict
        ``start`` (first kept EEG sample), ``T_out``, ``lat_start_ms``, ``lat_end_ms``.
    """
    T = ecg.shape[0]
    n = np.arange(T)
    src = n - lat_samples(n, offset_ms, drift_ms_per_min)
    valid = np.flatnonzero((src >= 0) & (src <= T - 1))
    start, stop = int(valid[0]), int(valid[-1]) + 1
    ecg_new = np.interp(src[start:stop], n, ecg)
    r_new = rpeaks + lat_samples(rpeaks, offset_ms, drift_ms_per_min) - start
    r_new = np.round(r_new).astype(np.int64)
    r_new = r_new[(r_new >= 0) & (r_new < stop - start)]
    info = {"start": start, "T_out": stop - start,
            "lat_start_ms": float(lat_samples(0, offset_ms, drift_ms_per_min) * 1000 / FS),
            "lat_end_ms": float(lat_samples(T - 1, offset_ms, drift_ms_per_min) * 1000 / FS)}
    return eeg[:, start:stop], ecg_new, r_new, info
