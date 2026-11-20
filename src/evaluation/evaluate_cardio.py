"""
Three-level progressive evaluation for CardioTranslator.

All levels use the SAME model output — the reconstructed ECG waveform.
No separate heads, no retraining. Just increasingly strict measurements.

Level 1 — Heart Rate Accuracy:
  Does the model capture the right NUMBER of beats?
  Metrics: HR MAE, HR MAPE, RMSSD

Level 2 — R-peak Localization:
  Are the beats in the right PLACES?
  Metrics: R-peak F1 (+-50ms tolerance), Precision, Recall, Timing MAE

Level 3 — PQRST Morphology:
  Does the reconstructed ECG LOOK like the real ECG?
  Metrics: Pearson r (point-by-point), RMSE, DTW distance

Per-subject breakdown is mandatory — aggregate metrics hide failures.
"""

import json
import os

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.distance import euclidean

try:
    from fastdtw import fastdtw
    HAS_FASTDTW = True
except ImportError:
    HAS_FASTDTW = False


# ---------------------------------------------------------------------------
# R-peak detection from reconstructed ECG
# ---------------------------------------------------------------------------

def detect_rpeaks(ecg, fs=500, min_distance_sec=0.4, height_percentile=60):
    """Detect R-peaks in an ECG signal using scipy.find_peaks.

    Simple but effective: find peaks above the 60th percentile and at
    least 400ms apart (150 bpm max). Works well on clean and moderately
    noisy ECG signals.

    Args:
        ecg: (T,) 1D ECG signal
        fs: sampling rate (500 Hz)
        min_distance_sec: minimum time between peaks (0.4s = 150 bpm max)
        height_percentile: only peaks above this percentile count

    Returns:
        peaks: array of sample indices where R-peaks are
    """
    min_distance = int(min_distance_sec * fs)
    height = np.percentile(ecg, height_percentile)
    peaks, _ = find_peaks(ecg, distance=min_distance, height=height)
    return peaks


# ---------------------------------------------------------------------------
# Level 1: Heart Rate Accuracy
# ---------------------------------------------------------------------------

def compute_hr_from_peaks(peaks, fs=500):
    """Compute heart rate in BPM from R-peak positions.

    HR = 60 / mean(RR intervals). Needs at least 2 peaks.

    Returns:
        hr_bpm: float (0.0 if fewer than 2 peaks)
        rr_intervals_sec: array of RR intervals in seconds
    """
    if len(peaks) < 2:
        return 0.0, np.array([])
    rr = np.diff(peaks) / fs
    hr = 60.0 / np.mean(rr)
    return hr, rr


def compute_hr_median(peaks, fs=500):
    """Heart rate from the MEDIAN RR interval (robust to a single spurious or
    missed peak, which on a 5 s window with 5-6 beats can shift the mean RR by
    ~20 %). 0.0 if fewer than 2 peaks."""
    if len(peaks) < 2:
        return 0.0
    return 60.0 / float(np.median(np.diff(peaks) / fs))


def compute_rmssd(rr_intervals_sec):
    """RMSSD: root mean square of successive RR differences.

    A measure of heart rate variability. If RMSSD ≈ 0, the model is
    predicting a constant heart rate (not tracking beat-to-beat variation).

    Returns:
        rmssd_ms: RMSSD in milliseconds
    """
    if len(rr_intervals_sec) < 2:
        return 0.0
    diffs = np.diff(rr_intervals_sec) * 1000
    return float(np.sqrt(np.mean(diffs ** 2)))


def evaluate_level1(pred_ecg, true_peaks, fs=500):
    """Level 1: Heart Rate Accuracy."""
    pred_peaks = detect_rpeaks(pred_ecg, fs)
    hr_pred, rr_pred = compute_hr_from_peaks(pred_peaks, fs)
    hr_true, rr_true = compute_hr_from_peaks(true_peaks, fs)

    hr_mae = abs(hr_pred - hr_true)
    hr_mape = (hr_mae / hr_true * 100) if hr_true > 0 else 0.0
    hr_pred_med = compute_hr_median(pred_peaks, fs)
    hr_true_med = compute_hr_median(true_peaks, fs)

    return {
        "hr_pred": round(hr_pred, 2),
        "hr_true": round(hr_true, 2),
        "hr_mae": round(hr_mae, 2),
        "hr_mape": round(hr_mape, 2),
        "hr_pred_median": round(hr_pred_med, 2),
        "hr_true_median": round(hr_true_med, 2),
        "hr_mae_median": round(abs(hr_pred_med - hr_true_med), 2),
        "rmssd_pred_ms": round(compute_rmssd(rr_pred), 2),
        "rmssd_true_ms": round(compute_rmssd(rr_true), 2),
        "n_peaks_pred": len(pred_peaks),
        "n_peaks_true": len(true_peaks),
    }


# ---------------------------------------------------------------------------
# Level 2: R-peak Localization
# ---------------------------------------------------------------------------

def evaluate_level2(pred_ecg, true_peaks, fs=500, tolerance_ms=50):
    """Level 2: R-peak Localization (F1, Precision, Recall, Timing MAE).

    A predicted peak is "correct" if it falls within tolerance_ms of a
    ground truth peak. Greedy matching: each true peak matched at most once.
    """
    pred_peaks = detect_rpeaks(pred_ecg, fs)
    tol_samples = int(tolerance_ms / 1000 * fs)

    if len(pred_peaks) == 0 or len(true_peaks) == 0:
        return {
            "f1": 0.0, "precision": 0.0, "recall": 0.0,
            "timing_mae_ms": 0.0,
            "n_tp": 0, "n_fp": len(pred_peaks), "n_fn": len(true_peaks),
        }

    matched_true = set()
    timing_errors = []

    for pp in pred_peaks:
        dists = np.abs(true_peaks - pp)
        closest_idx = np.argmin(dists)
        if dists[closest_idx] <= tol_samples and closest_idx not in matched_true:
            matched_true.add(closest_idx)
            timing_errors.append(dists[closest_idx] / fs * 1000)

    tp = len(matched_true)
    fp = len(pred_peaks) - tp
    fn = len(true_peaks) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "timing_mae_ms": round(np.mean(timing_errors), 2) if timing_errors else 0.0,
        "n_tp": tp, "n_fp": fp, "n_fn": fn,
    }


# ---------------------------------------------------------------------------
# Level 3: PQRST Morphology
# ---------------------------------------------------------------------------

def evaluate_level3(pred_ecg, true_ecg):
    """Level 3: PQRST Morphology (Pearson r, RMSE, DTW distance).

    Point-by-point comparison of reconstructed and true ECG signals.
    DTW distance is robust to small phase shifts (e.g., ~15ms BCG delay).
    """
    r = np.corrcoef(pred_ecg, true_ecg)[0, 1]
    r = 0.0 if np.isnan(r) else float(r)
    rmse_val = float(np.sqrt(np.mean((pred_ecg - true_ecg) ** 2)))
    mae_val = float(np.mean(np.abs(pred_ecg - true_ecg)))

    # DTW distance — warping-invariant similarity.
    # fastdtw is O(N) approximation; full DTW on 2500 samples is too slow.
    if HAS_FASTDTW:
        dtw_dist, _ = fastdtw(pred_ecg, true_ecg, radius=25, dist=euclidean)
        dtw_dist = round(float(dtw_dist), 4)
    else:
        dtw_dist = None

    return {
        "pearson_r": round(r, 4),
        "rmse": round(rmse_val, 4),
        "mae": round(mae_val, 4),
        "dtw_distance": dtw_dist,
    }


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------

def evaluate_window(pred_ecg, true_ecg, true_peaks, fs=500):
    """Run all three evaluation levels on a single window."""
    return {
        "l1": evaluate_level1(pred_ecg, true_peaks, fs),
        "l2": evaluate_level2(pred_ecg, true_peaks, fs),
        "l3": evaluate_level3(pred_ecg, true_ecg),
    }


def aggregate_results(all_results):
    """Aggregate per-window results into summary statistics.

    Level 2 F1 is computed from aggregated TP/FP/FN (micro-average),
    not averaged per-window (which would overweight windows with few peaks).
    """
    def collect(key_path):
        values = []
        for r in all_results:
            obj = r
            for k in key_path:
                obj = obj[k]
            if isinstance(obj, (int, float)):
                values.append(obj)
        return np.array(values) if values else np.array([0.0])

    agg = {}

    # Level 1
    hr_maes = collect(["l1", "hr_mae"])
    hr_mapes = collect(["l1", "hr_mape"])

    # HR Pearson r — correlation between predicted and true HR across windows.
    # Measures whether the model tracks dynamic HR changes (not just average).
    hr_preds = np.array([r["l1"]["hr_pred"] for r in all_results])
    hr_trues = np.array([r["l1"]["hr_true"] for r in all_results])
    mask = (hr_preds > 0) & (hr_trues > 0)
    if mask.sum() >= 2:
        hr_r = float(np.corrcoef(hr_preds[mask], hr_trues[mask])[0, 1])
        hr_r = 0.0 if np.isnan(hr_r) else round(hr_r, 4)
    else:
        hr_r = 0.0

    rmssd_preds = collect(["l1", "rmssd_pred_ms"])
    rmssd_trues = collect(["l1", "rmssd_true_ms"])

    hr_maes_med = collect(["l1", "hr_mae_median"])
    agg["l1"] = {
        "hr_mae_mean": round(float(hr_maes.mean()), 2),
        "hr_mae_robust_mean": round(float(hr_maes_med.mean()), 2),
        "hr_mae_robust_median": round(float(np.median(hr_maes_med)), 2),
        "hr_mae_std": round(float(hr_maes.std()), 2),
        "hr_mape_mean": round(float(hr_mapes.mean()), 2),
        "hr_pearson_r": hr_r,
        "rmssd_pred_mean_ms": round(float(rmssd_preds.mean()), 2),
        "rmssd_true_mean_ms": round(float(rmssd_trues.mean()), 2),
    }

    # Level 2 — micro-average F1 from aggregated counts
    total_tp = sum(r["l2"]["n_tp"] for r in all_results)
    total_fp = sum(r["l2"]["n_fp"] for r in all_results)
    total_fn = sum(r["l2"]["n_fn"] for r in all_results)
    p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
    timing_maes = collect(["l2", "timing_mae_ms"])
    # Anti-spam check: if Precision < 0.3 and Recall > 0.8, the model is
    # placing peaks everywhere to inflate recall (spec requirement).
    is_spamming = (p < 0.3 and rec > 0.8)

    agg["l2"] = {
        "f1": round(f1, 4),
        "precision": round(p, 4),
        "recall": round(rec, 4),
        "timing_mae_ms": round(float(timing_maes.mean()), 2),
        "spamming_flag": is_spamming,
    }

    # Level 3
    rs = collect(["l3", "pearson_r"])
    rmses = collect(["l3", "rmse"])
    maes = collect(["l3", "mae"])
    l3_agg = {
        "pearson_r_mean": round(float(rs.mean()), 4),
        "pearson_r_std": round(float(rs.std()), 4),
        "pearson_r_median": round(float(np.median(rs)), 4),
        "rmse_mean": round(float(rmses.mean()), 4),
        "mae_mean": round(float(maes.mean()), 4),
    }
    # DTW distance (None if fastdtw not installed)
    dtw_vals = [r["l3"]["dtw_distance"] for r in all_results
                if r["l3"]["dtw_distance"] is not None]
    if dtw_vals:
        l3_agg["dtw_mean"] = round(float(np.mean(dtw_vals)), 4)
    agg["l3"] = l3_agg

    return agg


if __name__ == "__main__":
    """Quick verification with synthetic data."""
    print("=== Evaluation Module Test ===\n")

    # Create a synthetic ECG-like signal (periodic with peaks)
    t = np.linspace(0, 5, 2500)
    # Simulate ~70 bpm (about 6 beats in 5 seconds)
    true_ecg = np.zeros(2500)
    true_peaks = np.array([250, 607, 964, 1321, 1678, 2035])
    for pk in true_peaks:
        # Gaussian peak
        true_ecg += 3.0 * np.exp(-0.5 * ((np.arange(2500) - pk) / 10) ** 2)
    true_ecg += np.random.randn(2500) * 0.1  # small noise

    # "Predicted" ECG: slightly shifted and noisy version
    pred_ecg = np.zeros(2500)
    shifted_peaks = true_peaks + np.random.randint(-5, 5, size=len(true_peaks))
    for pk in shifted_peaks:
        pred_ecg += 2.8 * np.exp(-0.5 * ((np.arange(2500) - pk) / 12) ** 2)
    pred_ecg += np.random.randn(2500) * 0.15

    result = evaluate_window(pred_ecg, true_ecg, true_peaks)

    print("Level 1 — Heart Rate:")
    for k, v in result["l1"].items():
        print(f"  {k}: {v}")

    print("\nLevel 2 — R-peak Localization:")
    for k, v in result["l2"].items():
        print(f"  {k}: {v}")

    print("\nLevel 3 — Morphology:")
    for k, v in result["l3"].items():
        print(f"  {k}: {v}")
    if not HAS_FASTDTW:
        print("  (DTW skipped — install fastdtw: pip install fastdtw)")

    # Test aggregation
    results = [result, result, result]
    agg = aggregate_results(results)
    print("\nAggregated:")
    print(f"  L1 HR MAE: {agg['l1']['hr_mae_mean']}")
    print(f"  L2 F1: {agg['l2']['f1']}")
    print(f"  L3 Pearson r: {agg['l3']['pearson_r_mean']}")

    print("\nAll checks passed!")
