"""
Random baseline for R-peak detection F1.

Generates random peaks at typical heart rate intervals and computes F1
against real R-peak annotations. This tells us whether Exp B1's F1=0.197
is meaningful or just chance.

Usage:
    python3 scripts/random_baseline_f1.py --data-dir data/WP2
"""

import argparse
import os

import numpy as np
import scipy.io as sio
import scipy.signal as signal


def make_rpeak_heatmap(r_peaks, length, sigma=10):
    heatmap = np.zeros(length, dtype=np.float32)
    positions = np.arange(length, dtype=np.float32)
    for rp in r_peaks:
        heatmap += np.exp(-0.5 * ((positions - rp) / sigma) ** 2)
    np.clip(heatmap, 0.0, 1.0, out=heatmap)
    return heatmap


def heatmap_to_peaks(heatmap, threshold=0.5, min_distance=200):
    peaks, _ = signal.find_peaks(heatmap, distance=min_distance, height=threshold)
    return peaks


def rpeak_f1(pred_peaks, true_peaks, tolerance=25):
    if len(pred_peaks) == 0 and len(true_peaks) == 0:
        return 1.0, 1.0, 1.0, 0.0
    if len(pred_peaks) == 0:
        return 0.0, 0.0, 0.0, 0.0
    if len(true_peaks) == 0:
        return 0.0, 0.0, 0.0, 0.0

    matched = set()
    timing_errors = []
    for pp in pred_peaks:
        dists = np.abs(true_peaks - pp)
        nearest = np.argmin(dists)
        if dists[nearest] <= tolerance and nearest not in matched:
            matched.add(nearest)
            timing_errors.append(dists[nearest] * 2.0)  # samples -> ms at 500Hz

    tp = len(matched)
    fp = len(pred_peaks) - tp
    fn = len(true_peaks) - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    mae = float(np.mean(timing_errors)) if timing_errors else 0
    return f1, prec, rec, mae


def random_peaks_uniform(window_len, n_peaks):
    """Place n_peaks at random positions in the window."""
    return np.sort(np.random.randint(0, window_len, size=n_peaks))


def random_peaks_periodic(window_len, avg_ibi_samples):
    """Place peaks at regular intervals with random phase offset."""
    phase = np.random.randint(0, avg_ibi_samples)
    peaks = np.arange(phase, window_len, avg_ibi_samples)
    return peaks


def random_peaks_periodic_jittered(window_len, avg_ibi_samples, jitter_std=25):
    """Regular intervals + Gaussian jitter."""
    phase = np.random.randint(0, avg_ibi_samples)
    peaks = np.arange(phase, window_len, avg_ibi_samples, dtype=np.float64)
    peaks += np.random.normal(0, jitter_std, size=len(peaks))
    peaks = np.clip(peaks, 0, window_len - 1).astype(np.int64)
    return np.sort(peaks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/WP2")
    parser.add_argument("--n-trials", type=int, default=100,
                        help="Random trials per window")
    parser.add_argument("--max-subjects", type=int, default=10)
    args = parser.parse_args()

    # Find subjects with ECG annotations
    files = os.listdir(args.data_dir)
    subjects = sorted({
        f.replace(".mat", "") for f in files
        if f.endswith(".mat") and f.startswith("P") and "_" not in f
    })[:args.max_subjects]

    print(f"Testing {len(subjects)} subjects, {args.n_trials} random trials each\n")

    window_len = 2500  # 5 seconds
    stride = 500       # 1 second
    sigma = 10

    # Accumulate across all windows
    results = {
        "uniform": {"f1s": [], "maes": []},
        "periodic": {"f1s": [], "maes": []},
        "periodic_jitter": {"f1s": [], "maes": []},
    }
    n_windows_total = 0

    for sid in subjects:
        ecg_mat = sio.loadmat(os.path.join(args.data_dir, f"{sid}.mat"))
        r_peaks = ecg_mat["R_peak"].flatten().astype(np.int64)
        ecg = ecg_mat["ECG_i"].flatten()
        T = len(ecg)

        # Compute subject's average IBI
        ibis = np.diff(r_peaks)
        avg_ibi = int(np.median(ibis))

        n_windows = (T - window_len) // stride + 1

        for w in range(n_windows):
            start = w * stride
            end = start + window_len

            # True peaks in this window
            mask = (r_peaks >= start) & (r_peaks < end)
            true_local = r_peaks[mask] - start

            if len(true_local) == 0:
                continue

            n_windows_total += 1
            n_true = len(true_local)

            # Run N random trials for each strategy
            for trial in range(args.n_trials):
                # 1. Uniform random
                pred = random_peaks_uniform(window_len, n_true)
                f1, _, _, mae = rpeak_f1(pred, true_local)
                results["uniform"]["f1s"].append(f1)
                if mae > 0:
                    results["uniform"]["maes"].append(mae)

                # 2. Periodic (regular intervals, random phase)
                pred = random_peaks_periodic(window_len, avg_ibi)
                f1, _, _, mae = rpeak_f1(pred, true_local)
                results["periodic"]["f1s"].append(f1)
                if mae > 0:
                    results["periodic"]["maes"].append(mae)

                # 3. Periodic + jitter
                pred = random_peaks_periodic_jittered(window_len, avg_ibi, jitter_std=25)
                f1, _, _, mae = rpeak_f1(pred, true_local)
                results["periodic_jitter"]["f1s"].append(f1)
                if mae > 0:
                    results["periodic_jitter"]["maes"].append(mae)

    print(f"Total windows evaluated: {n_windows_total}")
    print(f"Random trials per strategy: {n_windows_total * args.n_trials:,}\n")

    print("=" * 65)
    print(f"{'Strategy':<25} {'Mean F1':>10} {'Median F1':>10} {'Timing MAE':>12}")
    print("=" * 65)

    for name, data in results.items():
        f1s = np.array(data["f1s"])
        maes = np.array(data["maes"]) if data["maes"] else np.array([0])
        print(f"{name:<25} {f1s.mean():>10.4f} {np.median(f1s):>10.4f} {maes.mean():>10.1f}ms")

    print("=" * 65)
    print(f"\n{'Exp B1 (TCN model)':<25} {'0.1970':>10} {'':>10} {'24.8':>10}ms")
    print()

    # Verdict
    best_random = max(np.mean(results[k]["f1s"]) for k in results)
    model_f1 = 0.197
    ratio = model_f1 / best_random if best_random > 0 else float('inf')

    print(f"Best random baseline F1: {best_random:.4f}")
    print(f"Model F1 / Random F1:    {ratio:.1f}x")
    print()
    if ratio > 3:
        print("VERDICT: Model is SIGNIFICANTLY above chance.")
        print("         BCG signal is likely being detected.")
    elif ratio > 1.5:
        print("VERDICT: Model is MODERATELY above chance.")
        print("         Some BCG detection, but weak.")
    else:
        print("VERDICT: Model is BARELY above chance.")
        print("         F1=0.197 may be mostly luck.")


if __name__ == "__main__":
    main()
