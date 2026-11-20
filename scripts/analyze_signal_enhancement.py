"""
Signal enhancement analysis: TKEO and CSP for cardiac artifact extraction from EEG.

Tests two signal enhancement techniques on raw EEG data to assess whether they
improve the correlation between EEG channels and the ECG reference signal.

Techniques:
    1. TKEO (Teager-Kaiser Energy Operator): psi[n] = x[n]^2 - x[n-1]*x[n+1]
       Amplifies AM-FM components (like cardiac artifact) relative to background.
    2. CSP (Common Spatial Patterns): learns spatial filters that maximize the
       variance ratio between cardiac windows (around R-peaks) and non-cardiac
       windows (between R-peaks).

Usage:
    python scripts/analyze_signal_enhancement.py --data-dir data/WP2
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.io as sio
import scipy.signal as signal
import scipy.linalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---- Configuration -------------------------------------------------------

SUBJECTS = ["P010", "P017", "P030", "P050", "P019", "P040"]
FS = 500
CSP_HALF_WIN = 100  # 100 samples = 200ms window (100 before, 100 after R-peak)
CSP_N_COMPONENTS = 3


# ---- Filtering ------------------------------------------------------------

def bandpass_notch(data, fs=500, lo=0.5, hi=40.0, notch=50.0):
    """Bandpass filter + 50Hz notch.

    Parameters
    ----------
    data : ndarray
        (channels, T) or (T,) signal.
    fs : float
        Sampling frequency.
    lo, hi : float
        Bandpass cutoff frequencies.
    notch : float
        Notch frequency.

    Returns
    -------
    ndarray
        Filtered signal, same shape as input.
    """
    sos_bp = signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    out = signal.sosfiltfilt(sos_bp, data, axis=-1)
    b, a = signal.iirnotch(notch, 30.0, fs)
    out = signal.filtfilt(b, a, out, axis=-1)
    return out


# ---- TKEO -----------------------------------------------------------------

def tkeo(x):
    """Teager-Kaiser Energy Operator applied along the last axis.

    psi[n] = x[n]^2 - x[n-1] * x[n+1]

    Parameters
    ----------
    x : ndarray
        Input signal. TKEO is computed along the last axis.

    Returns
    -------
    ndarray
        TKEO output, same shape as input. Boundary samples are set to 0.
    """
    psi = np.zeros_like(x)
    psi[..., 1:-1] = x[..., 1:-1] ** 2 - x[..., :-2] * x[..., 2:]
    return np.abs(psi)


# ---- CSP ------------------------------------------------------------------

def extract_csp_filters(eeg, r_peaks, n_components=3):
    """Compute CSP spatial filters that maximize cardiac vs non-cardiac variance.

    Parameters
    ----------
    eeg : ndarray
        (C, T) filtered EEG data.
    r_peaks : ndarray
        R-peak sample indices.
    n_components : int
        Number of top CSP components to return.

    Returns
    -------
    W : ndarray
        (C, n_components) spatial filter matrix. Apply as W.T @ eeg.
    eigenvalues : ndarray
        Corresponding eigenvalues (higher = more cardiac).
    """
    n_ch, T = eeg.shape

    # --- Build cardiac windows (condition A): centered at R-peaks ---
    cardiac_windows = []
    for rp in r_peaks:
        start = rp - CSP_HALF_WIN
        end = rp + CSP_HALF_WIN
        if start < 0 or end > T:
            continue
        cardiac_windows.append(eeg[:, start:end])

    # --- Build non-cardiac windows (condition B): centered between R-peaks ---
    noncardiac_windows = []
    for i in range(len(r_peaks) - 1):
        mid = (r_peaks[i] + r_peaks[i + 1]) // 2
        start = mid - CSP_HALF_WIN
        end = mid + CSP_HALF_WIN
        if start < 0 or end > T:
            continue
        noncardiac_windows.append(eeg[:, start:end])

    if len(cardiac_windows) < 5 or len(noncardiac_windows) < 5:
        raise ValueError(
            f"Too few windows: {len(cardiac_windows)} cardiac, "
            f"{len(noncardiac_windows)} non-cardiac"
        )

    # --- Compute mean covariance matrices ---
    def mean_cov(windows):
        covs = []
        for w in windows:
            # Normalize each window to unit trace for numerical stability
            c = np.cov(w)
            trace = np.trace(c)
            if trace > 0:
                covs.append(c / trace)
        return np.mean(covs, axis=0)

    C_a = mean_cov(cardiac_windows)
    C_b = mean_cov(noncardiac_windows)

    # --- Solve generalized eigenvalue problem ---
    # C_a @ w = lambda * (C_a + C_b) @ w
    # Eigenvalues near 1 = cardiac-dominant, near 0 = non-cardiac
    C_sum = C_a + C_b

    # Add small regularization for numerical stability
    C_sum += np.eye(n_ch) * 1e-10

    eigenvalues, eigenvectors = scipy.linalg.eigh(C_a, C_sum)

    # Top components are the last ones (highest eigenvalues)
    idx = np.argsort(eigenvalues)[::-1][:n_components]
    W = eigenvectors[:, idx]
    top_eigenvalues = eigenvalues[idx]

    return W, top_eigenvalues


# ---- Correlation ----------------------------------------------------------

def abs_pearson_r(x, y):
    """Absolute Pearson correlation between two 1D signals.

    Parameters
    ----------
    x, y : ndarray
        1D signals of the same length.

    Returns
    -------
    float
        |r| value.
    """
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2))
    if denom < 1e-12:
        return 0.0
    return abs(np.sum(x * y) / denom)


# ---- Data loading ---------------------------------------------------------

def load_subject(data_dir, subject_id):
    """Load raw EEG (128ch), ECG, and R-peaks for a subject.

    Parameters
    ----------
    data_dir : str
        Path to the WP2 data directory.
    subject_id : str
        Subject identifier (e.g. 'P010').

    Returns
    -------
    eeg_128 : ndarray
        (128, T) raw EEG data.
    ecg : ndarray
        (T,) ECG signal.
    r_peaks : ndarray
        R-peak sample indices.
    channel_labels : list of str
        128 channel labels.
    """
    raw_mat = sio.loadmat(os.path.join(data_dir, f"{subject_id}_raw.mat"))
    ecg_mat = sio.loadmat(os.path.join(data_dir, f"{subject_id}.mat"))

    eeg_128 = raw_mat["EEG"][0, 0]["data"]  # (128, T)
    ecg = ecg_mat["ECG_i"].flatten()
    r_peaks = ecg_mat["R_peak"].flatten().astype(np.int64)

    channel_labels = [
        str(ch["labels"][0]) for ch in raw_mat["EEG"][0, 0]["chanlocs"][0]
    ]

    # Align lengths
    T = min(eeg_128.shape[1], ecg.shape[0])
    eeg_128 = eeg_128[:, :T].astype(np.float64)
    ecg = ecg[:T].astype(np.float64)
    r_peaks = r_peaks[r_peaks < T]

    return eeg_128, ecg, r_peaks, channel_labels


# ---- Per-subject analysis -------------------------------------------------

def analyze_subject(data_dir, subject_id):
    """Run raw, TKEO, and CSP analysis on a single subject.

    Parameters
    ----------
    data_dir : str
        Path to WP2 data directory.
    subject_id : str
        Subject ID.

    Returns
    -------
    dict
        Results dictionary with correlations and metadata.
    """
    print(f"\n--- {subject_id} ---")
    eeg_128, ecg, r_peaks, ch_labels = load_subject(data_dir, subject_id)
    n_ch, T = eeg_128.shape
    print(f"  EEG: {eeg_128.shape}, ECG: {ecg.shape}, R-peaks: {len(r_peaks)}")

    # --- Standard bandpass + notch (0.5-40 Hz) ---
    eeg_filtered = bandpass_notch(eeg_128, fs=FS, lo=0.5, hi=40.0)
    ecg_filtered = bandpass_notch(ecg.reshape(1, -1), fs=FS, lo=0.5, hi=40.0).flatten()

    # --- Raw correlations (filtered EEG vs filtered ECG) ---
    raw_corrs = np.array([abs_pearson_r(eeg_filtered[i], ecg_filtered) for i in range(n_ch)])
    raw_best_idx = np.argmax(raw_corrs)
    raw_best_r = raw_corrs[raw_best_idx]
    raw_best_ch = ch_labels[raw_best_idx]
    print(f"  Raw best |r| = {raw_best_r:.4f} (ch {raw_best_ch}, idx {raw_best_idx})")

    # --- TKEO (narrower band: 0.5-15 Hz to reduce HF noise amplification) ---
    eeg_tkeo_input = bandpass_notch(eeg_128, fs=FS, lo=0.5, hi=15.0)
    eeg_tkeo = tkeo(eeg_tkeo_input)
    ecg_abs = np.abs(ecg_filtered)  # TKEO outputs energy, compare with |ECG|

    tkeo_corrs = np.array([abs_pearson_r(eeg_tkeo[i], ecg_abs) for i in range(n_ch)])
    tkeo_best_idx = np.argmax(tkeo_corrs)
    tkeo_best_r = tkeo_corrs[tkeo_best_idx]
    tkeo_best_ch = ch_labels[tkeo_best_idx]
    print(f"  TKEO best |r| = {tkeo_best_r:.4f} (ch {tkeo_best_ch}, idx {tkeo_best_idx})")

    # --- CSP ---
    try:
        W, csp_eigenvalues = extract_csp_filters(eeg_filtered, r_peaks, CSP_N_COMPONENTS)
        csp_components = W.T @ eeg_filtered  # (n_components, T)

        csp_corrs = np.array([abs_pearson_r(csp_components[i], ecg_filtered)
                              for i in range(CSP_N_COMPONENTS)])
        csp_best_idx = np.argmax(csp_corrs)
        csp_best_r = csp_corrs[csp_best_idx]
        csp_all_r = csp_corrs.tolist()
        csp_eigenvalues_list = csp_eigenvalues.tolist()
        print(f"  CSP best |r| = {csp_best_r:.4f} (component {csp_best_idx})")
        print(f"  CSP all |r| = {[f'{c:.4f}' for c in csp_corrs]}")
        print(f"  CSP eigenvalues = {[f'{e:.4f}' for e in csp_eigenvalues]}")
        csp_error = None
    except Exception as e:
        print(f"  CSP FAILED: {e}")
        csp_best_r = 0.0
        csp_best_idx = -1
        csp_all_r = []
        csp_eigenvalues_list = []
        csp_components = None
        csp_error = str(e)

    result = {
        "subject": subject_id,
        "n_channels": n_ch,
        "n_samples": T,
        "n_rpeaks": len(r_peaks),
        "raw_best_r": float(raw_best_r),
        "raw_best_ch": raw_best_ch,
        "raw_best_idx": int(raw_best_idx),
        "raw_median_r": float(np.median(raw_corrs)),
        "tkeo_best_r": float(tkeo_best_r),
        "tkeo_best_ch": tkeo_best_ch,
        "tkeo_best_idx": int(tkeo_best_idx),
        "tkeo_median_r": float(np.median(tkeo_corrs)),
        "csp_best_r": float(csp_best_r),
        "csp_best_idx": int(csp_best_idx),
        "csp_all_r": csp_all_r,
        "csp_eigenvalues": csp_eigenvalues_list,
        "csp_error": csp_error,
    }

    # Stash arrays for plotting (not serialized)
    result["_eeg_filtered"] = eeg_filtered
    result["_eeg_tkeo"] = eeg_tkeo
    result["_csp_components"] = csp_components
    result["_ecg_filtered"] = ecg_filtered
    result["_r_peaks"] = r_peaks
    result["_raw_best_idx"] = raw_best_idx
    result["_tkeo_best_idx"] = tkeo_best_idx
    result["_ch_labels"] = ch_labels

    return result


# ---- Plotting -------------------------------------------------------------

def plot_comparison_bars(results, output_path):
    """Grouped bar chart: raw vs TKEO vs CSP for each subject.

    Parameters
    ----------
    results : list of dict
        Per-subject results.
    output_path : str
        Path to save the figure.
    """
    subjects = [r["subject"] for r in results]
    raw_vals = [r["raw_best_r"] for r in results]
    tkeo_vals = [r["tkeo_best_r"] for r in results]
    csp_vals = [r["csp_best_r"] for r in results]

    x = np.arange(len(subjects))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    bars_raw = ax.bar(x - width, raw_vals, width, label="Raw (best ch)", color="#4878CF")
    bars_tkeo = ax.bar(x, tkeo_vals, width, label="TKEO (best ch)", color="#6ACC65")
    bars_csp = ax.bar(x + width, csp_vals, width, label="CSP (best comp)", color="#D65F5F")

    # Add value labels on bars
    for bars in [bars_raw, bars_tkeo, bars_csp]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.3f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Subject")
    ax.set_ylabel("|Pearson r| with ECG")
    ax.set_title("Signal Enhancement Comparison: Raw vs TKEO vs CSP\n"
                 "(max |r| between EEG channel/component and ECG reference)")
    ax.set_xticks(x)
    ax.set_xticklabels(subjects)
    ax.legend()
    ax.set_ylim(0, max(max(raw_vals), max(tkeo_vals), max(csp_vals)) * 1.25)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {output_path}")


def plot_timeseries(result, output_path):
    """4-panel time series plot for a single subject (P010).

    Panels: (a) best raw channel, (b) TKEO of best TKEO channel,
    (c) best CSP component, (d) ECG reference. All with R-peak markers.

    Parameters
    ----------
    result : dict
        Single subject result with internal arrays.
    output_path : str
        Path to save the figure.
    """
    sid = result["subject"]
    eeg = result["_eeg_filtered"]
    eeg_tkeo = result["_eeg_tkeo"]
    csp = result["_csp_components"]
    ecg = result["_ecg_filtered"]
    r_peaks = result["_r_peaks"]
    raw_idx = result["_raw_best_idx"]
    tkeo_idx = result["_tkeo_best_idx"]
    ch_labels = result["_ch_labels"]

    # Show 5 seconds starting from 10s into the recording
    start = 10 * FS
    end = start + 5 * FS
    t = np.arange(start, end) / FS

    # R-peaks in this window
    rp_mask = (r_peaks >= start) & (r_peaks < end)
    rp_local = r_peaks[rp_mask]

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

    # (a) Best raw channel
    raw_ch = eeg[raw_idx, start:end]
    axes[0].plot(t, raw_ch, "b-", linewidth=0.8)
    for rp in rp_local:
        axes[0].axvline(rp / FS, color="r", alpha=0.4, linewidth=1)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(f"(a) Best raw channel: {ch_labels[raw_idx]} "
                      f"(|r| = {result['raw_best_r']:.4f})")

    # (b) TKEO of best TKEO channel
    tkeo_ch = eeg_tkeo[tkeo_idx, start:end]
    axes[1].plot(t, tkeo_ch, "g-", linewidth=0.8)
    for rp in rp_local:
        axes[1].axvline(rp / FS, color="r", alpha=0.4, linewidth=1)
    axes[1].set_ylabel("TKEO energy")
    axes[1].set_title(f"(b) TKEO of best channel: {ch_labels[tkeo_idx]} "
                      f"(|r| = {result['tkeo_best_r']:.4f})")

    # (c) Best CSP component
    if csp is not None:
        csp_idx = result["csp_best_idx"]
        csp_ch = csp[csp_idx, start:end]
        axes[2].plot(t, csp_ch, color="#D65F5F", linewidth=0.8)
        for rp in rp_local:
            axes[2].axvline(rp / FS, color="r", alpha=0.4, linewidth=1)
        axes[2].set_ylabel("Amplitude")
        axes[2].set_title(f"(c) Best CSP component (idx {csp_idx}) "
                          f"(|r| = {result['csp_best_r']:.4f})")
    else:
        axes[2].text(0.5, 0.5, "CSP failed for this subject",
                     transform=axes[2].transAxes, ha="center", va="center")
        axes[2].set_title("(c) CSP component — unavailable")

    # (d) ECG reference
    ecg_seg = ecg[start:end]
    axes[3].plot(t, ecg_seg, "k-", linewidth=0.8)
    for rp in rp_local:
        axes[3].axvline(rp / FS, color="r", alpha=0.4, linewidth=1)
    axes[3].set_ylabel("Amplitude")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("(d) ECG reference (bandpass filtered)")

    fig.suptitle(f"Signal Enhancement Time Series - {sid} (5s segment)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ---- Main -----------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze TKEO and CSP signal enhancement for cardiac extraction"
    )
    parser.add_argument("--data-dir", default="data/WP2",
                        help="Path to WP2 data directory")
    args = parser.parse_args()

    data_dir = args.data_dir

    # Verify data directory
    if not os.path.isdir(data_dir):
        print(f"ERROR: Data directory not found: {data_dir}")
        sys.exit(1)

    # Check all subjects exist
    for sid in SUBJECTS:
        for suffix in ["_raw.mat", ".mat"]:
            path = os.path.join(data_dir, f"{sid}{suffix}")
            if not os.path.exists(path):
                print(f"ERROR: Missing file: {path}")
                sys.exit(1)

    # ---- Run analysis ----
    print("=" * 60)
    print("Signal Enhancement Analysis: TKEO + CSP")
    print("=" * 60)

    results = []
    for sid in SUBJECTS:
        r = analyze_subject(data_dir, sid)
        results.append(r)

    # ---- Print markdown table ----
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print()
    print("| Subject | Raw best |r| | Raw ch | TKEO best |r| | TKEO ch | CSP best |r| | CSP comp |")
    print("|---------|-------------|--------|---------------|---------|--------------|----------|")
    for r in results:
        csp_comp = f"{r['csp_best_idx']}" if r["csp_error"] is None else "FAIL"
        print(f"| {r['subject']} | {r['raw_best_r']:.4f} | {r['raw_best_ch']} | "
              f"{r['tkeo_best_r']:.4f} | {r['tkeo_best_ch']} | "
              f"{r['csp_best_r']:.4f} | {csp_comp} |")

    # Summary statistics
    raw_mean = np.mean([r["raw_best_r"] for r in results])
    tkeo_mean = np.mean([r["tkeo_best_r"] for r in results])
    csp_mean = np.mean([r["csp_best_r"] for r in results])
    print(f"| **Mean** | **{raw_mean:.4f}** | | **{tkeo_mean:.4f}** | | **{csp_mean:.4f}** | |")
    print()

    tkeo_gain = (tkeo_mean - raw_mean) / raw_mean * 100
    csp_gain = (csp_mean - raw_mean) / raw_mean * 100
    print(f"TKEO improvement over raw: {tkeo_gain:+.1f}%")
    print(f"CSP improvement over raw:  {csp_gain:+.1f}%")

    # ---- Save outputs ----
    # Ensure output directories
    os.makedirs("figures", exist_ok=True)
    os.makedirs("eda_output/json", exist_ok=True)

    # 1. Grouped bar chart
    plot_comparison_bars(results, "figures/signal_enhancement_comparison.png")

    # 2. Time series for P010
    p010_result = next(r for r in results if r["subject"] == "P010")
    plot_timeseries(p010_result, "figures/signal_enhancement_timeseries.png")

    # 3. JSON results (strip internal arrays)
    json_results = []
    for r in results:
        jr = {k: v for k, v in r.items() if not k.startswith("_")}
        json_results.append(jr)

    json_output = {
        "description": "Signal enhancement comparison: raw vs TKEO vs CSP",
        "subjects": SUBJECTS,
        "methods": ["raw_bandpass_0.5-40Hz", "tkeo_bandpass_0.5-15Hz", "csp_top3"],
        "summary": {
            "raw_mean_best_r": float(raw_mean),
            "tkeo_mean_best_r": float(tkeo_mean),
            "csp_mean_best_r": float(csp_mean),
            "tkeo_gain_pct": float(tkeo_gain),
            "csp_gain_pct": float(csp_gain),
        },
        "per_subject": json_results,
    }

    json_path = "eda_output/json/signal_enhancement_results.json"
    with open(json_path, "w") as f:
        json.dump(json_output, f, indent=2)
    print(f"Saved: {json_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
