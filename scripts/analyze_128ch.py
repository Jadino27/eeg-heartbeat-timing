"""
Analyze all 128 EEG channels' correlation with ECG to determine whether
the 38 channels dropped during preprocessing carry the strongest cardiac signal.

Loads raw (128ch) and prepro (90ch) data for multiple subjects, computes
|Pearson r| between each bandpass-filtered EEG channel and bandpass-filtered
ECG, and produces:
  - Bar chart of |r| for all 128 channels (kept vs dropped), sorted by |r|
  - Box plot comparing |r| distributions of kept vs dropped channels
  - JSON with per-channel results

Usage:
    python scripts/analyze_128ch.py --data-dir data/WP2
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.io as sio
import scipy.signal as signal
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SUBJECTS = ["P010", "P017", "P030", "P050"]
FS = 500


def bandpass_notch(data, fs=500, lo=0.5, hi=40.0, notch=50.0):
    """Bandpass 0.5-40 Hz + 50 Hz notch filter.

    Parameters
    ----------
    data : ndarray
        1D or 2D array. If 2D, filtering is applied along axis=1 (time axis).
    fs : float
        Sampling rate in Hz.
    lo, hi : float
        Bandpass cutoff frequencies.
    notch : float
        Notch filter center frequency.

    Returns
    -------
    ndarray
        Filtered data, same shape as input.
    """
    axis = 1 if data.ndim == 2 else -1
    sos_bp = signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    data = signal.sosfiltfilt(sos_bp, data, axis=axis)
    b, a = signal.iirnotch(notch, 30.0, fs)
    data = signal.filtfilt(b, a, data, axis=axis)
    return data


def load_subject(data_dir, sid):
    """Load raw EEG (128ch), prepro channel labels (90ch), and ECG for one subject.

    Returns
    -------
    eeg_128 : ndarray, (128, T)
    labels_raw : list of str, length 128
    labels_prepro : list of str, length 90
    ecg : ndarray, (T,)
    """
    raw_mat = sio.loadmat(os.path.join(data_dir, f"{sid}_raw.mat"))
    prepro_mat = sio.loadmat(os.path.join(data_dir, f"{sid}_prepro.mat"))
    ecg_mat = sio.loadmat(os.path.join(data_dir, f"{sid}.mat"))

    eeg_128 = raw_mat["EEG"][0, 0]["data"]  # (128, T)
    ecg = ecg_mat["ECG_i"].flatten()

    labels_raw = [str(ch["labels"][0])
                  for ch in raw_mat["EEG"][0, 0]["chanlocs"][0]]
    labels_prepro = [str(ch["labels"][0])
                     for ch in prepro_mat["EEG_prepro"][0, 0]["chanlocs"][0]]

    return eeg_128, labels_raw, labels_prepro, ecg


def compute_correlations(eeg_128, ecg):
    """Compute |Pearson r| between each of the 128 EEG channels and ECG.

    Both signals are bandpass-filtered before correlation.

    Parameters
    ----------
    eeg_128 : ndarray, (128, T)
    ecg : ndarray, (T,)

    Returns
    -------
    corrs : ndarray, (128,)
        Absolute Pearson correlation for each channel.
    """
    # Filter EEG (2D, axis=1) and ECG (1D)
    eeg_filt = bandpass_notch(eeg_128.astype(np.float64))
    ecg_filt = bandpass_notch(ecg.astype(np.float64))

    # Ensure same length
    min_len = min(eeg_filt.shape[1], len(ecg_filt))
    eeg_filt = eeg_filt[:, :min_len]
    ecg_filt = ecg_filt[:min_len]

    n_ch = eeg_filt.shape[0]
    corrs = np.zeros(n_ch, dtype=np.float64)
    for ch in range(n_ch):
        r, _ = stats.pearsonr(eeg_filt[ch], ecg_filt)
        corrs[ch] = abs(r)

    return corrs


def main():
    parser = argparse.ArgumentParser(
        description="Analyze 128-channel EEG correlation with ECG")
    parser.add_argument("--data-dir", default="data/WP2",
                        help="Path to WP2 data directory")
    parser.add_argument("--fig-dir", default="figures",
                        help="Output directory for figures")
    parser.add_argument("--json-dir", default="eda_output/json",
                        help="Output directory for JSON results")
    args = parser.parse_args()

    data_dir = args.data_dir
    fig_dir = args.fig_dir
    json_dir = args.json_dir

    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    # ---- Load data and compute correlations for each subject ----
    all_corrs = []       # list of (128,) arrays
    labels_raw = None    # channel labels (same across subjects)
    dropped_set = None   # set of dropped channel labels

    for sid in SUBJECTS:
        print(f"Processing {sid}...")
        eeg_128, lr, lp, ecg = load_subject(data_dir, sid)

        # Use first subject's labels as reference (channel layout is fixed)
        if labels_raw is None:
            labels_raw = lr
            kept_set = set(lp)
            dropped_set = set(lr) - kept_set
            print(f"  128 raw channels, {len(lp)} kept, "
                  f"{len(dropped_set)} dropped")

        corrs = compute_correlations(eeg_128, ecg)
        all_corrs.append(corrs)
        print(f"  |r| range: [{corrs.min():.4f}, {corrs.max():.4f}], "
              f"mean={corrs.mean():.4f}")

    # Average across subjects
    mean_corrs = np.mean(all_corrs, axis=0)  # (128,)

    # Build per-channel info
    is_dropped = np.array([lab in dropped_set for lab in labels_raw])
    is_kept = ~is_dropped

    # Sort by mean |r| (descending)
    sort_idx = np.argsort(mean_corrs)[::-1]
    sorted_labels = [labels_raw[i] for i in sort_idx]
    sorted_corrs = mean_corrs[sort_idx]
    sorted_dropped = is_dropped[sort_idx]

    # ---- Print top-10 cardiac channels ----
    print("\n" + "=" * 60)
    print("TOP-10 CARDIAC CHANNELS (by mean |Pearson r| with ECG)")
    print("=" * 60)
    n_dropped_in_top10 = 0
    for rank in range(10):
        lab = sorted_labels[rank]
        r_val = sorted_corrs[rank]
        status = "DROPPED" if sorted_dropped[rank] else "KEPT"
        if sorted_dropped[rank]:
            n_dropped_in_top10 += 1
        print(f"  {rank+1:2d}. {lab:6s}  |r|={r_val:.4f}  [{status}]")
    print(f"\n  => {n_dropped_in_top10}/10 of top cardiac channels "
          f"are in the DROPPED set")

    # Stats
    kept_corrs = mean_corrs[is_kept]
    dropped_corrs = mean_corrs[is_dropped]
    print(f"\n  Kept channels ({len(kept_corrs)}):    "
          f"mean |r|={kept_corrs.mean():.4f}, "
          f"median={np.median(kept_corrs):.4f}")
    print(f"  Dropped channels ({len(dropped_corrs)}): "
          f"mean |r|={dropped_corrs.mean():.4f}, "
          f"median={np.median(dropped_corrs):.4f}")

    # Mann-Whitney U test
    u_stat, u_pval = stats.mannwhitneyu(
        dropped_corrs, kept_corrs, alternative="greater")
    print(f"\n  Mann-Whitney U (dropped > kept): U={u_stat:.1f}, "
          f"p={u_pval:.4e}")

    # ---- Figure 1: Bar chart ----
    fig, ax = plt.subplots(figsize=(18, 5))
    colors = ["#d62728" if d else "#1f77b4" for d in sorted_dropped]
    ax.bar(range(len(sorted_corrs)), sorted_corrs, color=colors, width=1.0,
           edgecolor="none")
    ax.set_xlabel("Channel (sorted by |r|)", fontsize=12)
    ax.set_ylabel("Mean |Pearson r| with ECG", fontsize=12)
    ax.set_title(
        f"128-Channel EEG-ECG Correlation "
        f"(averaged over {len(SUBJECTS)} subjects)\n"
        f"Blue = kept (90ch), Red = dropped (38ch)",
        fontsize=13)
    ax.set_xlim(-0.5, len(sorted_corrs) - 0.5)

    # Add channel labels for top-15
    for i in range(min(15, len(sorted_labels))):
        ax.text(i, sorted_corrs[i] + 0.001, sorted_labels[i],
                ha="center", va="bottom", fontsize=6, rotation=60)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#1f77b4", label=f"Kept ({int(is_kept.sum())}ch)"),
        Patch(facecolor="#d62728", label=f"Dropped ({int(is_dropped.sum())}ch)")
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    bar_path = os.path.join(fig_dir, "128ch_correlation_bar.png")
    fig.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {bar_path}")

    # ---- Figure 2: Box plot ----
    fig, ax = plt.subplots(figsize=(6, 5))
    bp = ax.boxplot(
        [kept_corrs, dropped_corrs],
        labels=[f"Kept\n({len(kept_corrs)} ch)",
                f"Dropped\n({len(dropped_corrs)} ch)"],
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color="black", linewidth=1.5),
    )
    bp["boxes"][0].set_facecolor("#1f77b4")
    bp["boxes"][0].set_alpha(0.6)
    bp["boxes"][1].set_facecolor("#d62728")
    bp["boxes"][1].set_alpha(0.6)

    # Overlay individual points
    np.random.seed(42)
    jitter_k = 0.08 * np.random.randn(len(kept_corrs))
    jitter_d = 0.08 * np.random.randn(len(dropped_corrs))
    ax.scatter(1 + jitter_k, kept_corrs, c="#1f77b4", alpha=0.5, s=12,
               zorder=3)
    ax.scatter(2 + jitter_d, dropped_corrs, c="#d62728", alpha=0.5, s=12,
               zorder=3)

    ax.set_ylabel("Mean |Pearson r| with ECG", fontsize=12)
    ax.set_title(
        f"Kept vs Dropped Channels\n"
        f"Mann-Whitney p={u_pval:.2e}",
        fontsize=13)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    box_path = os.path.join(fig_dir, "128ch_kept_vs_dropped_box.png")
    fig.savefig(box_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {box_path}")

    # ---- Save JSON ----
    results = {
        "subjects": SUBJECTS,
        "n_channels_raw": len(labels_raw),
        "n_channels_kept": int(is_kept.sum()),
        "n_channels_dropped": int(is_dropped.sum()),
        "channels": [],
        "top10_cardiac": [],
        "top10_dropped_count": n_dropped_in_top10,
        "stats": {
            "kept_mean_r": float(kept_corrs.mean()),
            "kept_median_r": float(np.median(kept_corrs)),
            "dropped_mean_r": float(dropped_corrs.mean()),
            "dropped_median_r": float(np.median(dropped_corrs)),
            "mann_whitney_U": float(u_stat),
            "mann_whitney_p": float(u_pval),
        },
        "per_subject_corrs": {},
    }

    # Per-channel detail (sorted by |r| descending)
    for i, idx in enumerate(sort_idx):
        results["channels"].append({
            "rank": i + 1,
            "label": labels_raw[idx],
            "mean_abs_r": float(mean_corrs[idx]),
            "status": "dropped" if is_dropped[idx] else "kept",
            "per_subject": {
                sid: float(all_corrs[j][idx])
                for j, sid in enumerate(SUBJECTS)
            },
        })

    # Top-10 summary
    for rank in range(10):
        results["top10_cardiac"].append({
            "rank": rank + 1,
            "label": sorted_labels[rank],
            "mean_abs_r": float(sorted_corrs[rank]),
            "status": "dropped" if sorted_dropped[rank] else "kept",
        })

    # Per-subject average correlations
    for j, sid in enumerate(SUBJECTS):
        subj_corrs = all_corrs[j]
        results["per_subject_corrs"][sid] = {
            "mean_r": float(subj_corrs.mean()),
            "max_r": float(subj_corrs.max()),
            "max_channel": labels_raw[int(np.argmax(subj_corrs))],
        }

    json_path = os.path.join(json_dir, "channel_128_analysis.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {json_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
