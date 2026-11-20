"""
Quick diagnostic: inspect one subject's data pipeline end-to-end.

Shows what the raw data looks like, what preprocessing does, and what
the model actually sees. Run locally (needs data/WP2/).

Usage:
    python scripts/inspect_data.py [--subject P010] [--window 0]
"""

import argparse
import os
import sys

import numpy as np
import scipy.io as sio
import scipy.signal as signal
import matplotlib.pyplot as plt


def bandpass_notch(eeg, fs=500, lo=0.5, hi=40.0, notch=50.0):
    """Same filter used in preprocessing."""
    sos_bp = signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    eeg = signal.sosfiltfilt(sos_bp, eeg, axis=1)
    b, a = signal.iirnotch(notch, 30.0, fs)
    eeg = signal.filtfilt(b, a, eeg, axis=1)
    return eeg


def make_rpeak_heatmap(r_peaks, length, sigma=10):
    """Same heatmap construction used in preprocessing."""
    heatmap = np.zeros(length, dtype=np.float32)
    positions = np.arange(length, dtype=np.float32)
    for rp in r_peaks:
        heatmap += np.exp(-0.5 * ((positions - rp) / sigma) ** 2)
    np.clip(heatmap, 0.0, 1.0, out=heatmap)
    return heatmap


def main():
    parser = argparse.ArgumentParser(description="Inspect data pipeline")
    parser.add_argument("--subject", default="P010")
    parser.add_argument("--window", type=int, default=5,
                        help="Which window to visualize (0-indexed)")
    parser.add_argument("--data-dir", default="data/WP2")
    args = parser.parse_args()

    sid = args.subject
    data_dir = args.data_dir

    # ---- Step 1: Load raw .mat files ----
    print(f"=== Subject: {sid} ===\n")

    raw_mat = sio.loadmat(os.path.join(data_dir, f"{sid}_raw.mat"))
    prepro_mat = sio.loadmat(os.path.join(data_dir, f"{sid}_prepro.mat"))
    ecg_mat = sio.loadmat(os.path.join(data_dir, f"{sid}.mat"))

    eeg_128 = raw_mat["EEG"][0, 0]["data"]       # (128, T)
    eeg_prepro = prepro_mat["EEG_prepro"][0, 0]["data"]  # (90, T)
    ecg = ecg_mat["ECG_i"].flatten()              # (T,)
    r_peaks = ecg_mat["R_peak"].flatten().astype(np.int64)

    print(f"[Source files]")
    print(f"  Raw EEG:    {eeg_128.shape}  (128 channels x {eeg_128.shape[1]} samples)")
    print(f"  Prepro EEG: {eeg_prepro.shape}  (90 channels x {eeg_prepro.shape[1]} samples)")
    print(f"  ECG:        {ecg.shape}")
    print(f"  R-peaks:    {len(r_peaks)} beats")
    print(f"  Duration:   {eeg_128.shape[1]/500:.1f}s")
    print(f"  Avg HR:     {len(r_peaks) / (eeg_128.shape[1]/500) * 60:.1f} BPM")
    print()

    # ---- Step 2: Channel selection ----
    labels_pre = [str(ch["labels"][0])
                  for ch in prepro_mat["EEG_prepro"][0, 0]["chanlocs"][0]]
    labels_raw = [str(ch["labels"][0])
                  for ch in raw_mat["EEG"][0, 0]["chanlocs"][0]]
    ch_indices = [labels_raw.index(l) for l in labels_pre]
    eeg_90 = eeg_128[ch_indices, :]

    print(f"[Channel selection]")
    print(f"  128 -> 90 channels (dropped {128 - len(ch_indices)} peripheral)")
    print(f"  First 5 kept: {labels_pre[:5]}")
    print(f"  Result: {eeg_90.shape}")
    print()

    # ---- Step 3: Filtering ----
    eeg_filtered = bandpass_notch(eeg_90)
    print(f"[Filtering]")
    print(f"  Bandpass 0.5-40 Hz + 50 Hz notch")
    print(f"  Before: mean={eeg_90.mean():.4f}, std={eeg_90.std():.4f}")
    print(f"  After:  mean={eeg_filtered.mean():.4f}, std={eeg_filtered.std():.4f}")
    print()

    # ---- Step 4: Normalization ----
    ch_mean = eeg_filtered.mean(axis=1, keepdims=True)
    ch_std = eeg_filtered.std(axis=1, keepdims=True)
    ch_std[ch_std < 1e-8] = 1.0
    eeg_norm = (eeg_filtered - ch_mean) / ch_std

    ecg_norm = (ecg - ecg.mean()) / (ecg.std() + 1e-8)

    print(f"[Normalization]")
    print(f"  EEG: per-channel z-score")
    print(f"    Channel stds (first 5): {ch_std.flatten()[:5]}")
    print(f"    After norm: mean={eeg_norm.mean():.6f}, std={eeg_norm.std():.4f}")
    print(f"  ECG: global z-score")
    print(f"    After norm: mean={ecg_norm.mean():.6f}, std={ecg_norm.std():.4f}")
    print()

    # ---- Step 5: Windowing ----
    T = min(eeg_norm.shape[1], ecg_norm.shape[0])
    eeg_norm = eeg_norm[:, :T]
    ecg_norm = ecg_norm[:T]
    r_peaks = r_peaks[r_peaks < T]

    win = 2500  # 5 seconds
    stride = 500  # 1 second
    n_windows = (T - win) // stride + 1

    print(f"[Windowing]")
    print(f"  Window: 5s (2500 samples), stride: 1s (500 samples)")
    print(f"  Total windows: {n_windows}")
    print()

    # ---- Step 6: Show one window ----
    wi = min(args.window, n_windows - 1)
    start = wi * stride
    end = start + win

    eeg_win = eeg_norm[:, start:end]   # (90, 2500) — THIS is the model input
    ecg_win = ecg_norm[start:end]      # (2500,)

    mask = (r_peaks >= start) & (r_peaks < end)
    local_peaks = r_peaks[mask] - start
    heatmap = make_rpeak_heatmap(local_peaks, win, sigma=10)

    print(f"[Window {wi}] samples {start}-{end} ({start/500:.1f}s - {end/500:.1f}s)")
    print(f"  EEG shape:     {eeg_win.shape}  <-- MODEL INPUT")
    print(f"  Heatmap shape: {heatmap.shape}   <-- MODEL TARGET")
    print(f"  R-peaks in window: {len(local_peaks)} at samples {local_peaks}")
    print(f"  EEG range: [{eeg_win.min():.2f}, {eeg_win.max():.2f}]")
    print(f"  Heatmap max: {heatmap.max():.4f}")
    print()

    # ---- Visualization ----
    fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True)
    time = np.arange(win) / 500.0

    # 1) Raw EEG (before filtering) — 5 channels
    eeg_raw_win = eeg_90[:, start:end]
    for i in range(5):
        axes[0].plot(time, eeg_raw_win[i] + i * 100, linewidth=0.5)
    axes[0].set_title(f"1. Raw EEG (5 of 90 channels) — before filtering")
    axes[0].set_ylabel("uV (offset)")

    # 2) Filtered + normalized EEG — same 5 channels
    for i in range(5):
        axes[1].plot(time, eeg_win[i] + i * 5, linewidth=0.5)
    axes[1].set_title("2. Filtered + z-scored EEG (MODEL INPUT) — 5 of 90 channels")
    axes[1].set_ylabel("z-score (offset)")

    # 3) ECG with R-peak markers
    axes[2].plot(time, ecg_win, "b-", linewidth=0.8)
    for rp in local_peaks:
        axes[2].axvline(rp / 500.0, color="r", alpha=0.5, linewidth=1)
    axes[2].set_title("3. ECG (z-scored) with R-peak annotations (red lines)")
    axes[2].set_ylabel("z-score")

    # 4) Heatmap target
    axes[3].plot(time, heatmap, "r-", linewidth=1.5)
    axes[3].fill_between(time, heatmap, alpha=0.3, color="red")
    axes[3].set_title(f"4. Gaussian heatmap (MODEL TARGET) — {len(local_peaks)} peaks, sigma=10")
    axes[3].set_ylabel("probability")
    axes[3].set_ylim(-0.05, 1.1)

    # 5) EEG heatmap (all 90 channels)
    axes[4].imshow(eeg_win, aspect="auto", cmap="RdBu_r",
                   extent=[0, 5, 89, 0], vmin=-3, vmax=3)
    axes[4].set_title("5. Full 90-channel EEG (MODEL INPUT) — color = amplitude")
    axes[4].set_ylabel("channel")
    axes[4].set_xlabel("time (s)")

    fig.suptitle(f"Data Pipeline — {sid}, Window {wi}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = f"figures/data_inspection_{sid}_w{wi}.png"
    os.makedirs("figures", exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
