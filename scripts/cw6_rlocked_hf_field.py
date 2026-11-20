"""Diagnostic: R-locked average of the 10-40 Hz EEG (all channels) per subject.

In cw6_qrs_latency.py the global-field-power maximum of this average falls
~220-300 ms BEFORE the ECG R-peak in most subjects, near 0 only in a few.
This plot shows the waveform (butterfly of all channels + GFP) to check
whether that early event looks like a QRS complex (which would point to an
EEG-ECG synchronisation offset) or something else. Uses ECG (diagnostic only).

Usage (cluster, from progetti/):
    python3 scripts/cw6_rlocked_hf_field.py --subjects P047 P099 P052 P058 P089 P041 P095 P073
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.signal as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.preprocess import load_subject, preprocess_subject  # noqa: E402

FS = 500
HALF = int(0.5 * FS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", nargs="+", required=True)
    p.add_argument("--data-dir", default="../dati/WP2")
    p.add_argument("--output-dir", default="eda_output/cw6_qrs_latency")
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    n = len(a.subjects)
    fig, axes = plt.subplots(n, 1, figsize=(8, 1.9 * n), sharex=True)
    lag = np.arange(-HALF, HALF + 1) / FS * 1000
    sos = sps.butter(4, (10, 40), btype="band", fs=FS, output="sos")
    info = {}
    for ax, sid in zip(np.atleast_1d(axes), a.subjects):
        eeg, ecg, rp = load_subject(a.data_dir, sid)
        T = min(eeg.shape[1], ecg.shape[0])
        eeg, ecg = preprocess_subject(eeg[:, :T], ecg[:T])
        end = int(0.7 * T)
        x = sps.sosfiltfilt(sos, eeg[:, :end], axis=1)
        e = sps.sosfiltfilt(sos, ecg[:end])
        rp = rp[(rp - HALF >= 0) & (rp + HALF < end)]
        idx = rp[:, None] + np.arange(-HALF, HALF + 1)[None, :]
        A = x[:, idx].mean(axis=1)
        A -= A.mean(axis=1, keepdims=True)
        g = A.std(axis=0)
        E = e[idx].mean(axis=0)
        for ch in A:
            ax.plot(lag, ch / g.max(), color="#0072B2", lw=0.3, alpha=0.35)
        ax.plot(lag, g / g.max() * 1.5, color="#D55E00", lw=1.2, label="GFP")
        ax.plot(lag, E / np.abs(E).max() * 1.5 + 3, color="black", lw=0.9, label="ECG 10-40 Hz")
        ax.axvline(0, color="k", lw=0.5)
        ax.set_yticks([])
        t_max = float(lag[np.argmax(g)])
        ax.set_title(f"{sid}: GFP max at {t_max:+.0f} ms from R, {len(rp)} beats", fontsize=8.5)
        info[sid] = {"gfp_max_ms": t_max, "gfp_max_over_median": float(g.max() / np.median(g)),
                     "n_beats": int(len(rp))}
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False, loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel("time from ECG R-peak (ms), first 70 % of the recording")
    fig.tight_layout()
    fig.savefig(os.path.join(a.output_dir, "rlocked_hf_field.png"), dpi=200, bbox_inches="tight")
    json.dump(info, open(os.path.join(a.output_dir, "rlocked_hf_field.json"), "w"), indent=2)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
