"""Diagnostic: EEG-ECG synchronisation offset over time.

The QRS-synchronous field of the heart reaches the scalp instantaneously, so in
the EEG it should coincide with the ECG R-peak. In most WP2 subjects it appears
~220 ms before the R-peak (cw6_rlocked_hf_field.py). This script measures the
latency of that field (GFP maximum of the R-locked 10-40 Hz EEG average) in
consecutive segments over the WHOLE recording, to see whether the offset is
constant (fixed misalignment) or drifts (clock mismatch between devices).

Output: <output-dir>/sync_drift.json (per subject: segment centres, latency,
GFP peak/median) and sync_drift.png.

Usage (cluster, from progetti/):
    python3 scripts/cw6_sync_drift.py --subjects P047 P099 P052 P058 P089 P041 P095 P073 --workers 4
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import scipy.signal as sps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FS = 500
HALF = int(0.45 * FS)


def subject(job):
    sid, data_dir, seg_s = job
    from src.data.preprocess import load_subject, preprocess_subject
    eeg, ecg, rp = load_subject(data_dir, sid)
    T = min(eeg.shape[1], ecg.shape[0])
    eeg, ecg = preprocess_subject(eeg[:, :T], ecg[:T])
    sos = sps.butter(4, (10, 40), btype="band", fs=FS, output="sos")
    x = sps.sosfiltfilt(sos, eeg, axis=1)
    rp = rp[(rp - HALF >= 0) & (rp + HALF < T)]
    seg = int(seg_s * FS)
    out = {"T_s": T / FS, "centre_s": [], "lat_ms": [], "snr": [], "n": []}
    for s0 in range(0, T - seg + 1, seg):
        r = rp[(rp >= s0) & (rp < s0 + seg)]
        if len(r) < 20:
            continue
        A = x[:, r[:, None] + np.arange(-HALF, HALF + 1)[None, :]].mean(axis=1)
        A -= A.mean(axis=1, keepdims=True)
        g = A.std(axis=0)
        out["centre_s"].append((s0 + seg / 2) / FS)
        out["lat_ms"].append(float((np.argmax(g) - HALF) / FS * 1000))
        out["snr"].append(float(g.max() / np.median(g)))
        out["n"].append(int(len(r)))
    return sid, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", nargs="+", required=True)
    p.add_argument("--data-dir", default="../dati/WP2")
    p.add_argument("--segment-s", type=float, default=60.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output-dir", default="eda_output/cw6_qrs_latency")
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    with Pool(a.workers) as pool:
        res = dict(pool.map(subject, [(s, a.data_dir, a.segment_s) for s in a.subjects]))
    json.dump(res, open(os.path.join(a.output_dir, "sync_drift.json"), "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for sid, r in res.items():
        c, l, s = map(np.array, (r["centre_s"], r["lat_ms"], r["snr"]))
        ok = s >= 3
        ax.plot(c[ok], l[ok], "o-", ms=3, lw=0.8, label=sid)
        print(sid, "lat per segment (ms):", [int(v) if o else None for v, o in zip(l, ok)])
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time in recording (s)")
    ax.set_ylabel("EEG QRS-field latency vs ECG R (ms)")
    ax.set_title(f"EEG-ECG offset over time ({a.segment_s:.0f} s segments, GFP peak/median ≥ 3)", fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(a.output_dir, "sync_drift.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
