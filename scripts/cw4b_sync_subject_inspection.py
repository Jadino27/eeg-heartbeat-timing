"""Per-subject inspection of CW-4b-sync on unseen subjects (cluster; samples stay there).

For each subject: per-window fraction of beats within 50 ms (cfg 1), corr(condition, ECG),
heart rate of the true ECG vs the generated ECG (autocorrelation period), and a figure with
true ECG, condition and generated ECG on the best and worst windows.

Usage (cluster, from progetti/):
    python3 scripts/cw4b_sync_subject_inspection.py --samples evaluation_output/cw4b_sync_samples/samples_test.npz \
        --subjects P121 P031 P110 P100 P095 --output-dir eda_output/cw4b_sync_subjects
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from cw4b_waveform_analysis import load_samples, hr_acf  # noqa: E402
from cw4b_peak_error import beat_errors  # noqa: E402

FS = 500


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True)
    p.add_argument("--subjects", nargs="+", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    S = load_samples(a.samples)
    out = {}
    fig, axes = plt.subplots(len(a.subjects), 2, figsize=(13, 2.6 * len(a.subjects)), squeeze=False)
    for i, sid in enumerate(a.subjects):
        v = S[sid]
        rows = []
        for w, rp in enumerate(v["rpeaks_list"]):
            rp = np.asarray(rp)
            e = np.abs(beat_errors(v["gen"]["1.0"][w], rp)) if len(rp) >= 3 else np.array([])
            hr_true = 60 * FS / np.median(np.diff(rp)) if len(rp) >= 2 else np.nan
            rows.append({"window": w, "frac50": float(np.mean(e <= 50)) if len(e) else np.nan,
                         "cond_corr": float(np.corrcoef(v["cond"][w][0], v["ecg"][w])[0, 1]),
                         "hr_true": float(hr_true), "hr_gen_acf": float(hr_acf(v["gen"]["1.0"][w])),
                         "hr_cond_acf": float(hr_acf(v["cond"][w][0]))})
        fr = np.array([r["frac50"] for r in rows])
        hr_err = np.array([abs(r["hr_gen_acf"] - r["hr_true"]) for r in rows])
        out[sid] = {"windows": rows, "mean_frac50": float(np.nanmean(fr)),
                    "mean_cond_corr": float(np.mean([r["cond_corr"] for r in rows])),
                    "median_hr_err_gen_bpm": float(np.nanmedian(hr_err)),
                    "median_hr_true": float(np.nanmedian([r["hr_true"] for r in rows]))}
        for j, w in enumerate((int(np.nanargmax(fr)), int(np.nanargmin(fr)))):
            ax = axes[i, j]
            t = np.arange(v["ecg"].shape[1]) / FS
            nz = lambda x: (x - np.median(x)) / (np.abs(x - np.median(x)).max() + 1e-9)
            ax.plot(t, nz(v["ecg"][w]) + 2.2, color="black", lw=0.7)
            ax.plot(t, nz(v["cond"][w][0]) + 1.1, color="#999999", lw=0.7)
            ax.plot(t, nz(v["gen"]["1.0"][w]), color="#009E73", lw=0.7)
            for r in v["rpeaks_list"][w]:
                ax.axvline(r / FS, color="black", lw=0.4, alpha=0.3)
            ax.set_yticks([])
            ax.set_title(f"{sid} window {w} ({'best' if j == 0 else 'worst'}): "
                         f"≤50 ms {rows[w]['frac50']:.2f}, corr(cond,ECG) {rows[w]['cond_corr']:.2f}, "
                         f"HR true {rows[w]['hr_true']:.0f} / gen {rows[w]['hr_gen_acf']:.0f}", fontsize=8)
        print(f"{sid}: mean frac50 {out[sid]['mean_frac50']:.2f}  mean cond corr {out[sid]['mean_cond_corr']:.2f}  "
              f"HR true {out[sid]['median_hr_true']:.0f}  |HR gen - true| median {out[sid]['median_hr_err_gen_bpm']:.1f} bpm")
        print("   frac50 per window:", [round(r["frac50"], 1) for r in rows])
        print("   HR gen per window:", [round(r["hr_gen_acf"]) for r in rows])
        print("   HR true per window:", [round(r["hr_true"]) for r in rows])
    axes[-1, 0].set_xlabel("time (s)  black: true ECG · grey: condition ŷ · green: generated (cfg 1)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.output_dir, "subject_inspection.png"), dpi=200, bbox_inches="tight")
    json.dump(out, open(os.path.join(a.output_dir, "subject_inspection.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
