"""CW-6 feasibility check: which wave of the cardiac field does the EEG beat detector lock on?

For each subject (ECG used only for inspection, first 70 % of the recording):
  - R-locked average (+-400 ms) of the true ECG,
  - R-locked average of the ECG-free channel c0 (cache of cw6_beat_feasibility.py),
    with the template centre / detector anchor shown as the subject's own
    offset (median of argmax(score) - R per beat),
  - R-locked average of the oracle channel s^T x (ECG-fitted direction, the CW-4
    conditioning before the kernel), oriented to correlate positively with c0,
  - the cosine between the c0 direction and the oracle direction is not available
    from the cache (only z is stored), so the two channels are compared by the
    correlation of their R-locked averages,
  - a 5 s snippet: z (c0), matched-filter score, detected beats, true R-peaks.

Usage
-----
python3 scripts/cw6_anchor_inspection.py --subjects P047 P080 P111 P052 P073 P109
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

from src.data.preprocess import load_subject, preprocess_subject  # noqa: E402
import scipy.signal as sps  # noqa: E402
from src.evaluation.cw6_beats import FS, cardiac_directions, detect_beats, interior_intervals  # noqa: E402

HALF = int(0.4 * FS)


def r_locked(x, rpeaks, end):
    rp = rpeaks[(rpeaks - HALF >= 0) & (rpeaks + HALF < end)]
    ep = x[rp[:, None] + np.arange(-HALF, HALF + 1)[None, :]]
    ep = ep - ep.mean(axis=1, keepdims=True)
    return ep.mean(axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", nargs="+", required=True)
    p.add_argument("--data-dir", default="data/WP2")
    p.add_argument("--cache-dir", default="evaluation_output/cw6_feasibility_cache")
    p.add_argument("--oracle-dir", default="eda_output/cw5/oracle_params")
    p.add_argument("--output-dir", default="eda_output/cw6_feasibility/anchor_inspection")
    p.add_argument("--bandpass", nargs=2, type=float, default=None,
                   help="recompute c0 on band-passed EEG (Hz), e.g. 10 40, instead of the cache")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    lag_ms = np.arange(-HALF, HALF + 1) / FS * 1000
    summary = {}
    n = len(args.subjects)
    fig, axes = plt.subplots(n, 2, figsize=(12, 2.3 * n), gridspec_kw={"width_ratios": [1, 2.2]})
    axes = np.atleast_2d(axes)
    for i, sid in enumerate(args.subjects):
        d = np.load(os.path.join(args.cache_dir, f"{sid}.npz"))
        T, ctx_end, rp = int(d["T"]), int(d["ctx_end"]), d["rpeaks"]
        end70 = int(0.7 * T)
        eeg, ecg, _ = load_subject(args.data_dir, sid)
        eeg, ecg = preprocess_subject(eeg[:, :T], ecg[:T])
        if args.bandpass:
            sos = sps.butter(4, args.bandpass, btype="band", fs=FS, output="sos")
            eeg_bp = sps.sosfiltfilt(sos, eeg, axis=1)
            U, info = cardiac_directions(eeg_bp[:, :ctx_end], k=1)
            z = U[0] @ eeg_bp
            period = info["period_s"][0]
        else:
            z = d["z"][0].astype(np.float64)
            period = float(d["period_s"][0])
        det = detect_beats(z, ctx_end, period)
        lat = np.array([lo + int(np.argmax(det["score"][lo:hi])) - r
                        for r, lo, hi in interior_intervals(rp[rp < end70])])
        off = float(np.median(lat))

        s = np.load(os.path.join(args.oracle_dir, f"{sid}.npz"))["s"]
        z_or = s @ eeg

        a_ecg = r_locked(ecg, rp, end70)
        a_c0 = r_locked(z, rp, end70)
        a_or = r_locked(z_or, rp, end70)
        if np.corrcoef(a_c0, a_or)[0, 1] < 0:
            a_or = -a_or
        rho = float(np.corrcoef(a_c0, a_or)[0, 1])
        peak_c0 = float(lag_ms[np.argmax(np.abs(a_c0))])
        peak_or = float(lag_ms[np.argmax(np.abs(a_or))])
        summary[sid] = {"own_offset_ms": off / FS * 1000,
                        "frac_beats_within_25ms_of_offset": float(np.mean(np.abs(lat - off) <= 12.5)),
                        "c0_Rlocked_abs_peak_ms": peak_c0, "c0_Rlocked_peak_sign": float(np.sign(a_c0[np.argmax(np.abs(a_c0))])),
                        "oracle_Rlocked_abs_peak_ms": peak_or, "corr_c0_vs_oracle_Rlocked": rho,
                        "c0_Rlocked_ptp_over_sd": float(np.ptp(a_c0) / z[:end70].std())}

        ax = axes[i, 0]
        nz = lambda a: a / (np.abs(a).max() + 1e-12)
        ax.plot(lag_ms, nz(a_ecg) + 2.2, color="black", lw=0.9, label="ECG")
        ax.plot(lag_ms, nz(a_or) + 1.1, color="#E69F00", lw=0.9, label="oracle sᵀx")
        ax.plot(lag_ms, nz(a_c0), color="#0072B2", lw=0.9, label="c0 (EEG only)")
        ax.axvline(0, color="black", lw=0.5, alpha=0.5)
        ax.axvline(off / FS * 1000, color="#D55E00", lw=1.2, ls="--", label="detector anchor")
        ax.set_yticks([]); ax.set_xlim(-400, 400)
        ax.set_title(f"{sid}: anchor {off / FS * 1000:+.0f} ms, corr(c0, oracle) {rho:+.2f}", fontsize=8.5)
        if i == n - 1:
            ax.set_xlabel("time from R-peak (ms), R-locked average, first 70 %")
        if i == 0:
            ax.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2)

        ax = axes[i, 1]
        w0 = ctx_end + 10 * FS
        t = np.arange(w0, w0 + 5 * FS)
        sc = det["score"][t]
        zz = z[t]
        ax.plot((t - w0) / FS, (zz - zz.mean()) / zz.std(), color="#0072B2", lw=0.6, label="c0")
        ax.plot((t - w0) / FS, sc / sc.std() - 5, color="#009E73", lw=0.6, label="score")
        e = ecg[t]
        ax.plot((t - w0) / FS, (e - e.mean()) / e.std() + 5, color="black", lw=0.6, label="ECG")
        for r in rp[(rp >= w0) & (rp < w0 + 5 * FS)]:
            ax.axvline((r - w0) / FS, color="black", lw=0.4, alpha=0.4)
        b = det["beats"][(det["beats"] >= w0) & (det["beats"] < w0 + 5 * FS)]
        ax.plot((b - w0) / FS, np.full(len(b), -8), "^", color="#D55E00", ms=4, label="detected beats")
        ax.set_yticks([])
        if i == 0:
            ax.legend(fontsize=6.5, frameon=False, ncol=4, loc="upper right")
        if i == n - 1:
            ax.set_xlabel("time (s), 5 s after the context, grey = true R")

    fig.tight_layout()
    tag = f"_bp{int(args.bandpass[0])}-{int(args.bandpass[1])}" if args.bandpass else ""
    out = os.path.join(args.output_dir, f"anchor_inspection{tag}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    with open(os.path.join(args.output_dir, f"anchor_inspection{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for sid, v in summary.items():
        print(sid, {k: round(x, 2) for k, x in v.items()})
    print("saved", out)


if __name__ == "__main__":
    main()
