"""
Build the per-subject conditioning channel for the oracle diffusion runs.

Two channel types (--channel):

  z     z_i = s_i^T x            virtual cardiac channel (CW-3/CW-4-oracle)
  yhat  yhat_i = k_i * z_i       per-subject linear ECG estimate (CW-4b-oracle):
                                 a 51-tap kernel (+-100 ms) fitted on the first
                                 60 % of the recording (lambda on 60-70 %)
                                 maps z_i to the ECG. It absorbs the
                                 subject-specific part that z still carries
                                 (kernel shape, latency, sign), so the generator
                                 receives a condition already aligned with the
                                 ECG in time and shape for every subject.

Original description (z channel):

For each subject the Phase 1 linear filter s_i (first left singular vector of
the ridge decoder W_i, fitted on the subject's first 70%) projects the 128
raw EEG channels onto one channel. The output directory mimics
processed_cardio so the diffusion pipeline runs unchanged with
--eeg-channels 1:

    {sid}_eeg.npy     (1, T') float32   virtual channel, robust-scaled, clipped
    {sid}_ecg.npy     (T',)  float32
    {sid}_rpeaks.npy  (N,)   int32
    split.json        copied from --split

Sign: the SVD leaves the sign of s_i arbitrary. It is oriented so that the
lagged correlation between z and the ECG on the FIRST 70% (the oracle's own
fit segment) is positive, otherwise half the subjects would present the
generator with an inverted cardiac trace.

Leakage control: s_i was fitted on the first 70% of the recording using that
subject's ECG. Train subjects keep their full recording (T' = T). Val/test
subjects keep ONLY the last 30% (T' = 0.3 T): the segment the filter never
saw, so evaluation never touches data used by the oracle fit. This is the
"calibration with ECG" upper bound (spec variant A/L semantics), not the
EEG-only model.

--params-only DIR (with --channel yhat) writes no data file: it saves, per
subject, the oracle parameters {sid}.npz (oriented spatial filter s, kernel w,
median/IQR of z_raw = s^T x and of the kernel output over the whole recording)
for the EEG-only SubjectEncoder stage.

--sync-table (sync_table.json from src.data.estimate_sync): the ECG and R-peaks
are first moved onto the EEG time base exactly as in src.data.preprocess
--sync-table (use with fits computed on re-synchronised data).

Usage:
    python3 -m src.data.make_virtual_channel --data-dir data/WP2 \
        --fits-dir eda_output/bcg_atlas/fits --split data/split_tiered.json \
        --output-dir data/processed_cardio_z
"""

import argparse
import json
import os
import shutil

import numpy as np
from tqdm import tqdm

from src.data.preprocess import load_subject, preprocess_subject, robust_scale
from src.data.sync import resynchronise

KERNEL_LAGS = np.arange(-50, 51, 2)            # +-100 ms at 4 ms, as in Phase 1
KERNEL_LAMBDAS = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]


def lagged(z, t_idx):
    return z[t_idx[:, None] + KERNEL_LAGS[None, :]]


def fit_kernel(z, ecg, n_fit, n_lam):
    """Ridge kernel z -> ecg on [0, n_fit), lambda chosen on [n_fit, n_lam)."""
    t_fit = np.arange(-KERNEL_LAGS.min(), n_fit - KERNEL_LAGS.max(), 2)
    X = lagged(z, t_fit)
    XtX, Xty = X.T @ X, X.T @ ecg[t_fit]
    evals, evecs = np.linalg.eigh(XtX)
    proj = evecs.T @ Xty
    t_lam = np.arange(n_fit, n_lam - KERNEL_LAGS.max())
    X_lam, y_lam = lagged(z, t_lam), ecg[t_lam]
    best, best_r = None, -2.0
    for lam in KERNEL_LAMBDAS:
        w = evecs @ (proj / (evals + lam))
        r = np.corrcoef(X_lam @ w, y_lam)[0, 1]
        if r > best_r:
            best, best_r = w, r
    return best, float(best_r)


def apply_kernel(z, w):
    """Linear estimate over the whole recording; edges without a full lag window are 0."""
    T = len(z)
    out = np.zeros(T)
    t_idx = np.arange(-KERNEL_LAGS.min(), T - KERNEL_LAGS.max())
    for a in range(0, len(t_idx), 50000):
        chunk = t_idx[a:a + 50000]
        out[chunk] = lagged(z, chunk) @ w
    return out


def best_lag_corr(z, ecg, max_lag=60, step=2):
    """Signed correlation at the lag (|lag| <= max_lag samples) of largest |corr|."""
    best = 0.0
    for lag in range(-max_lag, max_lag + 1, step):
        a, b = (z[:len(z) - lag], ecg[lag:]) if lag >= 0 else (z[-lag:], ecg[:len(ecg) + lag])
        c = np.corrcoef(a, b)[0, 1]
        if abs(c) > abs(best):
            best = c
    return float(best)


def main():
    p = argparse.ArgumentParser(description="Per-subject virtual cardiac channel")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--fits-dir", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--output-dir", default="data/processed_cardio_z")
    p.add_argument("--keep-frac-eval", type=float, default=0.30,
                   help="fraction of the recording (from the end) kept for val/test subjects")
    p.add_argument("--channel", choices=["z", "yhat"], default="z")
    p.add_argument("--train-keep-frac", type=float, default=1.0,
                   help="train subjects keep only the FIRST fraction of the recording "
                        "(1.0 = all, as in CW-3/CW-4-oracle)")
    p.add_argument("--heldout-dir", default=None,
                   help="if set (with --train-keep-frac < 1), write train subjects' "
                        "remaining segment here as a within-subject evaluation set "
                        "(split.json: val = train subjects)")
    p.add_argument("--params-only", default=None,
                   help="Directory: save per-subject oracle parameters (oriented s, kernel w, "
                        "robust statistics of z and of the kernel output, both over the whole "
                        "recording) and do NOT write any data file")
    p.add_argument("--sync-table", default=None,
                   help="re-synchronise ECG/R-peaks to the EEG before building the channel")
    args = p.parse_args()
    sync = None
    if args.sync_table:
        with open(args.sync_table) as f:
            sync = json.load(f)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.heldout_dir:
        os.makedirs(args.heldout_dir, exist_ok=True)

    with open(args.split) as f:
        split = json.load(f)
    if not args.params_only:
        shutil.copy(args.split, os.path.join(args.output_dir, "split.json"))
    eval_ids = set(split["val"]) | set(split["test"])
    subjects = split["train"] + split["val"] + split["test"]

    log = {}
    for sid in tqdm(subjects):
        fit = np.load(os.path.join(args.fits_dir, f"{sid}.npz"), allow_pickle=False)
        s = np.linalg.svd(fit["ridge_w"].astype(np.float64), full_matrices=False)[0][:, 0]

        eeg, ecg, rpeaks = load_subject(args.data_dir, sid)
        T = min(eeg.shape[1], ecg.shape[0])
        eeg, ecg = eeg[:, :T], ecg[:T]
        rpeaks = rpeaks[rpeaks < T]
        if sync is not None:
            v = sync["subjects"][sid]
            eeg, ecg, rpeaks, _ = resynchronise(eeg, ecg, rpeaks, v["offset_ms"], sync["drift_ms_per_min"])
            T = ecg.shape[0]
        eeg, ecg = preprocess_subject(eeg, ecg)          # identical to processed_cardio

        z = s @ eeg.astype(np.float64)                   # (T,)
        z = np.clip(robust_scale(z), -10.0, 10.0)
        n_fit = int(0.7 * T)                             # the oracle's fit segment
        c_fit = best_lag_corr(z[:n_fit], ecg[:n_fit].astype(np.float64))
        sign = 1.0
        if c_fit < 0:
            z, c_fit, sign = -z, -c_fit, -1.0
        kernel_val_r = None
        if args.channel == "yhat":
            # Kernel on the first 60 %, lambda on 60-70 %: never touches the
            # last 30 % that is evaluated (both for eval and held-out train subjects)
            w, kernel_val_r = fit_kernel(z, ecg.astype(np.float64), int(0.6 * T), int(0.7 * T))
            if args.params_only:
                s_or = sign * s
                z_raw = s_or @ eeg.astype(np.float64)
                z_med = float(np.median(z_raw))
                z_iqr = float(max(np.percentile(z_raw, 75) - np.percentile(z_raw, 25), 1e-8))
                y_raw = apply_kernel(z, w)
                y_med = float(np.median(y_raw))
                y_iqr = float(max(np.percentile(y_raw, 75) - np.percentile(y_raw, 25), 1e-8))
                os.makedirs(args.params_only, exist_ok=True)
                np.savez(os.path.join(args.params_only, f"{sid}.npz"),
                         s=s_or.astype(np.float64), w=w.astype(np.float64),
                         z_med=z_med, z_iqr=z_iqr, y_med=y_med, y_iqr=y_iqr,
                         T=T, kernel_lambda_segment_r=kernel_val_r)
                continue
            z = np.clip(robust_scale(apply_kernel(z, w)), -10.0, 10.0)
        z = z.astype(np.float32)

        held = None
        if sid in eval_ids:
            start = int((1.0 - args.keep_frac_eval) * T)
            z, ecg = z[start:], ecg[start:]
            rpeaks = rpeaks[rpeaks >= start] - start
        else:
            start = 0
            if args.train_keep_frac < 1.0:
                cut = int(args.train_keep_frac * T)
                held = (z[cut:], ecg[cut:], rpeaks[rpeaks >= cut] - cut)
                z, ecg = z[:cut], ecg[:cut]
                rpeaks = rpeaks[rpeaks < cut]
        if held is not None and args.heldout_dir:
            hz, he, hr = held
            np.save(os.path.join(args.heldout_dir, f"{sid}_eeg.npy"), hz[None, :])
            np.save(os.path.join(args.heldout_dir, f"{sid}_ecg.npy"), he.astype(np.float32))
            np.save(os.path.join(args.heldout_dir, f"{sid}_rpeaks.npy"), hr.astype(np.int32))

        np.save(os.path.join(args.output_dir, f"{sid}_eeg.npy"), z[None, :])
        np.save(os.path.join(args.output_dir, f"{sid}_ecg.npy"), ecg.astype(np.float32))
        np.save(os.path.join(args.output_dir, f"{sid}_rpeaks.npy"), rpeaks.astype(np.int32))
        log[sid] = {"T": int(len(z)), "start": start, "n_rpeaks": int(len(rpeaks)),
                    "z_corr_ecg": float(np.corrcoef(z, ecg)[0, 1]),
                    "z_bestlag_corr_fit_segment": c_fit,
                    "z_bestlag_corr_kept_segment": best_lag_corr(z.astype(np.float64), ecg.astype(np.float64)),
                    "split": "eval" if sid in eval_ids else "train",
                    "channel": args.channel, "kernel_lambda_segment_r": kernel_val_r}

    if args.params_only:
        print(f"Saved oracle parameters for {len(subjects)} subjects to {args.params_only}")
        return
    with open(os.path.join(args.output_dir, "virtual_channel_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    if args.heldout_dir:
        # Within-subject evaluation set: the train subjects' held-out tail, exposed as "val"
        held_split = {"train": [], "val": split["train"], "test": [],
                      "tier": split.get("tier", {}), "ridge_r": split.get("ridge_r", {}),
                      "note": f"train subjects, last {1 - args.train_keep_frac:.0%} of the recording "
                              f"(not seen in training); within-subject temporal generalisation"}
        with open(os.path.join(args.heldout_dir, "split.json"), "w") as f:
            json.dump(held_split, f, indent=2)
    r = [v["z_bestlag_corr_kept_segment"] for v in log.values()]
    print(f"\n{len(log)} subjects. best-lag corr(z, ecg) on kept segment: median {np.median(r):.3f}, "
          f"eval subjects median {np.median([v['z_bestlag_corr_kept_segment'] for v in log.values() if v['split']=='eval']):.3f}, "
          f"n negative {sum(x < 0 for x in r)}")
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
