"""
Shared vs subject-specific structure of the linear EEG->ECG decoder.

The atlas (`bcg_function_atlas.py`) gives, per subject, W_i ~= s_i k_i^T and the
cohort-level shared components s_bar (spatial) and k_bar (temporal). This script
asks, on each subject's held-out test segment, how much decoding performance
survives when parts of the function are forced to be shared across subjects.
Shared components are always recomputed LEAVE-ONE-SUBJECT-OUT, so the target
subject never contributes to what is called "shared".

Models evaluated per subject i (Pearson r on test 20%):

  own_full        W_i, fitted on i's train            (reference ceiling)
  own_rank1       g_i s_i k_i^T                        (cost of separability)
  shared_space    s_bar_{-i} fixed, k_i refit on train (topography shared, time adapted)
  shared_time     k_bar_{-i} fixed, s_i refit on train (time shared, topography adapted)
  shared_gain     s_bar_{-i} k_bar_{-i}^T, scalar gain fit on train (1-param calibration)
  zero_shot       s_bar_{-i} k_bar_{-i}^T, no fit at all (what a cross-subject model
                  could do at best with a linear read-out and no calibration)

Calibration curve: shared_space and own_full are also refit using only the
first 30 / 60 / 120 s of the train segment, to see how much calibration ECG a
subject-adapted decoder would need.

Usage:
    python3 scripts/bcg_shared_specific.py --data-dir data/WP2 \
        --atlas eda_output/bcg_atlas/shared_components.npz \
        --fits-dir eda_output/bcg_atlas/fits \
        --output-dir eda_output/bcg_atlas
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.signal as signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from bcg_template_oracle import (FS, RIDGE_LAGS, RIDGE_LAMBDAS, fit_ridge,  # noqa: E402
                                 lagged_features, load_and_split, pearson,
                                 ridge_predict, segment)
from bcg_function_atlas import MAX_SHIFT, align_kernels, align_signs  # noqa: E402

CAL_SECONDS = [30, 60, 120]
MODELS = ["own_full", "own_rank1", "shared_space", "shared_time", "shared_gain", "zero_shot"]
COLORS = {"own_full": "#0072B2", "own_rank1": "#56B4E9", "shared_space": "#009E73",
          "shared_time": "#E69F00", "shared_gain": "#CC79A7", "zero_shot": "#999999"}


# --------------------------------------------------------------------------- #
# Small ridge helpers (closed form, lambda chosen on val)
# --------------------------------------------------------------------------- #

def ridge_fit_small(X, y, lambdas=RIDGE_LAMBDAS):
    XtX = X.T @ X
    Xty = X.T @ y
    evals, evecs = np.linalg.eigh(XtX)
    proj = evecs.T @ Xty
    return {lam: evecs @ (proj / (evals + lam)) for lam in lambdas}


def pick_lambda(weights, X_val, y_val):
    best, best_r = None, -2.0
    for lam, w in weights.items():
        r = pearson(X_val @ w, y_val)
        if r > best_r:
            best, best_r = lam, r
    return weights[best]


def valid_times(T, stride=1):
    return np.arange(-RIDGE_LAGS.min(), T - RIDGE_LAGS.max(), stride)


def spatial_project(eeg, s):
    """z(t) = s^T x(t) -> (T,)"""
    return s @ eeg


def lagged_1d(z, t_idx):
    return z[t_idx[:, None] + RIDGE_LAGS[None, :]]


def temporal_filter(eeg, k):
    """u_c(t) = sum_tau k[tau] x_c(t + tau) for every channel -> (C, T).

    Implemented as a correlation with the kernel placed on the RIDGE_LAGS grid
    (every 2 samples), zero elsewhere.
    """
    full = np.zeros(RIDGE_LAGS.max() - RIDGE_LAGS.min() + 1)
    full[RIDGE_LAGS - RIDGE_LAGS.min()] = k
    C, T = eeg.shape
    u = np.zeros_like(eeg)
    n_pre = -RIDGE_LAGS.min()
    for c in range(C):
        s = signal.correlate(eeg[c], full, mode="valid", method="fft")
        u[c, n_pre:n_pre + len(s)] = s
    return u


# --------------------------------------------------------------------------- #
# Per-subject evaluation
# --------------------------------------------------------------------------- #

def eval_subject(subj, W_own, s_own, k_own, g_own, s_sh, k_sh):
    eeg_tr, ecg_tr, _, _ = segment(subj, "train")
    eeg_v, ecg_v, _, _ = segment(subj, "val")
    eeg_t, ecg_t, _, _ = segment(subj, "test")
    out = {}

    # own_full: the stored W_i
    out["own_full"] = pearson(ridge_predict(eeg_t, W_own.ravel()), ecg_t)
    # own_rank1
    out["own_rank1"] = pearson(ridge_predict(eeg_t, (g_own * np.outer(s_own, k_own)).ravel()), ecg_t)

    # shared_space: project with s_sh, fit a 51-lag kernel on train
    def shared_space_r(n_train):
        z_tr = spatial_project(eeg_tr[:, :n_train], s_sh)
        z_v = spatial_project(eeg_v, s_sh)
        z_t = spatial_project(eeg_t, s_sh)
        t_tr = valid_times(len(z_tr), stride=2)
        w = ridge_fit_small(lagged_1d(z_tr, t_tr), ecg_tr[:n_train][t_tr])
        t_v = valid_times(len(z_v))
        w = pick_lambda(w, lagged_1d(z_v, t_v), ecg_v[t_v])
        t_t = valid_times(len(z_t))
        return pearson(lagged_1d(z_t, t_t) @ w, ecg_t[t_t])

    out["shared_space"] = shared_space_r(eeg_tr.shape[1])

    # shared_time: filter with k_sh, fit a 128-ch spatial read-out on train
    u_tr = temporal_filter(eeg_tr, k_sh)
    u_v = temporal_filter(eeg_v, k_sh)
    u_t = temporal_filter(eeg_t, k_sh)
    w = ridge_fit_small(u_tr.T[::2], ecg_tr[::2])
    w = pick_lambda(w, u_v.T, ecg_v)
    out["shared_time"] = pearson(u_t.T @ w, ecg_t)

    # shared_gain / zero_shot: fixed s_sh k_sh^T
    W_sh = np.outer(s_sh, k_sh).ravel()
    pred_tr = ridge_predict(eeg_tr, W_sh)
    pred_t = ridge_predict(eeg_t, W_sh)
    gain = (pred_tr @ ecg_tr) / (pred_tr @ pred_tr + 1e-12)
    out["shared_gain"] = pearson(gain * pred_t, ecg_t)
    out["zero_shot"] = pearson(pred_t, ecg_t)

    # calibration curves
    out["calibration"] = {}
    for sec in CAL_SECONDS:
        n = min(sec * FS, eeg_tr.shape[1])
        entry = {"shared_space": shared_space_r(n)}
        w_full = fit_ridge(eeg_tr[:, :n], ecg_tr[:n])
        best, best_r = None, -2.0
        for lam, wv in w_full.items():
            r = pearson(ridge_predict(eeg_v, wv), ecg_v)
            if r > best_r:
                best, best_r = lam, r
        entry["own_full"] = pearson(ridge_predict(eeg_t, w_full[best]), ecg_t)
        out["calibration"][str(sec)] = entry
    return out


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def fig_models(res, sids, strong, out):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    order = np.argsort([-res[s]["own_full"] for s in sids])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=[1.6, 1])
    x = np.arange(len(sids))
    for m in MODELS:
        vals = [res[sids[i]][m] for i in order]
        ax1.plot(x, vals, lw=1, marker="o", ms=2.5, color=COLORS[m], label=m)
    ax1.axhline(0, color="black", lw=0.5)
    ax1.set_xlabel("subjects, sorted by own_full r")
    ax1.set_ylabel("Pearson r on test 20%")
    ax1.set_title("Per-subject decoder variants", fontsize=9)
    ax1.legend(fontsize=7, frameon=False, ncol=2)
    ax1.grid(alpha=0.25)
    # Summary: median over all, and over strong subjects
    med_all = [np.median([res[s][m] for s in sids]) for m in MODELS]
    med_strong = [np.median([res[s][m] for s in sids if strong[s]]) for m in MODELS] if any(strong.values()) else None
    xb = np.arange(len(MODELS))
    ax2.bar(xb - 0.2, med_all, 0.4, color=[COLORS[m] for m in MODELS], label=f"all (n={len(sids)})")
    if med_strong is not None:
        ax2.bar(xb + 0.2, med_strong, 0.4, color=[COLORS[m] for m in MODELS], alpha=0.5,
                hatch="//", label=f"strong (n={sum(strong.values())})")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(MODELS, rotation=45, ha="right", fontsize=7)
    ax2.set_ylabel("median r")
    ax2.set_title("Median across subjects", fontsize=9)
    ax2.legend(fontsize=7, frameon=False)
    ax2.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_calibration(res, sids, strong, out):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5, 3.4))
    secs = [int(s) for s in CAL_SECONDS]
    for m, ls in [("own_full", "-"), ("shared_space", "--")]:
        for subset, alpha, lab in [(sids, 1.0, "all"), ([s for s in sids if strong[s]], 0.5, "strong")]:
            if not subset:
                continue
            ys = [np.median([res[s]["calibration"][str(sec)][m] for s in subset]) for sec in secs]
            ys.append(np.median([res[s][m] for s in subset]))
            ax.plot(secs + [300], ys, ls=ls, marker="o", ms=3, color=COLORS[m], alpha=alpha,
                    label=f"{m} ({lab}, n={len(subset)})")
    ax.set_xscale("log")
    ax.set_xticks(secs + [300])
    ax.set_xticklabels([str(s) for s in secs] + ["full\n(~300)"])
    ax.set_xlabel("calibration ECG available (s)")
    ax.set_ylabel("median test r")
    ax.set_title("How much per-subject calibration does a linear decoder need?", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description="Shared vs specific decoder structure (LOO)")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--atlas", required=True, help="shared_components.npz from bcg_function_atlas")
    p.add_argument("--fits-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--subjects", nargs="+", default=None, help="subset (default: all in atlas)")
    p.add_argument("--strong-r", type=float, default=0.2)
    p.add_argument("--pool", nargs="+", default=None,
                   help="Subjects from which the shared components are computed "
                        "(leave-one-out within this pool). Default: the whole atlas. "
                        "Used to test transfer within a topographic family.")
    p.add_argument("--tag", default="",
                   help="Suffix for the output JSON/figures (e.g. 'cluster')")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    atlas = np.load(args.atlas, allow_pickle=False)
    all_sids = [str(s) for s in atlas["sids"]]
    S, K, r_within = atlas["S"], atlas["K"], atlas["ridge_r"]
    sids = args.subjects or all_sids
    strong = {s: bool(r_within[all_sids.index(s)] >= args.strong_r) for s in sids}

    pool = args.pool or all_sids
    pool_mask = np.array([s in pool for s in all_sids])
    suffix = f"_{args.tag}" if args.tag else ""
    res_path = os.path.join(args.output_dir, f"shared_specific{suffix}.json")
    res = {}
    if os.path.exists(res_path):
        with open(res_path) as f:
            res = json.load(f).get("per_subject", {})

    for sid in tqdm(sids):
        if sid in res:
            continue
        i = all_sids.index(sid)
        # Leave-one-out shared components, restricted to the pool
        keep = pool_mask & np.array([j != i for j in range(len(all_sids))])
        kept_idx = np.where(keep)[0]
        ref_local = int(np.argmax(r_within[kept_idx]))
        S_loo, _ = align_signs(S[keep], ref_local)
        s_sh = np.linalg.svd(S_loo, full_matrices=False)[2][0]
        if s_sh @ S_loo[ref_local] < 0:
            s_sh = -s_sh
        K_loo = align_kernels(K[keep], ref_local, MAX_SHIFT)
        k_sh = K_loo.mean(0)
        k_sh /= np.linalg.norm(k_sh)

        fit = np.load(os.path.join(args.fits_dir, f"{sid}.npz"), allow_pickle=False)
        W = fit["ridge_w"].astype(np.float64)
        U, Sv, Vt = np.linalg.svd(W, full_matrices=False)
        subj = load_and_split(args.data_dir, sid)
        res[sid] = eval_subject(subj, W, U[:, 0], Vt[0], Sv[0], s_sh, k_sh)
        res[sid]["strong"] = strong[sid]
        with open(res_path, "w") as f:
            json.dump({"per_subject": res}, f, indent=2)

    strong_sids = [s for s in sids if strong[s]]
    summary = {"n": len(sids), "n_strong": len(strong_sids), "strong_r_threshold": args.strong_r}
    for m in MODELS:
        summary[f"{m}_median"] = float(np.median([res[s][m] for s in sids]))
        summary[f"{m}_median_strong"] = float(np.median([res[s][m] for s in strong_sids])) if strong_sids else None
        summary[f"{m}_frac_of_own_full_median"] = float(np.median(
            [res[s][m] / res[s]["own_full"] for s in sids if res[s]["own_full"] > 0.05]))
    for sec in CAL_SECONDS:
        for m in ("own_full", "shared_space"):
            summary[f"cal{sec}s_{m}_median"] = float(np.median([res[s]["calibration"][str(sec)][m] for s in sids]))
    with open(res_path, "w") as f:
        json.dump({"per_subject": res, "summary": summary, "models": MODELS,
                   "pool": pool}, f, indent=2)

    fig_models(res, sids, strong, os.path.join(args.output_dir, f"shared_specific_models{suffix}.png"))
    fig_calibration(res, sids, strong, os.path.join(args.output_dir, f"calibration_curve{suffix}.png"))

    print("\n" + "=" * 60)
    print(f"{'model':<16}{'median r (all)':>16}{'median r (strong)':>20}{'frac of own':>14}")
    for m in MODELS:
        ms = summary[f"{m}_median_strong"]
        print(f"{m:<16}{summary[f'{m}_median']:>16.3f}{(f'{ms:.3f}' if ms is not None else 'n/a'):>20}"
              f"{summary[f'{m}_frac_of_own_full_median']:>14.2f}")
    print("\nCalibration (median r, all subjects):")
    for sec in CAL_SECONDS:
        print(f"  {sec:>4}s  own_full={summary[f'cal{sec}s_own_full_median']:.3f}  "
              f"shared_space={summary[f'cal{sec}s_shared_space_median']:.3f}")
    print(f"\nSaved to {res_path}")


if __name__ == "__main__":
    main()
