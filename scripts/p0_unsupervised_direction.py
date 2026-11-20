"""
P0 pre-test for CW-3: is the cardiac spatial direction identifiable from EEG ALONE?

CW-3 assumes a network can infer a subject's cardiac spatial filter s_i from
raw EEG without ECG. Before training anything, check it with a closed-form,
label-free method:

    u* = argmax_u  u^T (C_tau + C_2tau) u  /  u^T C_0 u

where C_tau = sym(E[x(t) x(t+tau)^T]) is the lagged covariance. A component
periodic with period tau has autocorrelation ~1 at tau, so the generalised
eigenvector with the largest eigenvalue is the most "tau-periodic" direction.
The period is unknown without ECG, so it is scanned over 0.5-1.5 s and the
tau with the largest top eigenvalue is taken (the cardiac period should win:
alpha has period 0.1 s, eye movements are aperiodic). Adding the harmonic
C_2tau sharpens the criterion for pulse-like signals.

Per subject (train segment only, as in Phase 1):
  - |cos(u, s_ridge)|            does it find the oracle direction?
  - tau* vs median RR            does EEG alone reveal the heart period?
  - r(u) vs r(s_ridge)           decoding r when only the 51-lag kernel is fitted
                                  (Phase 1 'shared_space' protocol with s := u)
  - controls: PC1 of EEG (largest-variance direction), random direction

Go criterion (spec section 5.4): median |cos| > 0.5 on strong subjects and
r(u) >= 50% of r(s_ridge).

Usage:
    python3 scripts/p0_unsupervised_direction.py --data-dir data/WP2 \
        --fits-dir eda_output/bcg_atlas/fits --output-dir eda_output/p0_direction
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.linalg as sla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from bcg_template_oracle import FS, load_and_split, segment, pearson  # noqa: E402
from bcg_shared_specific import (ridge_fit_small, pick_lambda, valid_times,  # noqa: E402
                                 spatial_project, lagged_1d)

TAU_GRID_S = np.arange(0.50, 1.51, 0.01)     # candidate periods (40-120 bpm)
C_OK = "#0072B2"
C_CTRL = "#999999"


def lagged_cov(x, lag):
    """sym(E[x(t) x(t+lag)^T]) for zero-mean x (C, T)."""
    T = x.shape[1]
    a, b = x[:, :T - lag], x[:, lag:]
    C = a @ b.T / (T - lag)
    return 0.5 * (C + C.T)


def periodic_direction(eeg, tau_grid_s, ridge=1e-3, criterion="harmonic", scan_hp_hz=None):
    """Scan tau, return the best direction, its tau and the eigenvalue curve.

    criterion:
      'harmonic'  C_tau + C_2tau            (periodic at tau, harmonic-sharpened)
      'contrast'  C_tau - C_tau/2           (a pulse train correlates at tau and
                                             ~0 at tau/2; slow drift correlates
                                             at both and cancels)
    scan_hp_hz: optional extra high-pass applied ONLY for the direction search
      (QRS energy is 5-40 Hz; respiration/drift below 1 Hz inflate long lags).
    """
    x = eeg - eeg.mean(axis=1, keepdims=True)
    if scan_hp_hz:
        import scipy.signal as sps
        sos = sps.butter(4, scan_hp_hz, btype="high", fs=FS, output="sos")
        x = sps.sosfiltfilt(sos, x, axis=-1)
    C0 = x @ x.T / x.shape[1]
    C0 += ridge * np.trace(C0) / len(C0) * np.eye(len(C0))
    best = (-np.inf, None, None)
    curve = []
    for tau_s in tau_grid_s:
        lag = int(round(tau_s * FS))
        if criterion == "harmonic":
            Ct = lagged_cov(x, lag) + lagged_cov(x, 2 * lag)
        else:
            Ct = lagged_cov(x, lag) - lagged_cov(x, lag // 2)
        w, V = sla.eigh(Ct, C0, subset_by_index=[len(C0) - 1, len(C0) - 1])
        curve.append(float(w[0]))
        if w[0] > best[0]:
            best = (float(w[0]), V[:, 0], tau_s)
    u = best[1] / np.linalg.norm(best[1])
    return u, best[2], np.array(curve)


def kernel_only_r(subj, s):
    """Phase 1 'shared_space' protocol: fix the spatial filter, fit a 51-lag kernel
    on train (lambda on val), report Pearson r on test."""
    eeg_tr, ecg_tr, _, _ = segment(subj, "train")
    eeg_v, ecg_v, _, _ = segment(subj, "val")
    eeg_t, ecg_t, _, _ = segment(subj, "test")
    z_tr, z_v, z_t = (spatial_project(e, s) for e in (eeg_tr, eeg_v, eeg_t))
    t_tr = valid_times(len(z_tr), stride=2)
    w = ridge_fit_small(lagged_1d(z_tr, t_tr), ecg_tr[t_tr])
    t_v = valid_times(len(z_v))
    w = pick_lambda(w, lagged_1d(z_v, t_v), ecg_v[t_v])
    t_t = valid_times(len(z_t))
    return pearson(lagged_1d(z_t, t_t) @ w, ecg_t[t_t])


def abs_cos(a, b):
    return float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    p = argparse.ArgumentParser(description="P0: unsupervised cardiac direction from EEG")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--fits-dir", required=True)
    p.add_argument("--output-dir", default="eda_output/p0_direction")
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--strong-r", type=float, default=0.2)
    p.add_argument("--criterion", choices=["harmonic", "contrast"], default="harmonic")
    p.add_argument("--scan-hp", type=float, default=None,
                   help="extra high-pass (Hz) for the direction search only")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    sids = args.subjects or sorted(f[:-4] for f in os.listdir(args.fits_dir) if f.endswith(".npz"))
    out_path = os.path.join(args.output_dir, "p0_results.json")
    res = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            res = json.load(f).get("per_subject", {})

    rng = np.random.RandomState(0)
    for sid in tqdm(sids):
        if sid in res:
            continue
        fit = np.load(os.path.join(args.fits_dir, f"{sid}.npz"), allow_pickle=False)
        W = fit["ridge_w"].astype(np.float64)
        s_ridge = np.linalg.svd(W, full_matrices=False)[0][:, 0]
        r_within = json.loads(str(fit["metrics_json"]))["ridge_within"]["r"]

        subj = load_and_split(args.data_dir, sid)
        eeg_tr, _, rp_tr, _ = segment(subj, "train")
        rr_s = float(np.median(np.diff(rp_tr)) / FS)

        u, tau_star, curve = periodic_direction(eeg_tr, TAU_GRID_S, criterion=args.criterion,
                                                scan_hp_hz=args.scan_hp)
        pc1 = np.linalg.svd(eeg_tr - eeg_tr.mean(axis=1, keepdims=True),
                            full_matrices=False)[0][:, 0]
        rnd = rng.randn(128)
        rnd /= np.linalg.norm(rnd)
        # Also the direction found at the TRUE period (oracle tau, label-free u):
        # separates "wrong period" from "wrong direction" failures.
        u_true_tau, _, _ = periodic_direction(eeg_tr, np.array([rr_s]), criterion=args.criterion,
                                              scan_hp_hz=args.scan_hp)

        res[sid] = {
            "r_within": r_within,
            "rr_s": rr_s, "tau_star_s": tau_star,
            "tau_rel_error": float(abs(tau_star - rr_s) / rr_s),
            "eig_curve": curve.tolist(),
            "cos_u_ridge": abs_cos(u, s_ridge),
            "cos_utrue_ridge": abs_cos(u_true_tau, s_ridge),
            "cos_pc1_ridge": abs_cos(pc1, s_ridge),
            "cos_rand_ridge": abs_cos(rnd, s_ridge),
            "r_ridge_s": kernel_only_r(subj, s_ridge),
            "r_u": kernel_only_r(subj, u),
            "r_utrue": kernel_only_r(subj, u_true_tau),
            "r_pc1": kernel_only_r(subj, pc1),
            "r_rand": kernel_only_r(subj, rnd),
        }
        with open(out_path, "w") as f:
            json.dump({"per_subject": res}, f, indent=2)

    # ---- summary -----------------------------------------------------------
    sids = sorted(res)
    rw = np.array([res[s]["r_within"] for s in sids])
    strong = rw >= args.strong_r
    def med(key, mask=None):
        v = np.array([res[s][key] for s in sids])
        return float(np.median(v if mask is None else v[mask]))
    summary = {"n": len(sids), "n_strong": int(strong.sum())}
    for key in ["cos_u_ridge", "cos_utrue_ridge", "cos_pc1_ridge", "cos_rand_ridge",
                "r_ridge_s", "r_u", "r_utrue", "r_pc1", "r_rand", "tau_rel_error"]:
        summary[f"{key}_median_all"] = med(key)
        summary[f"{key}_median_strong"] = med(key, strong) if strong.any() else None
    ratio = [res[s]["r_u"] / res[s]["r_ridge_s"] for s in sids
             if strong[sids.index(s)] and res[s]["r_ridge_s"] > 0.05]
    summary["r_u_over_r_ridge_median_strong"] = float(np.median(ratio)) if ratio else None
    summary["tau_within_10pct_frac_strong"] = float(np.mean(
        [res[s]["tau_rel_error"] < 0.10 for s in sids if strong[sids.index(s)]])) if strong.any() else None
    go = (summary["cos_u_ridge_median_strong"] or 0) > 0.5 and (summary["r_u_over_r_ridge_median_strong"] or 0) >= 0.5
    summary["go_criterion_met"] = bool(go)
    with open(out_path, "w") as f:
        json.dump({"per_subject": res, "summary": summary, "tau_grid_s": TAU_GRID_S.tolist()}, f, indent=2)

    # ---- figures -----------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    ax = axes[0]
    for key, c, lab in [("cos_u_ridge", C_OK, "periodic direction u"),
                        ("cos_pc1_ridge", "#E69F00", "PC1 (largest variance)"),
                        ("cos_rand_ridge", C_CTRL, "random")]:
        v = np.array([res[s][key] for s in sids])
        ax.scatter(rw, v, s=14, color=c, label=lab, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axhline(0.5, color="black", lw=0.8, ls="--", label="go threshold")
    ax.set_xlabel("within-subject ridge r (Phase 1)")
    ax.set_ylabel("|cos(direction, s_ridge)|")
    ax.set_title("Does label-free u point at the oracle filter?", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    ax = axes[1]
    x = np.array([res[s]["r_ridge_s"] for s in sids])
    y = np.array([res[s]["r_u"] for s in sids])
    ax.scatter(x, y, s=14, color=C_OK, edgecolor="white", linewidth=0.4)
    lim = max(x.max(), y.max()) + 0.05
    ax.plot([0, lim], [0, lim], color="black", lw=0.6, ls="--", label="y = x")
    ax.plot([0, lim], [0, 0.5 * lim], color=C_CTRL, lw=0.6, ls=":", label="y = x/2 (go)")
    ax.set_xlabel("r with oracle s_ridge (kernel refit)")
    ax.set_ylabel("r with label-free u (kernel refit)")
    ax.set_title("Decoding with the unsupervised direction", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    ax = axes[2]
    rr = np.array([res[s]["rr_s"] for s in sids]) * 1000
    ts = np.array([res[s]["tau_star_s"] for s in sids]) * 1000
    ax.scatter(rr[~strong], ts[~strong], s=12, color=C_CTRL, label="weak / null", edgecolor="white", linewidth=0.4)
    ax.scatter(rr[strong], ts[strong], s=16, color=C_OK, label="strong (r ≥ 0.2)", edgecolor="white", linewidth=0.4)
    ax.plot([500, 1500], [500, 1500], color="black", lw=0.6, ls="--")
    ax.set_xlabel("true median RR (ms, from ECG)")
    ax.set_ylabel("period found from EEG alone (ms)")
    ax.set_title("Is the heart period visible in EEG alone?", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "p0_summary.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 64)
    for k, v in summary.items():
        print(f"{k:<40}{v}")
    print(f"\nSaved to {args.output_dir}/")


if __name__ == "__main__":
    main()
