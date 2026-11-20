"""
Function atlas: compare the per-subject linear EEG->ECG decoders.

Input: the per-subject fits written by `bcg_template_oracle.py --no-cross`
(`<fits-dir>/{sid}.npz`, containing `ridge_w` (128, 51) and metrics). No raw
data is touched here, so this runs in seconds.

Each subject's decoder is a space x time matrix W_i. We ask what is shared
across subjects and what is not, by factorising it:

    W_i ~= s_i k_i^T     (rank-1 SVD: spatial pattern x temporal kernel)

and comparing the factors with the right invariances:
  - spatial:  |cos(s_i, s_j)|                 (sign-invariant)
  - temporal: max_delta |corr(k_i(t), k_j(t+delta))|  (sign- and latency-invariant)

Outputs (to --output-dir):
  atlas.json            per-subject numbers + cohort summary + metadata correlations
  shared_components.npz s_bar, k_bar, aligned S (N,128), K (N,51), sids
  figures               within-subject distribution, similarity matrices (clustered),
                        spatial topographies, temporal kernels, metadata scatter

Usage:
    python3 scripts/bcg_function_atlas.py --fits-dir eda_output/bcg_atlas/fits \
        --chanlocs-from data/WP2/P010_raw.mat --output-dir eda_output/bcg_atlas
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import scipy.io as sio
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.interpolate import griddata
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FS = 500
LAG_STEP_MS = 4            # RIDGE_LAGS are every 2 samples @ 500 Hz
MAX_SHIFT = 25             # lags (= +-100 ms) searched for temporal alignment
C_WITHIN = "#0072B2"
C_RANDOM = "#999999"
C_DEP = "#D55E00"
C_CTRL = "#009E73"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_fits(fits_dir):
    fits = {}
    for path in sorted(glob.glob(os.path.join(fits_dir, "P*.npz"))):
        sid = os.path.basename(path)[:-4]
        d = np.load(path, allow_pickle=False)
        if "ridge_w" not in d.files:
            continue
        fits[sid] = {"W": d["ridge_w"].astype(np.float64), "lags": d["lags"],
                     "template": d["template"], "metrics": json.loads(str(d["metrics_json"]))}
    return fits


def load_metadata(eda_dir):
    """Per-subject covariates from the EDA JSONs (group, HR, ECG SNR, EEG noise)."""
    meta = {}

    def add(path, fields):
        with open(path) as f:
            for e in json.load(f)["per_subject"]:
                meta.setdefault(e["subject"], {}).update({k: e[k] for k in fields if k in e})

    add(os.path.join(eda_dir, "data_quality.json"), ["group", "mean_variance", "max_variance"])
    add(os.path.join(eda_dir, "hr_hrv_statistics.json"),
        ["mean_hr", "sdnn_ms", "rpeak_amplitude", "ecg_snr"])
    add(os.path.join(eda_dir, "cardiac_per_channel.json"),
        ["max_ecg_corr", "mean_cardiac_power", "best_corr_channel"])
    return meta


def load_chanlocs(mat_path):
    """EEGLAB polar coords -> 2-D head-plot x/y (nose up), plus labels."""
    cl = sio.loadmat(mat_path)["EEG"][0, 0]["chanlocs"][0]
    theta = np.deg2rad(np.array([c["theta"].item() for c in cl]))
    radius = np.array([c["radius"].item() for c in cl])
    labels = [str(c["labels"].item()) for c in cl]
    # EEGLAB: theta measured from the nose, clockwise; radius 0.5 = head rim
    x = radius * np.sin(theta)
    y = radius * np.cos(theta)
    return x, y, labels


# --------------------------------------------------------------------------- #
# Factorisation and alignment
# --------------------------------------------------------------------------- #

def factorise(W):
    """Rank-1 SVD of W (C, L) -> unit spatial s, unit temporal k, gain, rank-1 fraction."""
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    s, k, g = U[:, 0], Vt[0], S[0]
    frac = float(S[0] ** 2 / np.sum(S ** 2))
    # Convention: the temporal kernel's largest-magnitude sample is positive
    if k[np.argmax(np.abs(k))] < 0:
        s, k = -s, -k
    return s, k, g, frac


def align_signs(S, ref_idx):
    """Flip each spatial pattern so it correlates positively with the reference,
    then refine against the first principal component (two rounds suffice)."""
    S = S.copy()
    signs = np.sign(S @ S[ref_idx])
    signs[signs == 0] = 1
    S *= signs[:, None]
    for _ in range(2):
        pc1 = np.linalg.svd(S, full_matrices=False)[2][0]
        signs = np.sign(S @ pc1)
        signs[signs == 0] = 1
        S *= signs[:, None]
    return S, signs


def shifted_corr(a, b, max_shift):
    """max over shift of |corr(a(t), b(t+shift))| and the argmax shift (in lags)."""
    best, best_d = -1.0, 0
    n = len(a)
    for d in range(-max_shift, max_shift + 1):
        if d >= 0:
            x, y = a[:n - d], b[d:]
        else:
            x, y = a[-d:], b[:n + d]
        if len(x) < 10:
            continue
        c = abs(np.corrcoef(x, y)[0, 1])
        if c > best:
            best, best_d = c, d
    return best, best_d


def temporal_similarity(K, max_shift):
    N = len(K)
    sim = np.eye(N)
    shift = np.zeros((N, N), dtype=int)
    for i in range(N):
        for j in range(i + 1, N):
            c, d = shifted_corr(K[i], K[j], max_shift)
            sim[i, j] = sim[j, i] = c
            shift[i, j], shift[j, i] = d, -d
    return sim, shift


def align_kernels(K, ref_idx, max_shift):
    """Shift (and sign-flip) every kernel to best match the reference kernel."""
    Ka = np.zeros_like(K)
    for i in range(len(K)):
        _, d = shifted_corr(K[ref_idx], K[i], max_shift)
        rolled = np.roll(K[i], -d)
        if d > 0:
            rolled[-d:] = 0
        elif d < 0:
            rolled[:-d] = 0
        sgn = np.sign(np.dot(rolled, K[ref_idx])) or 1.0
        Ka[i] = sgn * rolled
    return Ka


def temporal_null(K, max_shift, n_pairs=300, seed=0):
    """Null distribution for the max-shift |corr| statistic.

    Smooth kernels correlate by chance, and taking the max over shifts inflates
    that further, so the raw number is not interpretable on its own. Surrogates
    keep each kernel's power spectrum and randomise its phases (same smoothness,
    no shared shape), then the identical statistic is computed on random pairs.
    """
    rng = np.random.RandomState(seed)
    N, L = K.shape
    vals = []
    for _ in range(n_pairs):
        i, j = rng.choice(N, 2, replace=False)
        sur = []
        for k in (K[i], K[j]):
            spec = np.fft.rfft(k)
            phases = np.exp(1j * rng.uniform(0, 2 * np.pi, len(spec)))
            phases[0] = 1.0
            if L % 2 == 0:
                phases[-1] = 1.0
            sur.append(np.fft.irfft(np.abs(spec) * phases, n=L))
        vals.append(shifted_corr(sur[0], sur[1], max_shift)[0])
    return np.array(vals)


def spatial_null(S, n_pairs=300, seed=0):
    """|cos| between spatial patterns of different subjects after permuting the
    channel order of one of them: same amplitude distribution, no shared topography."""
    rng = np.random.RandomState(seed)
    N = len(S)
    vals = []
    for _ in range(n_pairs):
        i, j = rng.choice(N, 2, replace=False)
        vals.append(abs(S[i] @ S[j][rng.permutation(S.shape[1])]))
    return np.array(vals)


def cluster_order(sim):
    Z = linkage(1 - sim[np.triu_indices(len(sim), 1)], method="average")
    return leaves_list(Z)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "grid.linewidth": 0.5})


def topoplot(ax, values, x, y, title, vlim=None, cmap="RdBu_r"):
    """Interpolated scalp map on the unit disk with electrode dots."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)
    r = 0.55
    gx, gy = np.meshgrid(np.linspace(-r, r, 120), np.linspace(-r, r, 120))
    gz = griddata((x, y), values, (gx, gy), method="cubic")
    gz[np.hypot(gx, gy) > r] = np.nan
    v = vlim if vlim is not None else np.nanmax(np.abs(values))
    ax.imshow(gz, extent=(-r, r, -r, r), origin="lower", cmap=cmap, vmin=-v, vmax=v)
    ax.add_patch(plt.Circle((0, 0), r, fill=False, lw=0.8, color="black"))
    ax.plot([-0.05, 0, 0.05], [r, r + 0.04, r], color="black", lw=0.8)  # nose
    ax.scatter(x, y, s=3, color="black", alpha=0.5)
    ax.set_title(title, fontsize=8)


def fig_within_distribution(res, random_mean, out):
    _style()
    r = np.array([v["ridge_r"] for v in res.values()])
    f1 = np.array([v["f1"] for v in res.values()])
    grp = np.array([v.get("group", "") for v in res.values()])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, vals, name in zip(axes, [r, f1], ["ridge decoder Pearson r", "matched-filter F1 (±25 ms)"]):
        bins = np.linspace(min(0, vals.min()), max(0.5, vals.max()), 26)
        ax.hist(vals[grp == "depressed"], bins=bins, color=C_DEP, alpha=0.8, label="depressed")
        ax.hist(vals[grp == "control"], bins=bins, color=C_CTRL, alpha=0.8, label="control",
                bottom=np.histogram(vals[grp == "depressed"], bins=bins)[0])
        ax.axvline(np.median(vals), color="black", lw=1, ls="--",
                   label=f"median {np.median(vals):.3f}")
        ax.set_xlabel(f"within-subject {name} (test 20%)")
        ax.set_ylabel("subjects")
        ax.legend(fontsize=7, frameon=False)
    axes[1].axvline(random_mean, color=C_RANDOM, lw=1.2, ls=":", label=f"random {random_mean:.3f}")
    axes[1].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Within-subject linear decodability, N={len(r)}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_similarity(sim, sids, order, title, out, strength=None):
    _style()
    plt.rcParams["axes.grid"] = False
    S = sim[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    im = ax.imshow(S, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks(range(len(sids)))
    ax.set_yticklabels([sids[i] for i in order], fontsize=4)
    if strength is not None:
        # Mark the subjects with usable within-subject signal
        for row, i in enumerate(order):
            if strength[i]:
                ax.get_yticklabels()[row].set_color(C_WITHIN)
                ax.get_yticklabels()[row].set_fontweight("bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("similarity")
    off = S[~np.eye(len(S), dtype=bool)]
    ax.set_title(f"{title}\n(hierarchically clustered; off-diagonal mean {off.mean():.3f}, "
                 f"median {np.median(off):.3f})", fontsize=9)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_spatial(S, s_bar, sids, strong_idx, x, y, out):
    """Shared spatial pattern + the strongest subjects' own patterns."""
    _style()
    n_show = min(7, len(strong_idx))
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    topoplot(axes[0, 0], s_bar, x, y, "shared pattern s̄ (PC1 of all subjects)")
    for ax, i in zip(axes.flat[1:], strong_idx[:n_show]):
        topoplot(ax, S[i], x, y, f"{sids[i]}")
    for ax in axes.flat[1 + n_show:]:
        ax.axis("off")
    fig.suptitle("Spatial patterns s_i (sign-aligned, unit norm): shared vs strongest subjects",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_temporal(K_aligned, k_bar, sids, order, lags_ms, strength, out):
    _style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6.5), height_ratios=[3, 1.2], sharex=True)
    ax1.grid(False)
    Ko = K_aligned[order]
    v = np.abs(Ko).max()
    ax1.imshow(Ko, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v,
               extent=(lags_ms[0], lags_ms[-1], len(sids), 0))
    ax1.set_yticks(np.arange(len(sids)) + 0.5)
    ax1.set_yticklabels([sids[i] for i in order], fontsize=4)
    for row, i in enumerate(order):
        if strength[i]:
            ax1.get_yticklabels()[row].set_color(C_WITHIN)
            ax1.get_yticklabels()[row].set_fontweight("bold")
    ax1.set_title("Temporal kernels k_i (shift/sign-aligned to the reference, clustered)", fontsize=9)
    ax2.plot(lags_ms, k_bar, color=C_WITHIN, lw=1.5, label="mean kernel k̄")
    ax2.fill_between(lags_ms, K_aligned.mean(0) - K_aligned.std(0),
                     K_aligned.mean(0) + K_aligned.std(0), color=C_WITHIN, alpha=0.15,
                     label="±1 sd across subjects")
    ax2.axvline(0, color="black", lw=0.6, ls="--")
    ax2.set_xlabel("lag of EEG relative to ECG sample (ms)")
    ax2.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_metadata(res, corr, out):
    _style()
    keys = [k for k in corr if not np.isnan(corr[k]["rho"])]
    if not keys:
        return
    cols = 3
    rows = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.7 * rows), squeeze=False)
    r = np.array([v["ridge_r"] for v in res.values()])
    grp = np.array([v.get("group", "") for v in res.values()])
    for ax, k in zip(axes.flat, keys):
        x = np.array([v.get(k, np.nan) for v in res.values()], dtype=float)
        for g, c in [("depressed", C_DEP), ("control", C_CTRL)]:
            m = grp == g
            ax.scatter(x[m], r[m], s=12, color=c, alpha=0.8, label=g, edgecolor="white", linewidth=0.4)
        if k in ("mean_variance", "max_variance", "mean_cardiac_power", "max_ecg_corr"):
            ax.set_xscale("log")
        ax.set_xlabel(k)
        ax.set_ylabel("within ridge r")
        ax.set_title(f"Spearman ρ={corr[k]['rho']:.2f}, p={corr[k]['p']:.3f}", fontsize=8)
    axes.flat[0].legend(fontsize=7, frameon=False)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_rank1(res, out):
    _style()
    fr = np.array([v["rank1_fraction"] for v in res.values()])
    r = np.array([v["ridge_r"] for v in res.values()])
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.scatter(fr, r, s=14, color=C_WITHIN, edgecolor="white", linewidth=0.4)
    rho, p = spearmanr(fr, r)
    ax.set_xlabel("rank-1 fraction of W_i  (σ₁² / Σσ²)")
    ax.set_ylabel("within ridge r")
    ax.set_title(f"Is the decoder separable (space × time)?  ρ={rho:.2f}, p={p:.3f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description="Compare per-subject linear EEG->ECG decoders")
    p.add_argument("--fits-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--eda-dir", default="eda_output/json")
    p.add_argument("--chanlocs-from", default="data/WP2/P010_raw.mat")
    p.add_argument("--strong-r", type=float, default=0.2,
                   help="within ridge r above which a subject counts as 'usable signal'")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    fits = load_fits(args.fits_dir)
    meta = load_metadata(args.eda_dir)
    sids = sorted(fits)
    N = len(sids)
    print(f"{N} subjects with ridge fits")
    lags_ms = fits[sids[0]]["lags"] * (1000 / FS)

    # --- factorise every decoder -------------------------------------------
    S = np.zeros((N, 128))
    K = np.zeros((N, len(lags_ms)))
    res = {}
    for i, sid in enumerate(sids):
        s, k, g, frac = factorise(fits[sid]["W"])
        S[i], K[i] = s, k
        m = fits[sid]["metrics"]
        res[sid] = {"ridge_r": m["ridge_within"]["r"], "f1": m["template_within"]["f1"],
                    "random_f1": m["random_f1"], "n_train_beats": m["n_train_beats"],
                    "rank1_fraction": frac, "gain": float(g),
                    "kernel_peak_lag_ms": float(lags_ms[np.argmax(np.abs(k))]),
                    "w_norm": float(np.linalg.norm(fits[sid]["W"]))}
        res[sid].update(meta.get(sid, {}))

    r_within = np.array([res[s]["ridge_r"] for s in sids])
    strong = r_within >= args.strong_r
    ref = int(np.argmax(r_within))
    strong_idx = list(np.argsort(-r_within))

    # --- align and compare -------------------------------------------------
    S_al, _ = align_signs(S, ref)
    s_bar = np.linalg.svd(S_al, full_matrices=False)[2][0]
    if s_bar @ S_al[ref] < 0:
        s_bar = -s_bar
    spatial_sim = np.abs(S_al @ S_al.T)
    temporal_sim, shift = temporal_similarity(K, MAX_SHIFT)
    K_al = align_kernels(K, ref, MAX_SHIFT)
    k_bar = K_al.mean(0)
    k_bar /= np.linalg.norm(k_bar)
    spatial_order = cluster_order(spatial_sim)
    temporal_order = cluster_order(temporal_sim)

    for i, sid in enumerate(sids):
        res[sid]["spatial_sim_to_shared"] = float(abs(S_al[i] @ s_bar))
        res[sid]["temporal_sim_to_shared"] = float(shifted_corr(k_bar, K[i], MAX_SHIFT)[0])
        res[sid]["spatial_sim_mean_others"] = float(np.mean(np.delete(spatial_sim[i], i)))
        res[sid]["temporal_sim_mean_others"] = float(np.mean(np.delete(temporal_sim[i], i)))
        res[sid]["shift_to_ref_ms"] = float(shift[ref, i] * LAG_STEP_MS)

    # --- metadata correlations ---------------------------------------------
    corr = {}
    for key in ["max_ecg_corr", "mean_cardiac_power", "ecg_snr", "rpeak_amplitude",
                "mean_hr", "sdnn_ms", "mean_variance", "max_variance", "rank1_fraction"]:
        x = np.array([res[s].get(key, np.nan) for s in sids], dtype=float)
        ok = ~np.isnan(x)
        if ok.sum() > 5:
            rho, pv = spearmanr(x[ok], r_within[ok])
            corr[key] = {"rho": float(rho), "p": float(pv), "n": int(ok.sum())}
    grp = np.array([res[s].get("group", "") for s in sids])
    group_cmp = {g: {"n": int((grp == g).sum()),
                     "ridge_r_median": float(np.median(r_within[grp == g])),
                     "n_strong": int(strong[grp == g].sum())}
                 for g in ("depressed", "control") if (grp == g).any()}

    off = ~np.eye(N, dtype=bool)
    ss, ts = spatial_sim[off], temporal_sim[off]
    strong_off = np.outer(strong, strong) & off
    t_null = temporal_null(K, MAX_SHIFT)
    s_null = spatial_null(S_al)
    summary = {
        "n_subjects": N, "strong_r_threshold": args.strong_r,
        "n_strong": int(strong.sum()), "strong_subjects": [sids[i] for i in np.where(strong)[0]],
        "ridge_r_median": float(np.median(r_within)), "ridge_r_mean": float(r_within.mean()),
        "f1_median": float(np.median([res[s]["f1"] for s in sids])),
        "random_f1_mean": float(np.mean([res[s]["random_f1"] for s in sids])),
        "rank1_fraction_median": float(np.median([res[s]["rank1_fraction"] for s in sids])),
        "spatial_sim_offdiag_mean": float(ss.mean()), "spatial_sim_offdiag_median": float(np.median(ss)),
        "temporal_sim_offdiag_mean": float(ts.mean()), "temporal_sim_offdiag_median": float(np.median(ts)),
        "spatial_sim_strong_pairs_mean": float(spatial_sim[strong_off].mean()) if strong_off.any() else None,
        "temporal_sim_strong_pairs_mean": float(temporal_sim[strong_off].mean()) if strong_off.any() else None,
        "spatial_sim_null_random_unit_vectors": float(np.sqrt(2 / (np.pi * 128))),
        "spatial_sim_null_permutation_mean": float(s_null.mean()),
        "spatial_sim_null_permutation_p95": float(np.percentile(s_null, 95)),
        "temporal_sim_null_surrogate_mean": float(t_null.mean()),
        "temporal_sim_null_surrogate_p95": float(np.percentile(t_null, 95)),
        "temporal_sim_frac_pairs_above_null_p95": float(np.mean(ts > np.percentile(t_null, 95))),
        "spatial_sim_frac_pairs_above_null_p95": float(np.mean(ss > np.percentile(s_null, 95))),
        "shared_spatial_pc1_variance_fraction": float(
            np.linalg.svd(S_al, compute_uv=False)[0] ** 2 / np.sum(np.linalg.svd(S_al, compute_uv=False) ** 2)),
        "kernel_peak_lag_ms_median": float(np.median([res[s]["kernel_peak_lag_ms"] for s in sids])),
        "kernel_peak_lag_ms_iqr": [float(np.percentile([res[s]["kernel_peak_lag_ms"] for s in sids], q)) for q in (25, 75)],
        "metadata_spearman_vs_ridge_r": corr, "group_comparison": group_cmp,
        "reference_subject": sids[ref],
    }

    with open(os.path.join(args.output_dir, "atlas.json"), "w") as f:
        json.dump({"subjects": sids, "per_subject": res, "summary": summary}, f, indent=2)
    np.savez(os.path.join(args.output_dir, "shared_components.npz"),
             sids=np.array(sids), S=S_al, K=K, K_aligned=K_al, s_bar=s_bar, k_bar=k_bar,
             spatial_sim=spatial_sim, temporal_sim=temporal_sim, shift=shift,
             ridge_r=r_within, lags_ms=lags_ms)

    # --- figures -----------------------------------------------------------
    x, y, _ = load_chanlocs(args.chanlocs_from)
    fig_within_distribution(res, summary["random_f1_mean"],
                            os.path.join(args.output_dir, "within_distribution.png"))
    fig_similarity(spatial_sim, sids, spatial_order, "Spatial similarity |cos(s_i, s_j)|",
                   os.path.join(args.output_dir, "spatial_similarity.png"), strong)
    fig_similarity(temporal_sim, sids, temporal_order,
                   "Temporal similarity max_δ |corr(k_i, k_j(·+δ))|",
                   os.path.join(args.output_dir, "temporal_similarity.png"), strong)
    fig_spatial(S_al, s_bar, sids, strong_idx, x, y,
                os.path.join(args.output_dir, "spatial_patterns.png"))
    fig_temporal(K_al, k_bar, sids, temporal_order, lags_ms, strong,
                 os.path.join(args.output_dir, "temporal_kernels.png"))
    fig_metadata(res, corr, os.path.join(args.output_dir, "metadata_vs_r.png"))
    fig_rank1(res, os.path.join(args.output_dir, "rank1_fraction.png"))

    # --- console -----------------------------------------------------------
    print("\n" + "=" * 70)
    for k, v in summary.items():
        if isinstance(v, (int, float, str)) or v is None:
            print(f"{k:<44}{v}")
    print("\nStrong subjects (r >= %.2f):" % args.strong_r)
    for i in strong_idx[:summary["n_strong"]]:
        s = sids[i]
        print(f"  {s}  r={res[s]['ridge_r']:.3f}  F1={res[s]['f1']:.3f}  "
              f"rank1={res[s]['rank1_fraction']:.2f}  peak lag={res[s]['kernel_peak_lag_ms']:+.0f} ms  "
              f"spatial~shared={res[s]['spatial_sim_to_shared']:.2f}  "
              f"temporal~shared={res[s]['temporal_sim_to_shared']:.2f}  {res[s].get('group','')}")
    print("\nMetadata Spearman vs within r:")
    for k, v in corr.items():
        print(f"  {k:<22} rho={v['rho']:+.3f}  p={v['p']:.3f}  n={v['n']}")
    print(f"\nSaved to {args.output_dir}/")


if __name__ == "__main__":
    main()
