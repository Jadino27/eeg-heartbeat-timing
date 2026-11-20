"""
BCG template oracle: how much cardiac information does scalp EEG carry,
and how subject-specific is it?

This is a diagnostic, not a model. For each subject, we use the ground-truth
R-peaks (from the simultaneous ECG) to build the *best linear cardiac
detector we can* from the EEG, then measure (a) how well it detects beats on
held-out time of the SAME subject and (b) how well it transfers to OTHER
subjects. The result is an upper bound on what any learned model can extract,
and a mechanistic explanation of why cross-subject models have failed.

Per subject (temporal split 70% train / 10% val / 20% test):
  1. BCG template: average of EEG epochs locked to train R-peaks,
     window [-200 ms, +600 ms] -> (128, 400).
  2. Whitened matched filter: score(t) = sum_ch corr(T_ch, x_ch)(t) / var_ch.
     Peak-pick with a 300 ms refractory distance; height threshold tuned on
     val, evaluated on test -> R-peak F1 (+-25 ms), same metric as CardioDetect.
  3. Ridge decoder: ECG[t] ~ EEG[:, t-100ms .. t+100ms] (closed form,
     accumulated in chunks). Lambda tuned on val -> Pearson r on test.
  4. Random baseline: periodic beats at the train mean RR, random phase.

Cross-subject: template/ridge of subject i applied to subject j's test
segment (threshold tuned on j's val, same as the diagonal) -> N x N matrices.
Also template-to-template similarity (correlation of flattened templates)
and per-subject BCG latency (argmax of global field power).

Usage:
    python3 scripts/bcg_template_oracle.py --data-dir data/WP2 \
        --subjects P052 P119 P090 P028 P017 P019 P050 P010 P030 P040 P016 P066 \
        --output-dir eda_output/bcg_oracle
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

# Make `src` importable when run as a plain script from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.preprocess import get_subject_list, load_subject, preprocess_subject  # noqa: E402
from src.data.sync import resynchronise  # noqa: E402
from src.training.cardiodetect_train import rpeak_f1  # noqa: E402

FS = 500
TOLERANCE = 13            # samples, +-25 ms @ 500 Hz (same as CardioDetect)
REFRACTORY = 150          # samples, 300 ms minimum inter-beat distance
TEMPLATE_PRE = 100        # samples before R-peak (-200 ms)
TEMPLATE_POST = 300       # samples after R-peak (+600 ms)
TEMPLATE_LEN = TEMPLATE_PRE + TEMPLATE_POST
RIDGE_LAGS = np.arange(-50, 51, 2)   # +-100 ms at 4 ms resolution -> 51 lags
RIDGE_LAMBDAS = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]
THRESH_GRID = np.linspace(0.0, 4.0, 41)  # score threshold in units of std

# Okabe-Ito categorical colors: colorblind-safe, fixed order
C_WITHIN = "#0072B2"
C_CROSS = "#E69F00"
C_RANDOM = "#999999"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_and_split(data_dir, sid, sync=None):
    """Load one subject, preprocess like the DL pipeline, split by time.

    With `sync` (a sync_table.json dict), the ECG and R-peaks are first moved
    onto the EEG time base exactly as in src/data/preprocess.py --sync-table.

    Returns a dict with 'eeg' (128, T), 'ecg' (T,), 'rpeaks' (N,), and
    'bounds': (t_val, t_test) sample indices delimiting train / val / test.
    """
    eeg, ecg, rpeaks = load_subject(data_dir, sid)
    min_len = min(eeg.shape[1], ecg.shape[0])
    eeg, ecg = eeg[:, :min_len], ecg[:min_len]
    rpeaks = rpeaks[rpeaks < min_len]
    if sync is not None:
        v = sync["subjects"][sid]
        eeg, ecg, rpeaks, _ = resynchronise(eeg, ecg, rpeaks, v["offset_ms"], sync["drift_ms_per_min"])
        min_len = ecg.shape[0]
    eeg, ecg = preprocess_subject(eeg, ecg)

    t_val = int(0.7 * min_len)
    t_test = int(0.8 * min_len)
    return {"eeg": eeg.astype(np.float64), "ecg": ecg.astype(np.float64),
            "rpeaks": rpeaks, "bounds": (t_val, t_test), "T": min_len}


def segment(subj, which):
    """Return (eeg, ecg, rpeaks_local, offset) for 'train' / 'val' / 'test'."""
    t_val, t_test = subj["bounds"]
    lo, hi = {"train": (0, t_val), "val": (t_val, t_test),
              "test": (t_test, subj["T"])}[which]
    rp = subj["rpeaks"]
    rp = rp[(rp >= lo) & (rp < hi)] - lo
    return subj["eeg"][:, lo:hi], subj["ecg"][lo:hi], rp, lo


# --------------------------------------------------------------------------- #
# Template + matched filter
# --------------------------------------------------------------------------- #

def build_template(eeg, rpeaks):
    """Average EEG epochs locked to the R-peaks -> (C, TEMPLATE_LEN).

    Only beats whose full window lies inside the segment are used. Returns
    the template, the per-channel noise variance (whitening weights), and
    the number of beats averaged.
    """
    C, T = eeg.shape
    valid = rpeaks[(rpeaks - TEMPLATE_PRE >= 0) & (rpeaks + TEMPLATE_POST < T)]
    idx = valid[:, None] + np.arange(-TEMPLATE_PRE, TEMPLATE_POST)[None, :]
    epochs = eeg[:, idx]                       # (C, N, L)
    template = epochs.mean(axis=1)             # (C, L)
    template -= template.mean(axis=1, keepdims=True)
    var = eeg.var(axis=1) + 1e-8               # (C,)
    return template, var, len(valid)


def matched_filter_score(eeg, template, var):
    """Whitened multichannel matched filter -> score aligned to R-peak time.

    correlate(x, T, 'valid')[t] = sum_k x[t+k] T[k], so the window starting
    at t corresponds to an R-peak at t + TEMPLATE_PRE. We shift so that
    score[t] refers to a putative R-peak at sample t.
    """
    C, T = eeg.shape
    score = np.zeros(T)
    for ch in range(C):
        s = signal.correlate(eeg[ch], template[ch], mode="valid", method="fft")
        score[TEMPLATE_PRE:TEMPLATE_PRE + len(s)] += s / var[ch]
    return score


def pick_peaks(score, k):
    """Peak-pick at height = mean + k*std with physiological refractoriness."""
    h = score.mean() + k * score.std()
    peaks, _ = signal.find_peaks(score, distance=REFRACTORY, height=h)
    return peaks


def tune_threshold(score_val, rp_val):
    """Choose k on the validation segment by maximising F1."""
    best_k, best_f1 = THRESH_GRID[0], -1.0
    for k in THRESH_GRID:
        f1 = rpeak_f1(pick_peaks(score_val, k), rp_val, TOLERANCE)["f1"]
        if f1 > best_f1:
            best_k, best_f1 = k, f1
    return float(best_k), float(best_f1)


def evaluate_template(template, var, subj_target):
    """Apply a template to a target subject: tune k on its val, score its test."""
    eeg_v, _, rp_v, _ = segment(subj_target, "val")
    eeg_t, _, rp_t, _ = segment(subj_target, "test")
    k, f1_val = tune_threshold(matched_filter_score(eeg_v, template, var), rp_v)
    m = rpeak_f1(pick_peaks(matched_filter_score(eeg_t, template, var), k), rp_t,
                 TOLERANCE)
    m["k"] = k
    m["f1_val"] = f1_val
    return m


def random_baseline(subj, n_draws=20, seed=0):
    """Periodic beats at the train mean RR with random phase, on the test segment."""
    _, _, rp_tr, _ = segment(subj, "train")
    _, ecg_t, rp_t, _ = segment(subj, "test")
    rr = np.median(np.diff(rp_tr))
    rng = np.random.RandomState(seed)
    f1s = []
    for _ in range(n_draws):
        phase = rng.randint(0, int(rr))
        pred = np.arange(phase, len(ecg_t), rr).astype(int)
        f1s.append(rpeak_f1(pred, rp_t, TOLERANCE)["f1"])
    return float(np.mean(f1s))


# --------------------------------------------------------------------------- #
# Ridge decoder
# --------------------------------------------------------------------------- #

def lagged_features(eeg, t_idx):
    """Build (len(t_idx), C*len(RIDGE_LAGS)) lagged-EEG features for times t_idx."""
    idx = t_idx[:, None] + RIDGE_LAGS[None, :]        # (n, L)
    X = eeg[:, idx]                                   # (C, n, L)
    return X.transpose(1, 0, 2).reshape(len(t_idx), -1)


def fit_ridge(eeg, ecg, stride=3, chunk=4000):
    """Closed-form ridge, accumulating X^T X and X^T y without storing X.

    Returns a dict lambda -> weight vector, solved from one eigendecomposition
    of X^T X so the lambda sweep costs almost nothing extra.
    """
    T = eeg.shape[1]
    lo, hi = -RIDGE_LAGS.min(), T - RIDGE_LAGS.max()
    t_all = np.arange(lo, hi, stride)
    D = eeg.shape[0] * len(RIDGE_LAGS)
    XtX = np.zeros((D, D))
    Xty = np.zeros(D)
    for s in range(0, len(t_all), chunk):
        t = t_all[s:s + chunk]
        X = lagged_features(eeg, t)
        XtX += X.T @ X
        Xty += X.T @ ecg[t]
    evals, evecs = np.linalg.eigh(XtX)
    proj = evecs.T @ Xty
    return {lam: evecs @ (proj / (evals + lam)) for lam in RIDGE_LAMBDAS}


def ridge_predict(eeg, w, chunk=20000):
    """Predict ECG over the whole segment; edges (no full lag window) are 0."""
    T = eeg.shape[1]
    lo, hi = -RIDGE_LAGS.min(), T - RIDGE_LAGS.max()
    pred = np.zeros(T)
    for s in range(lo, hi, chunk):
        t = np.arange(s, min(s + chunk, hi))
        pred[t] = lagged_features(eeg, t) @ w
    return pred


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def evaluate_ridge(weights, subj_target):
    """Pick lambda on target's val, report r on target's test."""
    eeg_v, ecg_v, _, _ = segment(subj_target, "val")
    eeg_t, ecg_t, _, _ = segment(subj_target, "test")
    best_lam, best_r = None, -2.0
    for lam, w in weights.items():
        r = pearson(ridge_predict(eeg_v, w), ecg_v)
        if r > best_r:
            best_lam, best_r = lam, r
    r_test = pearson(ridge_predict(eeg_t, weights[best_lam]), ecg_t)
    return {"r": r_test, "r_val": best_r, "lambda": best_lam}


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "grid.linewidth": 0.5})


def fig_templates(templates, latency_ms, n_beats, out):
    """Butterfly plot of each subject's BCG template with global field power."""
    _style()
    sids = list(templates)
    n = len(sids)
    cols = 4
    rows = int(np.ceil(n / cols))
    t_ms = (np.arange(-TEMPLATE_PRE, TEMPLATE_POST) / FS) * 1000
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.4 * rows),
                             sharex=True, squeeze=False)
    for ax, sid in zip(axes.flat, sids):
        T = templates[sid]
        ax.plot(t_ms, T.T, color="#555555", lw=0.3, alpha=0.35)
        gfp = T.std(axis=0)
        ax.plot(t_ms, gfp * (np.abs(T).max() / gfp.max()), color=C_WITHIN, lw=1.5,
                label="GFP (scaled)")
        ax.axvline(0, color="#000000", lw=0.6, ls="--")
        ax.axvline(latency_ms[sid], color=C_CROSS, lw=0.8, ls=":")
        ax.set_title(f"{sid}  (n={n_beats[sid]}, lat={latency_ms[sid]:.0f} ms)",
                     fontsize=8)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("time from R-peak (ms)")
    axes[0, 0].set_ylabel("EEG (robust units)")
    axes[0, 0].legend(loc="upper right", fontsize=7, frameon=False)
    fig.suptitle("Per-subject BCG templates (128 channels, R-locked average on train 70%)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_matrix(M, sids, title, cbar_label, out, cmap, vmin=None, vmax=None):
    """N x N heatmap with values printed in each cell."""
    _style()
    plt.rcParams["axes.grid"] = False
    fig, ax = plt.subplots(figsize=(0.55 * len(sids) + 1.5, 0.55 * len(sids) + 1.2))
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(sids)))
    ax.set_yticks(range(len(sids)))
    ax.set_xticklabels(sids, rotation=90, fontsize=7)
    ax.set_yticklabels(sids, fontsize=7)
    ax.set_xlabel("target subject (EEG evaluated)")
    ax.set_ylabel("source subject (template fitted)")
    lo = vmin if vmin is not None else np.nanmin(M)
    hi = vmax if vmax is not None else np.nanmax(M)
    diverging = lo < 0 < hi
    for i in range(len(sids)):
        for j in range(len(sids)):
            v = M[i, j]
            # Dark cells get white text: the extremes of a diverging map,
            # the top half of a sequential one.
            dark = (abs(v) > 0.5 * max(abs(lo), abs(hi))) if diverging \
                else (v > lo + 0.5 * (hi - lo))
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if dark else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label)
    ax.set_title(title, fontsize=9)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_summary(res, sids, out):
    """Within vs cross-subject F1 against EDA max |r|, with random baseline."""
    _style()
    x = np.array([res[s]["max_ecg_corr"] for s in sids])
    within = np.array([res[s]["template_within"]["f1"] for s in sids])
    cross = np.array([res[s]["template_cross_mean_f1"] for s in sids])
    rnd = np.array([res[s]["random_f1"] for s in sids])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.scatter(x, within, s=36, color=C_WITHIN, label="within-subject (own template)",
               zorder=3, edgecolor="white", linewidth=0.8)
    ax.scatter(x, cross, s=36, color=C_CROSS, marker="s",
               label="cross-subject (mean over other templates)", zorder=3,
               edgecolor="white", linewidth=0.8)
    ax.axhline(rnd.mean(), color=C_RANDOM, lw=1.2, ls="--",
               label=f"random periodic baseline (mean {rnd.mean():.2f})")
    for s, xi, yi in zip(sids, x, within):
        ax.annotate(s, (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("max single-channel |r(EEG, ECG)| from EDA (log)")
    ax.set_ylabel("R-peak F1 (±25 ms) on test 20%")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("Oracle matched filter: within vs cross-subject beat detection", fontsize=9)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description="BCG template oracle analysis")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--subjects", nargs="+", default=None,
                   help="Subject IDs; omit to run the whole cohort")
    p.add_argument("--output-dir", default="eda_output/bcg_oracle")
    p.add_argument("--eda-json", default="eda_output/json/cardiac_per_channel.json",
                   help="Day-1 per-subject max |r| (for the summary scatter)")
    p.add_argument("--skip-ridge", action="store_true")
    p.add_argument("--no-cross", action="store_true",
                   help="Skip the N x N transfer matrices (per-subject fits only; "
                        "used for the full-cohort atlas, where N^2 is too expensive)")
    p.add_argument("--sync-table", default=None,
                   help="sync_table.json: re-synchronise ECG to EEG; only reliable subjects are run")
    args = p.parse_args()
    sync = None
    if args.sync_table:
        with open(args.sync_table) as f:
            sync = json.load(f)
    os.makedirs(args.output_dir, exist_ok=True)
    fit_dir = os.path.join(args.output_dir, "fits")
    os.makedirs(fit_dir, exist_ok=True)

    eda = {}
    if os.path.exists(args.eda_json):
        with open(args.eda_json) as f:
            eda = {e["subject"]: e["max_ecg_corr"]
                   for e in json.load(f)["per_subject"]}

    sids = args.subjects or get_subject_list(args.data_dir)
    if sync is not None:
        sids = [s for s in sids if sync["subjects"][s]["reliable"]]
    subjects, templates, variances, ridge_w = {}, {}, {}, {}
    res = {s: {} for s in sids}

    print(f"Loading + fitting {len(sids)} subjects")
    for sid in tqdm(sids):
        fit_path = os.path.join(fit_dir, f"{sid}.npz")
        if args.no_cross and os.path.exists(fit_path):
            # Resume: a --no-cross run needs only the saved fit + its metrics
            saved = np.load(fit_path, allow_pickle=False)
            res[sid] = json.loads(str(saved["metrics_json"]))
            templates[sid], variances[sid] = saved["template"], saved["var"]
            continue
        subj = load_and_split(args.data_dir, sid, sync)
        if not args.no_cross:
            # The N x N transfer needs every subject's data resident (~240 MB
            # each); the atlas run must not accumulate it or it OOMs at ~30.
            subjects[sid] = subj
        eeg_tr, ecg_tr, rp_tr, _ = segment(subj, "train")
        T, var, n = build_template(eeg_tr, rp_tr)
        templates[sid], variances[sid] = T, var
        gfp = T.std(axis=0)
        res[sid]["n_train_beats"] = int(n)
        res[sid]["bcg_latency_ms"] = float((np.argmax(gfp) - TEMPLATE_PRE) / FS * 1000)
        res[sid]["bcg_gfp_peak"] = float(gfp.max())
        res[sid]["duration_s"] = round(subj["T"] / FS, 1)
        res[sid]["max_ecg_corr"] = eda.get(sid, float("nan"))
        res[sid]["random_f1"] = random_baseline(subj)
        # Within-subject evaluation (the diagonal) is always computed here, so
        # a --no-cross run still yields the per-subject numbers.
        res[sid]["template_within"] = evaluate_template(T, var, subj)
        if not args.skip_ridge:
            w_all = fit_ridge(eeg_tr, ecg_tr)
            res[sid]["ridge_within"] = evaluate_ridge(w_all, subj)
            if not args.no_cross:
                ridge_w[sid] = w_all
        # Persist the fitted function so later analyses (shared/specific
        # decomposition, N x N transfer on the full cohort) need not refit.
        fit = {"template": T.astype(np.float32), "var": var.astype(np.float32),
               "lags": RIDGE_LAGS, "bounds": np.array(subj["bounds"]), "T": subj["T"]}
        if not args.skip_ridge:
            lam = res[sid]["ridge_within"]["lambda"]
            fit["ridge_w"] = w_all[lam].reshape(128, len(RIDGE_LAGS)).astype(np.float32)
            fit["ridge_lambda"] = lam
            fit["ridge_w_all"] = np.stack([w_all[l] for l in RIDGE_LAMBDAS]).astype(np.float32)
            fit["ridge_lambdas"] = np.array(RIDGE_LAMBDAS)
        fit["metrics_json"] = json.dumps(res[sid])
        np.savez(fit_path, **fit)

    N = len(sids)
    F1 = np.full((N, N), np.nan)
    R = np.full((N, N), np.nan)
    for i, s in enumerate(sids):
        F1[i, i] = res[s]["template_within"]["f1"]
        if not args.skip_ridge:
            R[i, i] = res[s]["ridge_within"]["r"]

    if not args.no_cross:
        print("Evaluating template transfer (N x N)")
        for i, si in enumerate(tqdm(sids)):
            for j, sj in enumerate(sids):
                if i == j:
                    continue
                F1[i, j] = evaluate_template(templates[si], variances[si], subjects[sj])["f1"]
                if not args.skip_ridge:
                    R[i, j] = evaluate_ridge(ridge_w[si], subjects[sj])["r"]
        for j, sj in enumerate(sids):
            others = [F1[i, j] for i in range(N) if i != j]
            res[sj]["template_cross_mean_f1"] = float(np.mean(others))
            res[sj]["template_cross_max_f1"] = float(np.max(others))
            if not args.skip_ridge:
                res[sj]["ridge_cross_mean_r"] = float(np.nanmean([R[i, j] for i in range(N) if i != j]))

    flat = np.stack([templates[s].ravel() for s in sids])
    flat -= flat.mean(axis=1, keepdims=True)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    SIM = flat @ flat.T
    offdiag = ~np.eye(N, dtype=bool)

    out = {"subjects": sids, "tolerance_ms": 25, "template_window_ms": [-200, 600],
           "split": "temporal 70/10/20", "per_subject": res,
           "f1_matrix_source_x_target": F1.tolist(),
           "ridge_r_matrix_source_x_target": R.tolist(),
           "template_similarity": SIM.tolist(),
           "summary": {
               "within_f1_mean": float(np.mean(np.diag(F1))),
               "cross_f1_mean": float(np.nanmean(F1[offdiag])) if not args.no_cross else None,
               "random_f1_mean": float(np.mean([res[s]["random_f1"] for s in sids])),
               "template_similarity_offdiag_mean": float(SIM[offdiag].mean()),
               "within_ridge_r_mean": float(np.nanmean(np.diag(R))),
               "cross_ridge_r_mean": float(np.nanmean(R[offdiag])) if not args.no_cross else None,
           }}
    with open(os.path.join(args.output_dir, "bcg_oracle.json"), "w") as f:
        json.dump(out, f, indent=2)

    if N <= 24:   # butterfly grid is unreadable beyond a couple of dozen panels
        fig_templates(templates, {s: res[s]["bcg_latency_ms"] for s in sids},
                      {s: res[s]["n_train_beats"] for s in sids},
                      os.path.join(args.output_dir, "bcg_templates.png"))
    if not args.no_cross:
        fig_matrix(F1, sids, "R-peak F1 (±25 ms): template of row applied to column",
                   "F1", os.path.join(args.output_dir, "f1_matrix.png"), "viridis", 0, 1)
        fig_matrix(SIM, sids, "Template similarity (correlation of flattened templates)",
                   "r", os.path.join(args.output_dir, "template_similarity.png"), "RdBu_r", -1, 1)
        if not args.skip_ridge:
            fig_matrix(R, sids, "Ridge decoder Pearson r: weights of row applied to column",
                       "r", os.path.join(args.output_dir, "ridge_r_matrix.png"), "RdBu_r",
                       -np.nanmax(np.abs(R)), np.nanmax(np.abs(R)))
        fig_summary(res, sids, os.path.join(args.output_dir, "f1_within_vs_cross.png"))

    print("\n" + "=" * 78)
    print(f"{'subject':<8}{'max|r|':>8}{'beats':>7}{'lat ms':>8}{'F1 within':>11}"
          f"{'F1 cross':>10}{'F1 rand':>9}{'r within':>10}{'r cross':>9}")
    print("-" * 78)
    for s in sids:
        r = res[s]
        print(f"{s:<8}{r['max_ecg_corr']:>8.3f}{r['n_train_beats']:>7d}"
              f"{r['bcg_latency_ms']:>8.0f}{r['template_within']['f1']:>11.3f}"
              f"{r.get('template_cross_mean_f1', float('nan')):>10.3f}{r['random_f1']:>9.3f}"
              f"{r.get('ridge_within', {}).get('r', float('nan')):>10.3f}"
              f"{r.get('ridge_cross_mean_r', float('nan')):>9.3f}")
    print("-" * 78)
    for k, v in out["summary"].items():
        print(f"{k:<36}{'n/a' if v is None else f'{v:.4f}'}")
    print(f"\nSaved to {args.output_dir}/")


if __name__ == "__main__":
    main()
