"""
CW-5 stage-1 standalone evaluation (loads a SubjectEncoder checkpoint).

On the CW-4b evaluation windows (val, test, trainheld; last 30 % of each
recording), compares the condition yhat obtained by:
  oracle                ECG-calibrated s, k and whole-recording statistics (= CW-4b)
  encoder               SubjectEncoder from the context (EEG only)
  baseline_c            periodic direction + ECG-free sign + mean training kernel
  baseline_c_oraclesign the same direction with its sign fixed by the ECG
                        (diagnostic only: separates "encoder beats the periodic
                        direction" from "encoder beats its ECG-free sign rule")
  null                  random direction + mean training kernel
  abl_spatial           encoder s, kernel fitted WITH ECG on that z (first 60 %, lambda 60-70 %)
  abl_temporal          oracle s, kernel from the encoder's temporal head on the oracle z_ctx
Metrics per subject: lag-0 corr, best-lag corr (|lag| <= 100 ms) and lag, ratio
to oracle (None when the oracle lag-0 corr < 0.2), period of z_ctx vs the true
median RR inside that context. Context sweep for the EEG-only methods. Go
criteria (validation only; baseline_c_oraclesign is NOT part of them). JSON +
figures (300 DPI).

ECG on the evaluated subject is used only by the oracle, the abl_spatial
ablation and diagnostics (sign check of baseline C, true RR), never by the
EEG-only methods. The evaluation windows are untouched by model selection: the
training code selects the checkpoint on separate windows lying between the
context and 70 % of each recording.

Baseline C does not depend on the checkpoint and is cached per (subject,
context length) in --baseline-cache (.npz).

Usage (cluster):
    python3 -m src.evaluation.eval_subject_encoder --data-dir ../dati/processed_cardio \
        --split-file ../dati/cw5/split_tiered.json --eval-windows ../dati/cw5/eval_windows.json \
        --params-dir ../dati/cw5/oracle_params --checkpoint checkpoints/cw5_stage1/best_subject_encoder.pth \
        --output-dir evaluation_output/cw5_stage1
"""

import argparse
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.make_virtual_channel import best_lag_corr, fit_kernel
from src.data.preprocess import robust_scale
from src.data.subject_context_dataset import build_eval_item, load_recording
from src.evaluation.cw5_baselines import (REFINE_HALF_WIDTH_S, REFINE_STEP_SAMPLES, TAU_GRID_S, baseline_c_direction,
                                          mean_kernel, null_direction)
from src.models.subject_encoder import FS, MARGIN, SubjectEncoder, apply_condition

METHODS = ["oracle", "encoder", "baseline_c", "baseline_c_oraclesign", "null", "abl_spatial", "abl_temporal"]
INFORMATIVE_ORACLE_CORR = 0.2           # oracle lag-0 corr threshold for ratio_to_oracle and criterion c3
BASELINE_CACHE_VERSION = 3              # bump when baseline_c_direction changes (2: refined-period sign rule; 3: exact phase binning)


def lag0(y, e):
    """Pearson correlation at lag 0."""
    return float(np.corrcoef(y, e)[0, 1])


def best_lag(y, e, max_lag=MARGIN, step=2):
    """Largest signed correlation over lags |lag| <= max_lag samples.

    Parameters
    ----------
    y, e : ndarray, shape (L,)
        Prediction and reference.
    max_lag : int
        Maximum lag (samples); lag > 0 compares y(t) with e(t + lag).
    step : int
        Lag step (samples).

    Returns
    -------
    corr : float
        Maximum correlation (may be negative if y is anti-correlated at every lag).
    lag_ms : float
        Lag of that maximum (ms).
    """
    best, lag_best = -np.inf, 0
    for lag in range(-max_lag, max_lag + 1, step):
        a, b = (y[:len(y) - lag], e[lag:]) if lag >= 0 else (y[-lag:], e[:len(e) + lag])
        c = np.corrcoef(a, b)[0, 1]
        if c > best:
            best, lag_best = c, lag
    if not np.isfinite(best):
        return float("nan"), float("nan")
    return float(best), lag_best * 1000 / FS


def acf_period(z):
    """Period (s) of the autocorrelation peak in [0.4, 1.5) s."""
    z = z - z.mean()
    f = np.fft.rfft(z, 2 * len(z))
    acf = np.fft.irfft(f * np.conj(f))[:len(z)]
    lo, hi = int(0.4 * FS), int(1.5 * FS)
    return (lo + int(np.argmax(acf[lo:hi]))) / FS


def true_rr(rpeaks, end):
    """Median RR interval (s) of the R-peaks in [0, end), None if fewer than 2."""
    r = np.asarray(rpeaks)
    r = r[(r >= 0) & (r < end)]
    return float(np.median(np.diff(r))) / FS if len(r) >= 2 else None


def _baseline_constants():
    """Baseline-C constants that define a cache entry: [tau start, stop, step, refine half-width, refine step]."""
    return np.array([TAU_GRID_S[0], TAU_GRID_S[-1], TAU_GRID_S[1] - TAU_GRID_S[0],
                     REFINE_HALF_WIDTH_S, REFINE_STEP_SAMPLES], dtype=np.float64)


def cached_baseline_c(cache_dir, sid, L, x_ctx, data_dir=""):
    """Baseline-C direction for (sid, L), loaded from or saved to cache_dir.

    Parameters
    ----------
    cache_dir : str
        Cache directory (created if missing).
    sid : str
        Subject id.
    L : float
        Context length (s) requested.
    x_ctx : ndarray, shape (C, Lc)
        Context EEG (Lc may be capped at 0.7 T).
    data_dir : str
        Data directory the context was read from (stored as an absolute path;
        a different data_dir or different baseline constants is a cache miss).

    Returns
    -------
    u_c : ndarray, shape (C,)
    tau_c : float
        Grid period picked (s).
    period_refined : float
        Refined folding period of the sign rule (s).
    from_cache : bool
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{sid}_ctx{float(L):g}.npz")
    data_dir = os.path.abspath(data_dir) if data_dir else ""
    consts = _baseline_constants()
    if os.path.exists(path):
        c = np.load(path)
        if ("data_dir" in c.files and "constants" in c.files
                and int(c["version"]) == BASELINE_CACHE_VERSION and int(c["ctx_samples"]) == x_ctx.shape[1]
                and len(c["u"]) == x_ctx.shape[0] and str(c["data_dir"]) == data_dir
                and c["constants"].shape == consts.shape and np.allclose(c["constants"], consts, rtol=0, atol=1e-12)):
            return c["u"], float(c["tau"]), float(c["period_refined"]), True
    u_c, tau_c, curve, period_refined = baseline_c_direction(x_ctx)
    np.savez(path, u=u_c, tau=tau_c, period_refined=period_refined, curve=curve,
             ctx_samples=x_ctx.shape[1], version=BASELINE_CACHE_VERSION,
             data_dir=data_dir, constants=consts)
    return u_c, tau_c, period_refined, False


def condition(s, k, item, stats=None):
    """numpy s (C,), k (51,) -> yhat (W, WIN) with apply_condition (float64)."""
    return apply_condition(torch.tensor(s, dtype=torch.float64)[None], torch.tensor(k, dtype=torch.float64)[None],
                           torch.tensor(item["win"], dtype=torch.float64)[None],
                           None if stats else torch.tensor(item["ctx"], dtype=torch.float64)[None],
                           valid=torch.tensor(item["valid"])[None], stats=stats)[0].numpy()


def evaluate(args):
    """Per-subject metrics for every set in args.sets (see module docstring)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.load(open(args.split_file))
    windows = json.load(open(args.eval_windows))
    k_bar = mean_kernel(args.params_dir, split["train"])
    model = SubjectEncoder().to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    tiers = split.get("tier", {})
    mc = str(args.main_context)
    res = {}
    for set_name in args.sets:
        res[set_name] = {}
        for sid, starts in windows[set_name].items():
            rec = load_recording(args.data_dir, sid, mmap=True)
            P = np.load(os.path.join(args.params_dir, f"{sid}.npz"))
            ora_stats = tuple(torch.tensor([float(P[x])], dtype=torch.float64) for x in ("z_med", "z_iqr", "y_med", "y_iqr"))
            n_fit = int(0.7 * rec["T"])
            eeg_fit = np.asarray(rec["eeg"][:, :n_fit], dtype=np.float64)      # diagnostics / ablation only
            ecg_fit = np.asarray(rec["ecg"][:n_fit], dtype=np.float64)
            entry = {"tier": tiers.get(sid, "?"), "true_rr_s": true_rr(rec["rpeaks"], n_fit), "context": {}}
            # Context sweep only where it is affordable/informative: baseline C costs ~25 s
            # per subject for a 60 s context (101 eigenproblems), ~5x for 300 s (cached)
            if set_name in args.sweep_sets:
                ctx_list = sorted(set(args.context_secs) | {args.main_context})
            else:
                ctx_list = [args.main_context]
            for L in ctx_list:
                item = build_eval_item(rec, starts, context_sec=L)
                L_samples = item["ctx"].shape[1]
                ctx_t = torch.tensor(item["ctx"])[None].to(device)
                with torch.no_grad():
                    s_e, k_e = (t[0].double().cpu().numpy() for t in model(ctx_t))
                    z_or_ctx = torch.tensor(P["s"], dtype=torch.float32)[None].to(device) @ ctx_t[0]
                    k_t = model.temporal(z_or_ctx).double().cpu().numpy()[0]
                u_c, tau_c, period_ref, _ = cached_baseline_c(args.baseline_cache, sid, L, item["ctx"], args.data_dir)
                # ECG used for reporting only: is the ECG-free sign the oracle's sign?
                z_c = np.clip(robust_scale(u_c @ eeg_fit), -10.0, 10.0)
                c_sign = best_lag_corr(z_c, ecg_fit)
                u_c_os = u_c if c_sign >= 0 else -u_c
                s_methods = {"encoder": (s_e, k_e), "baseline_c": (u_c, k_bar),
                             "baseline_c_oraclesign": (u_c_os, k_bar),
                             "null": (null_direction(sid), k_bar), "abl_temporal": (P["s"], k_t)}
                if L == args.main_context:
                    s_methods["oracle"] = (P["s"], P["w"])
                    z_full = np.clip(robust_scale(s_e @ eeg_fit), -10.0, 10.0)   # as the oracle, before fit_kernel
                    w_sp, _ = fit_kernel(z_full, ecg_fit, int(0.6 * rec["T"]), n_fit)
                    s_methods["abl_spatial"] = (s_e, w_sp)
                rr_ctx = true_rr(rec["rpeaks"], L_samples)
                per = {}
                if L == args.main_context and sid in args.trace_subjects:
                    entry["trace"] = {"ecg": item["ecg"][0].tolist()}
                for name in [m for m in METHODS if m in s_methods]:
                    s, k = s_methods[name]
                    y = condition(s, k, item, stats=ora_stats if name == "oracle" else None)
                    if "trace" in entry and L == args.main_context:
                        entry["trace"][name] = y[0].astype(np.float32).tolist()
                    r0 = [lag0(y[i], item["ecg"][i]) for i in range(len(starts))]
                    bl = [best_lag(y[i], item["ecg"][i]) for i in range(len(starts))]
                    z_ctx = np.asarray(s, dtype=np.float64) @ item["ctx"].astype(np.float64)
                    period = acf_period(z_ctx)
                    per[name] = {"lag0": float(np.mean(r0)), "best_lag": float(np.mean([b[0] for b in bl])),
                                 "best_lag_ms_median": float(np.median([b[1] for b in bl])),
                                 "period_s": period,
                                 "period_ok": None if rr_ctx is None else bool(abs(period - rr_ctx) / rr_ctx < 0.05)}
                per["baseline_c"].update({"period_picked_s": tau_c, "period_refined_s": period_ref,
                                          "sign_agrees_with_ecg": bool(c_sign > 0),
                                          "sign_check_bestlag_corr": float(c_sign)})
                per["true_rr_ctx_s"] = rr_ctx
                entry["context"][str(L)] = per
            main = entry["context"][mc]
            ora = main["oracle"]["lag0"]
            for name in METHODS:
                main[name]["ratio_to_oracle"] = (main[name]["lag0"] / ora
                                                 if ora >= INFORMATIVE_ORACLE_CORR else None)
            res[set_name][sid] = entry
            print(f"{set_name} {sid} " + "  ".join(f"{m}={main[m]['lag0']:+.3f}" for m in METHODS)
                  + f"  bc_sign_ok={main['baseline_c']['sign_agrees_with_ecg']}", flush=True)
    return res


def summarise(res, main_context):
    """Aggregate metrics and the GO decision.

    Parameters
    ----------
    res : dict
        ``res[set][sid]["context"][str(L)][method][key]`` as produced by `evaluate`
        (each context dict also holds the non-method key ``true_rr_ctx_s``).
    main_context : float
        Main context length (s); its key is ``str(main_context)``.

    Returns
    -------
    dict
        Per-set means (overall, by tier, context sweep) and, if a "val" set is
        present, ``go_criteria`` (c1: encoder mean >= 0.5 x oracle mean; c2:
        encoder > baseline_c; c3: median encoder/oracle ratio >= 0.5 among
        subjects with oracle lag-0 corr >= 0.2).
    """
    def mean(set_name, method, key="lag0", subset=None, ctx=main_context):
        vals = []
        for sid, e in res[set_name].items():
            per = e["context"].get(str(ctx), {})
            if method in per and (subset is None or subset(sid, e)):
                v = per[method].get(key)
                if v is not None:
                    vals.append(v)
        return float(np.mean(vals)) if vals else None

    summary = {}
    sweep_methods = ("encoder", "baseline_c", "baseline_c_oraclesign", "null")
    for set_name in res:
        summary[set_name] = {m: mean(set_name, m) for m in METHODS}
        summary[set_name]["by_tier"] = {
            t: {m: mean(set_name, m, subset=lambda sid, e, t=t: e["tier"] == t) for m in METHODS}
            for t in ("top", "strong", "mid", "null")}
        ctxs = sorted({c for e in res[set_name].values() for c in e["context"]}, key=float)
        summary[set_name]["context_sweep"] = {
            c: {m: mean(set_name, m, ctx=c) for m in sweep_methods} for c in ctxs}
        signs = [e["context"][str(main_context)]["baseline_c"].get("sign_agrees_with_ecg")
                 for e in res[set_name].values()]
        signs = [x for x in signs if x is not None]
        summary[set_name]["baseline_c_sign_agreement"] = float(np.mean(signs)) if signs else None
    val = res.get("val", {})
    if val:
        mc = str(main_context)
        informative = [e for e in val.values()
                       if e["context"][mc]["oracle"]["lag0"] >= INFORMATIVE_ORACLE_CORR]
        ratios = [e["context"][mc]["encoder"].get("ratio_to_oracle") for e in informative]
        ratios = [r for r in ratios if r is not None]
        ratio_inf = float(np.median(ratios)) if ratios else None
        enc, ora, bc = summary["val"]["encoder"], summary["val"]["oracle"], summary["val"]["baseline_c"]
        c1 = enc is not None and ora is not None and enc >= 0.5 * ora
        c2 = enc is not None and bc is not None and enc > bc
        c3 = ratio_inf is not None and ratio_inf >= 0.5
        summary["go_criteria"] = {
            "encoder_mean": enc, "oracle_mean": ora, "baseline_c_mean": bc,
            "baseline_c_oraclesign_mean": summary["val"]["baseline_c_oraclesign"],   # reported, not a criterion
            "c1_mean_ge_half_oracle": bool(c1),
            "c2_above_baseline_c": bool(c2),
            "c3_informative_median_ratio": ratio_inf, "c3_pass": bool(c3),
            "n_informative": len(informative),
            "GO": bool(c1 and c2 and c3)}
    return summary


def figures(res, out_dir, main_context):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    mc = str(main_context)
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    scatter_methods = (("encoder", "#0072B2"), ("baseline_c", "#E69F00"), ("baseline_c_oraclesign", "#009E73"))
    all_vals = []
    for set_name, mark in (("val", "o"), ("test", "s")):
        if set_name not in res:
            continue
        o = [e["context"][mc]["oracle"]["lag0"] for e in res[set_name].values()]
        all_vals += o
        for m, c in scatter_methods:
            v = [e["context"][mc][m]["lag0"] for e in res[set_name].values()]
            all_vals += v
            ax.scatter(o, v, marker=mark, s=18, color=c, label=f"{m} ({set_name})", edgecolor="white", linewidth=0.4)
    if all_vals:
        finite = np.asarray(all_vals, dtype=float)
        finite = finite[np.isfinite(finite)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (-0.1, 0.7)
        pad = 0.05 * max(hi - lo, 0.1)
        lim = [lo - pad, hi + pad]
        ax.plot(lim, lim, color="black", lw=0.6, ls="--", label="y = x")
        ax.plot(lim, [x / 2 for x in lim], color="#999999", lw=0.6, ls=":", label="y = x/2")
        ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("oracle corr(ŷ, ECG)  (ECG-calibrated)"); ax.set_ylabel("EEG-only corr(ŷ, ECG)")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(os.path.join(out_dir, "encoder_vs_oracle.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, len(res), figsize=(4 * len(res), 3.2), squeeze=False)
    for ax, set_name in zip(axes[0], res):
        tiers = ("top", "strong", "mid", "null")
        x = np.arange(len(tiers))
        for j, m in enumerate(METHODS):
            vals = []
            for t in tiers:
                v = [e["context"][mc][m]["lag0"] for e in res[set_name].values() if e["tier"] == t and m in e["context"][mc]]
                vals.append(np.mean(v) if v else np.nan)
            bw = 0.84 / len(METHODS)
            ax.bar(x + (j - (len(METHODS) - 1) / 2) * bw, vals, bw, label=m)
        ax.set_xticks(x); ax.set_xticklabels(tiers); ax.set_title(set_name); ax.axhline(0, color="black", lw=0.5)
    axes[0, 0].set_ylabel("mean lag-0 corr(ŷ, ECG)"); axes[0, -1].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "methods_by_tier.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    for set_name in res:
        for sid, e in res[set_name].items():
            if "trace" not in e:
                continue
            tr = e["trace"]
            t = np.arange(len(tr["ecg"])) / FS
            rows = [("ECG", tr["ecg"], "#000000")] + [(m, tr[m], c) for m, c in
                    (("oracle", "#999999"), ("encoder", "#0072B2"), ("baseline_c", "#E69F00"),
                     ("baseline_c_oraclesign", "#009E73")) if m in tr]
            fig, axes = plt.subplots(len(rows), 1, figsize=(8, 1.3 * len(rows)), sharex=True)
            for ax, (lab, y, c) in zip(axes, rows):
                ax.plot(t, y, color=c, lw=0.7); ax.set_ylabel(lab, fontsize=8); ax.set_yticks([])
            axes[-1].set_xlabel("time (s)"); axes[0].set_title(f"{sid} ({set_name}) — first evaluation window", fontsize=9)
            fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"traces_{sid}.png"), dpi=300, bbox_inches="tight")
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="CW-5 stage-1 evaluation")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--eval-windows", required=True)
    p.add_argument("--params-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--sets", nargs="+", default=["val", "trainheld"],
                   help="the test set is evaluated in a separate run, only after the GO decision is final")
    p.add_argument("--context-secs", nargs="+", type=float, default=[30, 60, 120, 300])
    p.add_argument("--main-context", type=float, default=60)
    p.add_argument("--sweep-sets", nargs="+", default=["val", "test"],
                   help="sets on which the context-length sweep is run (others: main context only)")
    p.add_argument("--trace-subjects", nargs="+", default=["P047", "P073", "P099"])
    p.add_argument("--baseline-cache", default=None,
                   help="directory caching baseline C per (subject, context) (checkpoint-independent); "
                        "default <output-dir>/../cw5_baseline_cache")
    args = p.parse_args()
    if args.baseline_cache is None:
        args.baseline_cache = os.path.normpath(os.path.join(args.output_dir, "..", "cw5_baseline_cache"))
    os.makedirs(args.baseline_cache, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    res = evaluate(args)
    summary = summarise(res, args.main_context)
    with open(os.path.join(args.output_dir, "stage1_results.json"), "w") as f:
        json.dump({"per_subject": res, "summary": summary, "args": vars(args)}, f, indent=2)
    figures(res, args.output_dir, args.main_context)
    print(json.dumps(summary.get("go_criteria", {}), indent=2))
    for set_name in res:
        print(set_name, {m: (round(v, 3) if isinstance(v, float) else v) for m, v in summary[set_name].items() if m in METHODS},
              "baseline_c_sign_agreement:", summary[set_name]["baseline_c_sign_agreement"])


if __name__ == "__main__":
    main()
