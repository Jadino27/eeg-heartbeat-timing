"""Why do some unseen subjects fail? Post-hoc analysis of the 24 validation + test subjects (no training, no choice).

The test set was opened once for the final evaluation; here it is only described, nothing is selected on it.

Per subject:
1. Case: R-peak median error (cfg 3, final evaluation) of oracle, pooled linear, CW-7; "works" = median <= 50 ms.
2. Residual misalignment: corr(ŷ(t + τ), ECG(t)) for τ in [-300, 300] ms over the evaluated last 30 % (pooled,
   CW-7, oracle ŷ): r at 0, best r and its lag; R-locked average of ŷ (±400 ms): latency of its maximum and its
   prominence ((max - median) / std over the window). Plus the reliability of the sync estimate (sync table).
3. Where: R-locked 10-40 Hz scalp field over the first 70 % of the re-synchronised EEG (GFP maximum within
   ±100 ms of R): latency and map; cosine similarity of the map with the training-subject template (mean of the
   45 unit-norm training maps).
4. How strong: field SNR (GFP peak / median GFP over ±1 s), sync-table snr / dominance, per-subject ridge r of
   the split, heart rate and SDNN, posterior relative alpha power (8-13 / 1-40 Hz, a-priori posterior scalp
   channels), clipped-sample fraction, group (depressed / control).
5. EEG-only reliability index (declared before computing it): periodicity of CW-7's ŷ = median over 10-s
   segments of the last 30 % of the maximum normalised autocorrelation at lags 0.33-1.5 s (40-180 bpm), after
   low-pass at 5 Hz (removes alpha). Evaluated by Spearman with CW-7's median error and the AUC works vs fails.
   The same index on the pooled ŷ is exploratory.

Usage (cluster, from progetti/): python3 scripts/failure_analysis.py --output-dir eda_output/failure_analysis
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import scipy.signal as sps
from scipy.stats import mannwhitneyu, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from bcg_function_atlas import load_chanlocs  # noqa: E402
from mixture_decoder_analysis import posterior_channels  # noqa: E402
from src.data.preprocess import load_group_labels  # noqa: E402

FS = 500
WORKS_MS = 50.0
LAG_MS = 300
COND = {"val": {"oracle": "../dati/processed_cardio_sync_yhat", "pooled": "../dati/processed_cardio_sync_pooled",
                "cw7": "../dati/processed_cardio_sync_cw7"},
        "test": {"oracle": "../dati/processed_cardio_sync_yhat", "pooled": "../dati/processed_cardio_sync_pooled_test",
                 "cw7": "../dati/processed_cardio_sync_cw7_test"}}
PEAK = "eda_output/final_test/{st}_{v}/peak_error.json"
LABEL = {"val": "unseen-val", "test": "unseen-test"}


def lag_corr(y, e, max_lag):
    """corr(y(t + τ), e(t)) for τ = -max_lag..max_lag samples (step 1)."""
    y = (y - y.mean()) / (y.std() + 1e-12)
    e = (e - e.mean()) / (e.std() + 1e-12)
    n = len(y)
    out = np.empty(2 * max_lag + 1)
    for i, tau in enumerate(range(-max_lag, max_lag + 1)):
        a, b = (y[tau:], e[:n - tau]) if tau >= 0 else (y[:n + tau], e[-tau:])
        out[i] = np.dot(a, b) / len(a)
    return out


def rlocked(x, rp, half):
    """Mean of x[..., r - half : r + half + 1] over R-peaks fully inside."""
    rp = rp[(rp - half >= 0) & (rp + half < x.shape[-1])]
    return np.mean([x[..., r - half:r + half + 1] for r in rp], axis=0), len(rp)


def periodicity(y, seg_s=10.0):
    """Median over segments of max normalised autocorrelation at 0.33-1.5 s lags, after 5-Hz low-pass."""
    y = sps.sosfiltfilt(sps.butter(4, 5.0, fs=FS, output="sos"), y)
    L, lo, hi = int(seg_s * FS), int(0.33 * FS), int(1.5 * FS)
    vals = []
    for a in range(0, len(y) - L + 1, L):
        s = y[a:a + L] - y[a:a + L].mean()
        ac = np.correlate(s, s, mode="full")[L - 1:]
        if ac[0] > 0:
            vals.append(float((ac[lo:hi + 1] / ac[0]).max()))
    return float(np.median(vals)) if vals else float("nan")


def condition_stats(path, sid):
    y = np.load(f"{path}/{sid}_eeg.npy", mmap_mode="r")[0].astype(np.float64)
    e = np.load(f"{path}/{sid}_ecg.npy").astype(np.float64)
    rp = np.load(f"{path}/{sid}_rpeaks.npy").astype(np.int64)
    n = min(len(y), len(e))
    y, e = y[:n], e[:n]
    max_lag = int(LAG_MS * FS / 1000)
    c = lag_corr(y, e, max_lag)
    i = int(np.argmax(c))
    avg, nb = rlocked(y, rp[rp < n], int(0.4 * FS))
    j = int(np.argmax(avg))
    return {"r0": float(c[max_lag]), "r_best": float(c[i]), "lag_best_ms": (i - max_lag) * 1000.0 / FS,
            "rlocked_peak_latency_ms": (j - int(0.4 * FS)) * 1000.0 / FS,
            "rlocked_prominence": float((avg[j] - np.median(avg)) / (avg.std() + 1e-12)),
            "periodicity": periodicity(y), "n_beats": nb}


def field_stats(args):
    """R-locked 10-40 Hz field over the first 70 % of the re-synchronised EEG, plus alpha / quality / HR."""
    data_dir, sid, post = args
    eeg = np.load(f"{data_dir}/{sid}_eeg.npy", mmap_mode="r")
    rp = np.load(f"{data_dir}/{sid}_rpeaks.npy").astype(np.int64)
    T = eeg.shape[1]
    end = int(0.7 * T)
    x = sps.sosfiltfilt(sps.butter(4, (10.0, 40.0), btype="band", fs=FS, output="sos"),
                        np.asarray(eeg[:, :end], dtype=np.float64), axis=1)
    avg, nb = rlocked(x, rp[rp < end], FS)                         # ±1 s
    gfp = avg.std(axis=0)
    c = FS
    k = c - int(0.1 * FS) + int(np.argmax(gfp[c - int(0.1 * FS):c + int(0.1 * FS) + 1]))
    m = avg[:, k]
    tail = np.asarray(eeg[:, int(0.7 * T):], dtype=np.float64)
    f, P = sps.welch(tail[post], fs=FS, nperseg=2 * FS, axis=1)
    rel_alpha = float(np.median(P[:, (f >= 8) & (f <= 13)].sum(1) / P[:, (f >= 1) & (f <= 40)].sum(1)))
    rr = np.diff(rp) / FS
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    return sid, {"field_latency_ms": (k - c) * 1000.0 / FS, "field_snr": float(gfp[k] / np.median(gfp)),
                 "map": (m / (np.linalg.norm(m) + 1e-12)).tolist(), "rel_alpha_post": rel_alpha,
                 "clip_frac": float(np.mean(np.abs(tail) >= 9.99)), "hr_bpm": float(60 / rr.mean()),
                 "sdnn_ms": float(rr.std() * 1000), "n_beats_field": nb}


def auc(pos, neg):
    """P(score of a 'works' subject > score of a 'fails' subject)."""
    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))) if len(pos) and len(neg) else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--wp2-dir", default="../dati/WP2")
    p.add_argument("--split", default="data/split_sync.json")
    p.add_argument("--sync-table", default="data/sync_table.json")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    split = json.load(open(a.split))
    sync = json.load(open(a.sync_table))["subjects"]
    groups = load_group_labels(a.wp2_dir)
    x_loc, y_loc, _ = load_chanlocs(f"{a.wp2_dir}/P010_raw.mat")
    post = posterior_channels(x_loc, y_loc)

    sids = {s: st for st in ("val", "test") for s in split[st]}
    with Pool(a.workers) as pool:
        fields = dict(pool.map(field_stats, [(a.data_dir, s, post) for s in split["train"] + list(sids)]))
    template = np.mean([fields[s]["map"] for s in split["train"]], axis=0)
    template /= np.linalg.norm(template)

    PE = {(st, v): json.load(open(PEAK.format(st=st, v=v)))["by_subject"]
          for st in ("val", "test") for v in ("oracle", "pooled", "cw7")}
    rows = {}
    for s, st in sids.items():
        r = {"set": st, "tier": split["tier"][s], "ridge_r": split["ridge_r"].get(s),
             "group": {1: "depressed", 0: "control"}.get(groups.get(s)), "sync": sync[s]}
        for v in ("oracle", "pooled", "cw7"):
            pe = PE[(st, v)][f"{LABEL[st]}|{s}|cfg3.0"]
            r[f"err_{v}_ms"] = pe["median_abs_ms"]
            r[f"frac50_{v}"] = pe["frac_within_50ms"]
            r[f"cond_{v}"] = condition_stats(COND[st][v], s)
        r["chance_ms"] = PE[(st, "cw7")][f"{LABEL[st]}|{s}|cfg0.0"]["median_abs_ms"]
        f = {k: v for k, v in fields[s].items() if k != "map"}
        f["map_cos_template"] = float(np.dot(fields[s]["map"], template))
        r["field"] = f
        wo, wc = r["err_oracle_ms"] <= WORKS_MS, r["err_cw7_ms"] <= WORKS_MS
        r["case"] = {(True, True): "both", (True, False): "oracle_only",
                     (False, True): "shared_only", (False, False): "neither"}[(wo, wc)]
        rows[s] = r
        print(f"{s} {st:<4} {r['case']:<11} err o/p/c {r['err_oracle_ms']:5.0f} {r['err_pooled_ms']:5.0f} "
              f"{r['err_cw7_ms']:5.0f}  cw7 r0 {r['cond_cw7']['r0']:+.2f} best {r['cond_cw7']['r_best']:+.2f}"
              f"@{r['cond_cw7']['lag_best_ms']:+5.0f}ms  pooled best@{r['cond_pooled']['lag_best_ms']:+5.0f}  "
              f"field snr {f['field_snr']:4.1f} cos {f['map_cos_template']:+.2f} lat {f['field_latency_ms']:+4.0f}  "
              f"per {r['cond_cw7']['periodicity']:.2f}  alpha {f['rel_alpha_post']:.2f}", flush=True)

    err = np.array([rows[s]["err_cw7_ms"] for s in rows])
    works = err <= WORKS_MS
    rel = {}
    for v in ("cw7", "pooled"):
        idx = np.array([rows[s][f"cond_{v}"]["periodicity"] for s in rows])
        e_v = np.array([rows[s][f"err_{v}_ms"] for s in rows])
        rho = spearmanr(idx, e_v)
        w = e_v <= WORKS_MS
        rel[v] = {"spearman_rho": float(rho.statistic), "p": float(rho.pvalue), "auc_works_vs_fails": auc(idx[w], idx[~w]),
                  "role": "primary (declared)" if v == "cw7" else "exploratory"}
    covars = {}
    for name, get in {"field_snr": lambda r: r["field"]["field_snr"], "map_cos_template": lambda r: r["field"]["map_cos_template"],
                      "sync_dominance": lambda r: r["sync"]["dominance"], "sync_snr": lambda r: r["sync"]["snr"],
                      "ridge_r": lambda r: r["ridge_r"], "rel_alpha_post": lambda r: r["field"]["rel_alpha_post"],
                      "hr_bpm": lambda r: r["field"]["hr_bpm"], "sdnn_ms": lambda r: r["field"]["sdnn_ms"],
                      "clip_frac": lambda r: r["field"]["clip_frac"]}.items():
        vals = np.array([np.nan if get(rows[s]) is None else get(rows[s]) for s in rows], dtype=float)
        ok = np.isfinite(vals)
        rho = spearmanr(vals[ok], err[ok])
        covars[name] = {"spearman_rho_vs_cw7_err": float(rho.statistic), "p": float(rho.pvalue),
                        "auc_works_vs_fails": auc(vals[ok & works], vals[ok & ~works]),
                        "median_works": float(np.median(vals[ok & works])), "median_fails": float(np.median(vals[ok & ~works]))}
    gw = [rows[s]["group"] for s in rows if rows[s]["err_cw7_ms"] <= WORKS_MS]
    gf = [rows[s]["group"] for s in rows if rows[s]["err_cw7_ms"] > WORKS_MS]
    summary = {"n": len(rows), "cases": {c: sorted(s for s in rows if rows[s]["case"] == c)
                                          for c in ("both", "oracle_only", "shared_only", "neither")},
               "reliability_index": rel, "covariates": covars,
               "groups": {"works": {g: gw.count(g) for g in set(gw)}, "fails": {g: gf.count(g) for g in set(gf)}}}
    print(json.dumps({k: v for k, v in summary.items()}, indent=1))
    json.dump({"rows": rows, "summary": summary, "template_map": template.tolist(),
               "subject_maps": {s: fields[s]["map"] for s in rows}},
              open(os.path.join(a.output_dir, "failure_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
