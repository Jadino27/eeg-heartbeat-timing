"""Failure analysis (post hoc, 12 val + 12 test subjects) with the case defined on the decoder estimate itself.

Why: the generator moves to App. C (2026-11-19), so a subject "fails" when the median R-peak error of the estimate
(argmax of ŷ of CW-7 in each beat interval, cluster_results/split_condition) exceeds 50 ms, instead of the median
error of the ECG generated from it. Everything else is unchanged: the per-subject covariates (field SNR, scalp-map
similarity, synchronization quality, periodicity of ŷ, ...) and the per-beat d′ are read from the original analysis
(scripts/failure_analysis.py, scripts/failure_beat_snr.py) and only the grouping and the correlations are recomputed,
with the same functions.

Usage: python3 scripts/failure_analysis_condition.py
Output: cluster_results/failure_analysis/failure_analysis_condition.json (same layout as failure_analysis.json, with
"beat_snr" summary added).
"""

import json
import os
import sys

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FA = "cluster_results/failure_analysis"
WORKS_MS = 50.0


def auc(pos, neg):
    """P(score of a 'works' subject > score of a 'fails' subject), as scripts/failure_analysis.py."""
    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))) if len(pos) and len(neg) else float("nan")


def main():
    fa = json.load(open(os.path.join(ROOT, FA, "failure_analysis.json")))
    bs = json.load(open(os.path.join(ROOT, FA, "beat_snr.json")))["beat_snr"]
    S = json.load(open(os.path.join(ROOT, "cluster_results/split_condition/split_condition_score.json")))["results"]
    rows = fa["rows"]
    for s, r in rows.items():
        for v in ("oracle", "pooled", "cw7"):
            c = S[f"{r['set']}|{v}"]["per_subject"][s]
            r[f"gen_err_{v}_ms"], r[f"gen_frac50_{v}"] = r[f"err_{v}_ms"], r[f"frac50_{v}"]
            r[f"err_{v}_ms"], r[f"frac50_{v}"] = c["median_abs_ms"], c["frac_within_50ms"]
        wo, wc = r["err_oracle_ms"] <= WORKS_MS, r["err_cw7_ms"] <= WORKS_MS
        r["case"] = {(True, True): "both", (True, False): "oracle_only",
                     (False, True): "shared_only", (False, False): "neither"}[(wo, wc)]
    sids = sorted(rows)
    err = np.array([rows[s]["err_cw7_ms"] for s in sids])
    works = err <= WORKS_MS
    rel = {}
    for v in ("cw7", "pooled"):
        idx = np.array([rows[s][f"cond_{v}"]["periodicity"] for s in sids])
        e_v = np.array([rows[s][f"err_{v}_ms"] for s in sids])
        rho, w = spearmanr(idx, e_v), e_v <= WORKS_MS
        rel[v] = {"spearman_rho": float(rho.statistic), "p": float(rho.pvalue), "auc_works_vs_fails": auc(idx[w], idx[~w]),
                  "role": "primary (declared)" if v == "cw7" else "exploratory"}
    covars = {}
    for name, get in {"field_snr": lambda r: r["field"]["field_snr"], "map_cos_template": lambda r: r["field"]["map_cos_template"],
                      "sync_dominance": lambda r: r["sync"]["dominance"], "sync_snr": lambda r: r["sync"]["snr"],
                      "ridge_r": lambda r: r["ridge_r"], "rel_alpha_post": lambda r: r["field"]["rel_alpha_post"],
                      "hr_bpm": lambda r: r["field"]["hr_bpm"], "sdnn_ms": lambda r: r["field"]["sdnn_ms"],
                      "clip_frac": lambda r: r["field"]["clip_frac"]}.items():
        vals = np.array([np.nan if get(rows[s]) is None else get(rows[s]) for s in sids], dtype=float)
        ok = np.isfinite(vals)
        rho = spearmanr(vals[ok], err[ok])
        covars[name] = {"spearman_rho_vs_cw7_err": float(rho.statistic), "p": float(rho.pvalue),
                        "auc_works_vs_fails": auc(vals[ok & works], vals[ok & ~works]),
                        "median_works": float(np.median(vals[ok & works])), "median_fails": float(np.median(vals[ok & ~works]))}
    d = np.array([bs[s] for s in sids])
    rho = spearmanr(d, err)
    beat = {"spearman_rho_vs_cw7_err": float(rho.statistic), "p": float(rho.pvalue), "auc_works_vs_fails": auc(d[works], d[~works]),
            "median_works": float(np.median(d[works])), "median_fails": float(np.median(d[~works]))}
    gw = [rows[s]["group"] for s in sids if works[sids.index(s)]]
    gf = [rows[s]["group"] for s in sids if not works[sids.index(s)]]
    groups = {"works": {g: gw.count(g) for g in set(gw)}, "fails": {g: gf.count(g) for g in set(gf)}}
    groups_p = fisher_exact([[groups["fails"].get("depressed", 0), groups["fails"].get("control", 0)],
                             [groups["works"].get("depressed", 0), groups["works"].get("control", 0)]])[1]
    changed = sorted(s for s in sids if (rows[s]["gen_err_cw7_ms"] <= WORKS_MS) != (rows[s]["err_cw7_ms"] <= WORKS_MS))
    summary = {"n": len(sids), "case_on": "estimate itself (no generator)", "changed_vs_generated": changed,
               "cases": {c: sorted(s for s in sids if rows[s]["case"] == c) for c in ("both", "oracle_only", "shared_only", "neither")},
               "reliability_index": rel, "covariates": covars, "beat_snr": beat, "groups": groups,
               "groups_fisher_p": float(groups_p)}
    out = {**fa, "rows": rows, "summary": summary, "method": __doc__}
    json.dump(out, open(os.path.join(ROOT, FA, "failure_analysis_condition.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
