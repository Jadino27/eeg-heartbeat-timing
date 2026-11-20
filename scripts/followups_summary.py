"""Summaries of the two audit follow-ups (spec docs/superpowers/specs/2026-10-30-followups-linear-tracker-and-vote69.md).

Experiment 1 (--exp linear): linear (+ tracker) through the CV, arm B, vs the stored CW-7 (+ tracker) of arm B.
    Inputs: <linear-root>/fold{k}/B/{lin,lintrk}/peak_error.json, <linear-root>/fold{k}/B/fit.json,
            <cv5-root>/fold{k}/B/{cw7,trk}/peak_error.json, data/cv5_folds.json, data/exclusion.json.
    Output: <linear-root>/summary.json.
Experiment 2 (--exp vote): the CW-7 vote on 69 / 54 included / 15 excluded subjects.
    Input: <vote-root>/results.json (scripts/cv5_vote69.py). Output: <vote-root>/summary.json.

Usage: python3 scripts/followups_summary.py --exp linear
       python3 scripts/followups_summary.py --exp vote
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL = "cv-test"
CFGS = ("0.0", "1.0", "2.0", "3.0")
# model name -> (root key, variant folder, primary cfg); chance = cfg 0 of the same variant
MODELS = {"lintrk": ("linear", "lintrk", "1.0"), "lin": ("linear", "lin", "3.0"),
          "trk": ("cv5", "trk", "1.0"), "cw7": ("cv5", "cw7", "3.0")}
PRIMARY_TAU = "20"


def ci95(vals):
    """Mean and 95 % t-interval over the finite values."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": float("nan"), "ci95": [float("nan")] * 2, "n": 0}
    m = float(v.mean())
    h = float(student_t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")
    return {"mean": m, "ci95": [m - h, m + h], "n": int(v.size)}


def paired(x, y):
    """Paired per-subject comparison of x vs y (in the units given): mean/median of x - y, counts, Wilcoxon p.

    Ties (x == y) are counted apart; the Wilcoxon signed-rank test uses scipy's default zero handling (as
    scripts/cv5_summary.py).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    d = x[ok] - y[ok]
    p = float(wilcoxon(x[ok], y[ok]).pvalue) if d.size > 1 and np.any(d != 0) else float("nan")
    return {"mean_diff": float(d.mean()) if d.size else float("nan"),
            "median_diff": float(np.median(d)) if d.size else float("nan"),
            "x_better": int((d > 0).sum()), "y_better": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "n": int(d.size), "wilcoxon_p": p}


# ----------------------------------------------------------------------------------------------- Experiment 1
def load_peak(root, k, variant):
    return json.load(open(os.path.join(root, f"fold{k}", "B", variant, "peak_error.json")))["by_subject"]


def fold_stats(per_fold):
    """per_fold: list of {sid: {"frac": .., "median_ms": ..}} → fold-mean ± SD, pooled subject stats."""
    pct = [100 * float(np.mean([r["frac"] for r in f.values()])) for f in per_fold if f]
    allm = {s: r["median_ms"] for f in per_fold for s, r in f.items()}
    return {"pct50_mean": float(np.mean(pct)), "pct50_sd": float(np.std(pct, ddof=1)) if len(pct) > 1 else float("nan"),
            "per_fold_pct50": pct, "mom_all": float(np.median(list(allm.values()))),
            "n15": int(sum(m <= 15 for m in allm.values())), "n": len(allm)}


def summarise_linear(roots, folds, excluded):
    """Experiment 1 summary dict (see module docstring)."""
    groups = {"all": lambda s: True, "included": lambda s: s not in excluded, "excluded": lambda s: s in excluded}
    per_subject = {}                                             # model|cfg -> sid -> fraction ≤ 50 ms
    out = {"models": {}, "paired": {}, "per_subject": {}, "tracker_fits": {}}
    for m, (rk, variant, _) in MODELS.items():
        for cfg in CFGS:
            pf = []
            for k, f in enumerate(folds):
                P = load_peak(roots[rk], k, variant)
                pf.append({s: {"frac": P[f"{LABEL}|{s}|cfg{cfg}"]["frac_within_50ms"],
                               "median_ms": P[f"{LABEL}|{s}|cfg{cfg}"]["median_abs_ms"]} for s in f["test_all"]})
            per_subject[f"{m}|cfg{cfg}"] = {s: r for f in pf for s, r in f.items()}
            for g, sel in groups.items():
                out["models"][f"{m}|{g}|cfg{cfg}"] = fold_stats([{s: r for s, r in f.items() if sel(s)} for f in pf])
    sids = sorted(per_subject["lintrk|cfg1.0"])
    comparisons = {"lintrk_vs_trk": ("lintrk|cfg1.0", "trk|cfg1.0"),       # primary
                   "lin_vs_cw7": ("lin|cfg3.0", "cw7|cfg3.0"),              # secondary, without tracker
                   "lintrk_vs_lin": ("lintrk|cfg1.0", "lin|cfg3.0")}        # tracker gain for the linear decoder
    for name, (a, b) in comparisons.items():
        for g, sel in groups.items():
            ss = [s for s in sids if sel(s)]
            r = paired([100 * per_subject[a][s]["frac"] for s in ss], [100 * per_subject[b][s]["frac"] for s in ss])
            out["paired"][f"{name}|{g}"] = dict(r, unit="pp", x=a, y=b)
    for s in sids:
        out["per_subject"][s] = {"excluded": s in excluded, **{
            k: {"pct50": 100 * per_subject[k][s]["frac"], "median_ms": per_subject[k][s]["median_ms"]}
            for k in ("lintrk|cfg1.0", "trk|cfg1.0", "lin|cfg3.0", "cw7|cfg3.0", "lintrk|cfg0.0")}}
    for k in range(len(folds)):
        fit = json.load(open(os.path.join(roots["linear"], f"fold{k}", "B", "fit.json")))["tracker"]
        cw = json.load(open(os.path.join(roots["cv5"], f"fold{k}", "B", "fit.json")))["tracker"]
        out["tracker_fits"][f"fold{k}"] = {
            "linear": {"final": {x: fit["final"][x] for x in ("s", "mu", "eps")}, "cv_gain_pp": fit["cv_gain_pp"],
                       "cv_gain_per_fold": fit["cv_gain_per_fold"], "go": fit["go"]},
            "cw7": {"final": {x: cw["final"][x] for x in ("s", "mu", "eps")}, "cv_gain_pp": cw["cv_gain_pp"]}}
    return out


# ----------------------------------------------------------------------------------------------- Experiment 2
def spurious_per_beat(r):
    """Spurious answers per interior true beat: spurious (fraction of answers) × answers / beats (0 if no answer)."""
    if not r["n_beats"]:
        return float("nan")
    return float(r["spurious"] * r["n_answers"] / r["n_beats"]) if r["n_answers"] else 0.0


def vote_rows(S, sids, tau):
    """Per-subject ensemble (rep 0, tau) and reference rows with the derived spurious-per-beat."""
    ens = {s: dict(S[s]["reps"][0][tau], spurious_per_beat=spurious_per_beat(S[s]["reps"][0][tau])) for s in sids}
    ref = {s: dict(S[s]["reference"], spurious_per_beat=spurious_per_beat(S[s]["reference"])) for s in sids}
    return ens, ref


def summarise_vote(res):
    """Experiment 2 summary dict (see module docstring)."""
    S = res["subjects"]
    inc, exc = res["params"]["included"], res["params"]["excluded"]
    groups = {"all": sorted(inc + exc), "included": sorted(inc), "excluded": sorted(exc)}
    metrics = {"coverage": 100, "acc50": 100, "median_ms": 1, "spurious": 100, "spurious_per_beat": 100}
    out = {"primary_tau_ms": int(PRIMARY_TAU), "min_votes": res["params"]["min_votes"], "groups": {}, "per_subject": {}}
    for g, sids in groups.items():
        out["groups"][g] = {"n": len(sids)}
        for tau in [str(t) for t in res["params"]["taus_ms"]]:
            ens, ref = vote_rows(S, sids, tau)
            blk = {"ensemble": {m: ci95([ens[s][m] * sc for s in sids]) for m, sc in metrics.items()},
                   "single": {m: ci95([ref[s][m] * sc for s in sids]) for m, sc in metrics.items()}}
            blk["ensemble"]["n_subjects_without_answers"] = int(sum(ens[s]["n_answered"] == 0 for s in sids))
            blk["ensemble"]["acc50_beat_pooled"] = 100 * float(
                sum(ens[s]["acc50"] * ens[s]["n_answered"] for s in sids if ens[s]["n_answered"])
                / max(sum(ens[s]["n_answered"] for s in sids), 1))
            blk["single"]["acc50_beat_pooled"] = 100 * float(
                sum(ref[s]["acc50"] * ref[s]["n_answered"] for s in sids if ref[s]["n_answered"])
                / max(sum(ref[s]["n_answered"] for s in sids), 1))
            blk["paired_acc50_ensemble_vs_single_pp"] = paired([100 * ens[s]["acc50"] for s in sids],
                                                               [100 * ref[s]["acc50"] for s in sids])
            blk["paired_coverage_ensemble_vs_single_pp"] = paired([100 * ens[s]["coverage"] for s in sids],
                                                                  [100 * ref[s]["coverage"] for s in sids])
            blk["paired_spurious_per_beat_ensemble_vs_single_pp"] = paired(
                [100 * ens[s]["spurious_per_beat"] for s in sids], [100 * ref[s]["spurious_per_beat"] for s in sids])
            out["groups"][g][f"tau{tau}"] = blk
    for s in groups["all"]:
        ens, ref = vote_rows(S, [s], PRIMARY_TAU)
        out["per_subject"][s] = {"excluded": s in exc, "fold": S[s]["fold"],
                                 f"ensemble_tau{PRIMARY_TAU}": ens[s], "single": ref[s]}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--exp", choices=["linear", "vote"], required=True)
    p.add_argument("--linear-root", default=os.path.join(ROOT, "cluster_results/cv5_linear"))
    p.add_argument("--cv5-root", default=os.path.join(ROOT, "cluster_results/cv5"))
    p.add_argument("--vote-root", default=os.path.join(ROOT, "cluster_results/cv5_vote69"))
    p.add_argument("--folds", default=os.path.join(ROOT, "data/cv5_folds.json"))
    p.add_argument("--exclusion", default=os.path.join(ROOT, "data/exclusion.json"))
    a = p.parse_args()
    if a.exp == "linear":
        folds = json.load(open(a.folds))["folds"]
        excluded = set(json.load(open(a.exclusion))["excluded"])
        out = summarise_linear({"linear": a.linear_root, "cv5": a.cv5_root}, folds, excluded)
        path = os.path.join(a.linear_root, "summary.json")
        for g in ("all", "included", "excluded"):
            row = lambda m, c: out["models"][f"{m}|{g}|cfg{c}"]
            print(f"{g:<9} " + "  ".join(f"{m} cfg{c[0]} {row(m, c)['pct50_mean']:.1f}±{row(m, c)['pct50_sd']:.1f}% "
                                        f"({row(m, c)['mom_all']:.0f} ms, {row(m, c)['n15']}/{row(m, c)['n']})"
                                        for m, c in (("lintrk", "1.0"), ("trk", "1.0"), ("lin", "3.0"),
                                                     ("cw7", "3.0"), ("lintrk", "0.0"))))
        for k, r in out["paired"].items():
            print(f"{k:<26} mean {r['mean_diff']:+.2f} pp, median {r['median_diff']:+.2f}, x better {r['x_better']}/"
                  f"{r['n']}, ties {r['ties']}, Wilcoxon p {r['wilcoxon_p']:.3g}")
        for k, r in out["tracker_fits"].items():
            print(k, "linear", r["linear"]["final"], f"gain {r['linear']['cv_gain_pp']:+.1f} pp;",
                  "cw7", r["cw7"]["final"], f"gain {r['cw7']['cv_gain_pp']:+.1f} pp")
    else:
        out = summarise_vote(json.load(open(os.path.join(a.vote_root, "results.json"))))
        path = os.path.join(a.vote_root, "summary.json")
        for g, G in out["groups"].items():
            b = G[f"tau{PRIMARY_TAU}"]
            f = lambda d, m: f"{d[m]['mean']:.1f} [{d[m]['ci95'][0]:.1f}, {d[m]['ci95'][1]:.1f}]"
            print(f"{g} (n={G['n']}) tau {PRIMARY_TAU} ms: ensemble cov {f(b['ensemble'], 'coverage')} acc "
                  f"{f(b['ensemble'], 'acc50')} spur/beat {f(b['ensemble'], 'spurious_per_beat')} | single cov "
                  f"{f(b['single'], 'coverage')} acc {f(b['single'], 'acc50')} spur/beat "
                  f"{f(b['single'], 'spurious_per_beat')} | paired acc {b['paired_acc50_ensemble_vs_single_pp']}")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
