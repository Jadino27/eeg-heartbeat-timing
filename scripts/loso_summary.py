"""Activity 2 summary: per τ, mean over subjects per repetition → mean and 95 % CI over the 10 repetitions (t, 9 dof;
this interval only reflects the random grouping into 5 models) and, in `over_subjects`, the 95 % CI over the 54
subjects of their mean over repetitions (uncertainty over the population, the one to quote as main CI);
reference (single decoder on all 53, no vote); Italian figure coverage vs accuracy.

Usage: python3 scripts/loso_summary.py --results cluster_results/loso/results.json
"""

import argparse
import json
import os

import numpy as np
from scipy.stats import t as student_t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ("coverage", "acc50", "median_ms", "spurious")
# besides the per-subject mean (spec), the beat-pooled accuracy and the answered-beat counts are reported, so that
# small-τ points where some subjects have only a handful of answered beats are not over-read
PCT = {"coverage", "acc50", "spurious"}


def _ci(vals):
    """Mean and 95 % t-interval of the finite values (NaN-safe; NaN if none)."""
    v = np.asarray(vals, dtype=float)
    f = v[np.isfinite(v)]
    if f.size == 0:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "per_rep": v.tolist(), "n": 0}
    m = float(f.mean())
    h = float(student_t.ppf(0.975, f.size - 1) * f.std(ddof=1) / np.sqrt(f.size)) if f.size > 1 else 0.0
    return {"mean": m, "ci95": [m - h, m + h], "per_rep": v.tolist(), "n": int(f.size)}


def _subject_ci(S, sids, tau, m, scale):
    """95 % t-interval over SUBJECTS of each subject's mean over repetitions (uncertainty over the population),
    as opposed to the interval over repetitions, which only reflects the random grouping."""
    per_subj = []
    for s in sids:
        v = np.array([S[s]["reps"][r][tau][m] for r in range(len(S[s]["reps"]))], dtype=float)
        per_subj.append(np.nanmean(v) * scale if np.isfinite(v).any() else np.nan)
    out = _ci(per_subj)
    out.pop("per_rep")
    return out


def summarise(res):
    S = res["subjects"]
    sids = sorted(S)
    n_reps = len(S[sids[0]]["reps"])
    out = {"tau": {}, "reference": {}}
    for tau in [str(x) for x in res["params"]["taus_ms"]]:
        out["tau"][tau] = {}
        for m in METRICS:
            per_rep = []
            for r in range(n_reps):
                v = np.array([S[s]["reps"][r][tau][m] for s in sids], dtype=float)
                per_rep.append(np.nanmean(v) * (100 if m in PCT else 1) if np.isfinite(v).any() else np.nan)
            out["tau"][tau][m] = _ci(per_rep)
            out["tau"][tau][m]["over_subjects"] = _subject_ci(S, sids, tau, m, 100 if m in PCT else 1)
        pooled, n_ans, n_sub = [], [], []
        for r in range(n_reps):
            na = np.array([S[s]["reps"][r][tau]["n_answered"] for s in sids], dtype=float)
            acc = np.array([S[s]["reps"][r][tau]["acc50"] for s in sids], dtype=float)
            ok = na > 0
            pooled.append(100 * float(np.sum(acc[ok] * na[ok]) / max(na[ok].sum(), 1)))
            n_ans.append(float(na.sum()))
            n_sub.append(float(ok.sum()))
        out["tau"][tau]["acc50_beat_pooled"] = _ci(pooled)
        out["tau"][tau]["n_answered_total"] = _ci(n_ans)
        out["tau"][tau]["n_subjects_with_answers"] = _ci(n_sub)
    from scipy.stats import wilcoxon
    out["paired_vs_reference"] = {}
    for tau in [str(x) for x in res["params"]["taus_ms"]]:
        de, dc = [], []
        for s in sids:
            ae = np.array([S[s]["reps"][r][tau]["acc50"] for r in range(n_reps)], dtype=float)
            ar = S[s]["reference"]["acc50"]
            if np.isfinite(ae).any() and np.isfinite(ar):
                de.append(100 * (np.nanmean(ae) - ar))
                dc.append(100 * (np.mean([S[s]["reps"][r][tau]["coverage"] for r in range(n_reps)]) - S[s]["reference"]["coverage"]))
        de, dc = np.array(de), np.array(dc)
        out["paired_vs_reference"][tau] = {
            "acc50_diff_mean_pp": float(de.mean()), "acc50_diff_median_pp": float(np.median(de)),
            "ensemble_better": int((de > 0).sum()), "n": int(de.size),
            "wilcoxon_p": float(wilcoxon(de).pvalue) if de.size > 1 and np.any(de != 0) else float("nan"),
            "coverage_diff_mean_pp": float(dc.mean())}
    for m in METRICS + ("argmax_acc50",):
        v = np.nanmean([S[s]["reference"][m] for s in sids])
        out["reference"][m] = float(v * (100 if m in PCT or m == "argmax_acc50" else 1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default=os.path.join(ROOT, "cluster_results/loso/results.json"))
    p.add_argument("--fig", default=os.path.join(ROOT, "eda_output/loso/loso_voto.png"))
    p.add_argument("--title", default="Leave-One-Subject-Out, 54 soggetti × 10 ripetizioni")
    p.add_argument("--ensemble-label", default="ensemble di 5 modelli, voto ≥ 3/5")
    p.add_argument("--reference-label", default="un solo modello (53 soggetti), senza voto")
    a = p.parse_args()
    res = json.load(open(a.results))
    out = summarise(res)
    json.dump(out, open(os.path.join(os.path.dirname(a.results), "loso_summary.json"), "w"), indent=1)
    ref = out["reference"]
    for tau, q in out["paired_vs_reference"].items():
        print(f"paired vs reference, tau {tau}: acc50 {q['acc50_diff_mean_pp']:+.1f} pp (median {q['acc50_diff_median_pp']:+.1f}), "
              f"ensemble better in {q['ensemble_better']}/{q['n']}, Wilcoxon p {q['wilcoxon_p']:.1e}; coverage {q['coverage_diff_mean_pp']:+.1f} pp")
    print(f"reference (single decoder on 53, no vote): coverage {ref['coverage']:.1f} %, acc50 {ref['acc50']:.1f} %, "
          f"median {ref['median_ms']:.1f} ms, spurious {ref['spurious']:.1f} %  (argmax metric {ref['argmax_acc50']:.1f} %)")
    for tau, r in out["tau"].items():
        f = lambda k: f"{r[k]['mean']:.1f} [{r[k]['ci95'][0]:.1f}, {r[k]['ci95'][1]:.1f}]"
        print(f"tau {tau:>3} ms: coverage {f('coverage')} %, acc50 {f('acc50')} %, median {f('median_ms')} ms, "
              f"spurious {f('spurious')} %; beat-pooled acc50 {f('acc50_beat_pooled')} %, "
              f"answered beats {r['n_answered_total']['mean']:.0f}, subjects with answers {r['n_subjects_with_answers']['mean']:.1f}")
        g = lambda k: f"{r[k]['over_subjects']['mean']:.1f} [{r[k]['over_subjects']['ci95'][0]:.1f}, {r[k]['over_subjects']['ci95'][1]:.1f}]"
        print(f"          CI over subjects: coverage {g('coverage')} %, acc50 {g('acc50')} %")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    xs = [out["tau"][t]["coverage"]["mean"] for t in out["tau"]]
    ys = [out["tau"][t]["acc50"]["mean"] for t in out["tau"]]
    cs = lambda t, k: out["tau"][t][k]["over_subjects"]                       # main CI: over subjects (spec §8)
    yerr = np.array([[cs(t, "acc50")["mean"] - cs(t, "acc50")["ci95"][0],
                      cs(t, "acc50")["ci95"][1] - cs(t, "acc50")["mean"]] for t in out["tau"]]).T
    xerr = np.array([[cs(t, "coverage")["mean"] - cs(t, "coverage")["ci95"][0],
                      cs(t, "coverage")["ci95"][1] - cs(t, "coverage")["mean"]] for t in out["tau"]]).T
    ax.errorbar(xs, ys, xerr=xerr, yerr=yerr, fmt="-o", color="#009E73", capsize=3, label=a.ensemble_label)
    for t, x, y in zip(out["tau"], xs, ys):
        ax.annotate(f"τ = {t} ms", (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.scatter([ref["coverage"]], [ref["acc50"]], marker="s", s=70, color="#0072B2", zorder=4,
               label=a.reference_label)
    ax.set_xlabel("copertura: battiti veri con una risposta (%)")
    ax.set_ylabel("risposte entro 50 ms dal picco R (%)")
    ax.set_title(f"{a.title}\n(intervalli di confidenza al 95 % sui soggetti)", loc="left",
                 fontweight="bold", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    fig.savefig(a.fig, dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", a.fig)


if __name__ == "__main__":
    main()
