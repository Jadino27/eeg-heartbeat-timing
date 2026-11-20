"""Subject-wise CV results (spec 2026-10-23 §4): arm A on included subjects, arm B on all subjects and on the same
included subjects, arm A on all subjects (fold{k}/Aall holds its excluded test subjects, added 2026-10-26: the missing cell of the
2x2), for CW-7 (cfg 3) and CW-7 + tracker (cfg 1), plus chance (cfg 0) and the other cfg as sensitivity.

Inputs: <root>/fold{k}/{A,B}/{cw7,trk}/peak_error.json, <root>/fold{k}/{A,B}/fit.json, data/cv5_folds.json.
Usage: python3 scripts/cv5_summary.py --root cluster_results/cv5
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIMARY = {"cw7": "3.0", "trk": "1.0"}
LABEL = "cv-test"


def arm_stats(P, sids, cfg):
    """% beats <= 50 ms (mean over subjects), median of subject medians, subjects <= 15 ms, per-subject medians."""
    rows = {s: P[f"{LABEL}|{s}|cfg{cfg}"] for s in sids}
    med = {s: r["median_abs_ms"] for s, r in rows.items()}
    return {"pct50": 100 * float(np.mean([r["frac_within_50ms"] for r in rows.values()])),
            "mom": float(np.median(list(med.values()))), "n15": int(sum(m <= 15 for m in med.values())),
            "n": len(sids), "med": med}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default=os.path.join(ROOT, "cluster_results/cv5"))
    p.add_argument("--folds", default=os.path.join(ROOT, "data/cv5_folds.json"))
    p.add_argument("--exclusion", default=os.path.join(ROOT, "data/exclusion.json"))
    p.add_argument("--fig", default=os.path.join(ROOT, "eda_output/cv5/cv5_risultati.png"))
    a = p.parse_args()
    F = json.load(open(a.folds))["folds"]
    res = {}
    for k, f in enumerate(F):
        for arm in ("A", "B", "Aall"):
            for v in ("cw7", "trk"):
                path = os.path.join(a.root, f"fold{k}", arm, v, "peak_error.json")
                if arm == "Aall" and not os.path.exists(path):
                    continue
                P = json.load(open(path))["by_subject"]
                if arm == "Aall":
                    # excluded test subjects only; the included ones are arm A's existing results (same models,
                    # conditions checked bit-identical), merged here
                    PA = json.load(open(os.path.join(a.root, f"fold{k}", "A", v, "peak_error.json")))["by_subject"]
                    assert not set(P) & set(PA), f"fold{k} {v}: overlapping subjects"
                    P = {**PA, **P}
                sets = {"A": {"included": f["test_A"]}, "B": {"all": f["test_all"], "included": f["test_A"]},
                        "Aall": {"all": f["test_all"]}}[arm]
                for name, sids in sets.items():
                    for cfg in ("0.0", "1.0", "2.0", "3.0"):
                        res.setdefault((arm[0], v, name, cfg), []).append(arm_stats(P, sids, cfg))
    out = {}
    print(f"{'arm':<4}{'model':<6}{'subjects':<10}{'cfg':<5}{'beats≤50ms (mean±SD over folds)':<34}{'pooled subj.':<14}{'≤15 ms'}")
    for (arm, v, name, cfg), L in sorted(res.items()):
        pct = [x["pct50"] for x in L]
        allmed = {s: m for x in L for s, m in x["med"].items()}
        pooled = {"pct50_mean": float(np.mean(pct)), "pct50_sd": float(np.std(pct, ddof=1)),
                  "per_fold_pct50": pct, "mom_all": float(np.median(list(allmed.values()))),
                  "n15": int(sum(m <= 15 for m in allmed.values())), "n": len(allmed), "per_subject_median_ms": allmed}
        out[f"{arm}|{v}|{name}|cfg{cfg}"] = pooled
        tag = "*" if cfg == PRIMARY[v] or cfg == "0.0" else " "
        print(f"{arm:<4}{v:<6}{name:<10}{cfg:<5}{pooled['pct50_mean']:5.1f} ± {pooled['pct50_sd']:4.1f} %{tag:<22}"
              f"{pooled['mom_all']:6.1f} ms    {pooled['n15']}/{pooled['n']}")
    fits = {f"fold{k}/{arm}": json.load(open(os.path.join(a.root, f"fold{k}", arm, "fit.json")))["tracker"]
            for k in range(len(F)) for arm in ("A", "B")}
    out["tracker_fits"] = {k: {"final": {x: v["final"][x] for x in ("s", "mu", "eps")}, "cv_gain_pp": v["cv_gain_pp"]}
                           for k, v in fits.items()}
    # paired A vs B on the same included subjects (per-subject fraction <= 50 ms) and included vs excluded (arm B)
    from scipy.stats import wilcoxon
    excluded = set(json.load(open(a.exclusion))["excluded"]) if os.path.exists(a.exclusion) else set()
    out["paired_A_vs_B"], out["included_vs_excluded_B"] = {}, {}
    for v in ("cw7", "trk"):
        cfg = PRIMARY[v]
        fa, fb, inc, exc = [], [], [], []
        for k, f in enumerate(F):
            PA = json.load(open(os.path.join(a.root, f"fold{k}", "A", v, "peak_error.json")))["by_subject"]
            PB = json.load(open(os.path.join(a.root, f"fold{k}", "B", v, "peak_error.json")))["by_subject"]
            for sid in f["test_A"]:
                fa.append(PA[f"{LABEL}|{sid}|cfg{cfg}"]["frac_within_50ms"])
                fb.append(PB[f"{LABEL}|{sid}|cfg{cfg}"]["frac_within_50ms"])
            for sid in f["test_all"]:
                (exc if sid in excluded else inc).append(PB[f"{LABEL}|{sid}|cfg{cfg}"]["frac_within_50ms"])
        d = 100 * (np.array(fb) - np.array(fa))
        out["paired_A_vs_B"][v] = {"mean_pp": float(d.mean()), "median_pp": float(np.median(d)),
                                   "B_better": int((d > 0).sum()), "n": int(d.size),
                                   "wilcoxon_p": float(wilcoxon(fb, fa).pvalue)}
        if not exc:
            continue
        out["included_vs_excluded_B"][v] = {"included_mean": 100 * float(np.mean(inc)), "n_included": len(inc),
                                            "excluded_mean": 100 * float(np.mean(exc)), "n_excluded": len(exc),
                                            "excluded_range": [100 * float(min(exc)), 100 * float(max(exc))]}
        print(f"{v}: B-A same subjects {d.mean():+.2f} pp (median {np.median(d):+.2f}, B better {(d > 0).sum()}/{d.size}, "
              f"Wilcoxon p {out['paired_A_vs_B'][v]['wilcoxon_p']:.3f}); included {100 * np.mean(inc):.1f} % vs excluded "
              f"{100 * np.mean(exc):.1f} %")
    if all(os.path.exists(os.path.join(a.root, f"fold{k}", "Aall", "trk", "peak_error.json")) for k in range(len(F))):
        # A vs B on the excluded subjects (arm A measured on them only from fold{k}/Aall)
        out["paired_A_vs_B_excluded"] = {}
        for v in ("cw7", "trk"):
            cfg, fa, fb = PRIMARY[v], [], []
            for k, f in enumerate(F):
                PA = json.load(open(os.path.join(a.root, f"fold{k}", "Aall", v, "peak_error.json")))["by_subject"]
                PB = json.load(open(os.path.join(a.root, f"fold{k}", "B", v, "peak_error.json")))["by_subject"]
                for sid in f["test_all"]:
                    if sid in excluded:
                        fa.append(PA[f"{LABEL}|{sid}|cfg{cfg}"]["frac_within_50ms"])
                        fb.append(PB[f"{LABEL}|{sid}|cfg{cfg}"]["frac_within_50ms"])
            d = 100 * (np.array(fb) - np.array(fa))
            out["paired_A_vs_B_excluded"][v] = {"A_mean": 100 * float(np.mean(fa)), "B_mean": 100 * float(np.mean(fb)),
                                                "mean_pp": float(d.mean()), "B_better": int((d > 0).sum()),
                                                "n": int(d.size), "wilcoxon_p": float(wilcoxon(fb, fa).pvalue)}
            print(f"{v}: excluded subjects A {np.mean(fa) * 100:.1f} % vs B {np.mean(fb) * 100:.1f} % "
                  f"(B-A {d.mean():+.2f} pp, B better {(d > 0).sum()}/{d.size}, Wilcoxon p "
                  f"{out['paired_A_vs_B_excluded'][v]['wilcoxon_p']:.3f})")
    json.dump(out, open(os.path.join(a.root, "cv5_summary.json"), "w"), indent=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = [("A", "cw7", "included"), ("B", "cw7", "included"), ("B", "cw7", "all"),
            ("A", "trk", "included"), ("B", "trk", "included"), ("B", "trk", "all")]
    names = ["CW-7\ncon esclusione", "CW-7\nsenza escl.\n(stessi sogg.)", "CW-7\nsenza escl.\n(tutti)",
             "CW-7 + insegu.\ncon esclusione", "CW-7 + insegu.\nsenza escl.\n(stessi sogg.)", "CW-7 + insegu.\nsenza escl.\n(tutti)"]
    for i, (arm, v, name) in enumerate(bars):
        r = out[f"{arm}|{v}|{name}|cfg{PRIMARY[v]}"]
        ax.bar(i, r["pct50_mean"], yerr=r["pct50_sd"], color="#0072B2" if v == "cw7" else "#009E73",
               alpha=1.0 if arm == "A" else 0.55, capsize=4)
        ax.text(i, r["pct50_mean"] + r["pct50_sd"] + 1, f"{r['pct50_mean']:.1f}%", ha="center", fontsize=9)
    ch = out[f"A|cw7|included|cfg0.0"]["pct50_mean"]
    ax.axhline(ch, color="#999999", ls="--", lw=1); ax.text(5.4, ch + 1, "caso", ha="right", fontsize=8, color="#777777")
    ax.set_xticks(range(len(bars)), names, fontsize=8)
    ax.set_ylabel("battiti con errore sul picco R ≤ 50 ms (%)\nmedia ± DS sui 5 gruppi")
    ax.set_title("Cross-validazione a 5 gruppi divisa per soggetto", loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    path = a.fig
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", path)


if __name__ == "__main__":
    main()
