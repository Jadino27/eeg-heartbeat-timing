"""Summary of the ensemble-condition follow-up (2026-11-04) for the thesis, recomputed from the per-fold files.

Pre-registration and result: EXPERIMENTS_CARDIOWAVE.md, "Ensemble condition for the generator". The generator of each
CV fold is guided by the mean of the five tracked estimates of the fold's inner CW-7 models instead of the single final
CW-7. Population: the 54 subjects with sufficient per-beat cardiac signal, each in its own CV test fold, guidance scale 1.

Inputs:
    cluster_results/ensemble_cond/fold{k}/peak_error.json   ensemble condition ("cv-test|<sid>|cfg1.0"; cfg0.0 = chance)
    cluster_results/cv5/fold{k}/B/trk/peak_error.json       main configuration (trained on all 69), same windows
    data/exclusion.json                                     the 54 included subjects
Statistic: plain mean over the 54 subjects of the per-subject fraction of beats within 50 ms, 95 % t-interval over
subjects, paired differences (Wilcoxon signed-rank, two-sided; ties = |diff| < 1e-9), median of subject medians.
Output: eda_output/json/ensemble_condition.json
Usage: python3 scripts/ensemble_condition_summary.py
"""
import json
import os

import numpy as np
from scipy.stats import t as tdist, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIE = 1e-9


def _per_subject(path, cfg):
    bs = json.load(open(path))["by_subject"]
    out = {}
    for key, v in bs.items():
        split, sid, c = key.split("|")
        if split == "cv-test" and sid != "all" and c == f"cfg{cfg}":
            out[sid] = v
    return out


def _ci(x):
    x = np.asarray(x, float)
    h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def main():
    inc = set(json.load(open(os.path.join(ROOT, "data/exclusion.json")))["included"])
    ens, main_b, chance = {}, {}, {}
    for k in range(5):
        ens.update(_per_subject(os.path.join(ROOT, f"cluster_results/ensemble_cond/fold{k}/peak_error.json"), "1.0"))
        chance.update(_per_subject(os.path.join(ROOT, f"cluster_results/ensemble_cond/fold{k}/peak_error.json"), "0.0"))
        main_b.update(_per_subject(os.path.join(ROOT, f"cluster_results/cv5/fold{k}/B/trk/peak_error.json"), "1.0"))
    sids = sorted(inc)
    assert all(s in ens and s in main_b for s in sids), "missing subjects"
    e = np.array([100 * ens[s]["frac_within_50ms"] for s in sids])
    b = np.array([100 * main_b[s]["frac_within_50ms"] for s in sids])
    c = np.array([100 * chance[s]["frac_within_50ms"] for s in sids])
    d = e - b
    nz = np.abs(d) > TIE
    out = {
        "n": len(sids),
        "ensemble": dict(zip(("mean", "lo", "hi"), _ci(e))),
        "main": dict(zip(("mean", "lo", "hi"), _ci(b))),
        "chance_mean": float(c.mean()),
        "diff": dict(zip(("mean", "lo", "hi"), _ci(d))),
        "better": int((d > TIE).sum()), "worse": int((d < -TIE).sum()), "ties": int((~nz).sum()),
        "wilcoxon_p": float(wilcoxon(d[nz]).pvalue),
        "ensemble_median_of_medians_ms": float(np.median([ens[s]["median_abs_ms"] for s in sids])),
        "main_median_of_medians_ms": float(np.median([main_b[s]["median_abs_ms"] for s in sids])),
    }
    path = os.path.join(ROOT, "eda_output/json/ensemble_condition.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
