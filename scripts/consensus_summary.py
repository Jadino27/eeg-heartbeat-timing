"""Summary and pre-registered decision for CW-7 improvement 3 (multi-sample consensus), VALIDATION only.

Reads <root>/{cw7,pooled,oracle}/{seed0..seed4,mean_N3,mean_N5,median_N3,median_N5}/peak_error.json
(from scripts/cluster/consensus.sh) and applies the rule in EXPERIMENTS_CARDIOWAVE.md:
  method = higher mean fraction of beats <= 50 ms at cfg 3 (N = 5); gap < 0.5 pp -> mean;
  adopted if fraction >= single-sample reference (mean over the 5 seeds) + 2 pp
  and subjects <= 15 ms >= those of the seed-42 run.

Usage: python3 scripts/consensus_summary.py --root cluster_results/consensus
"""

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = ("cw7", "pooled", "oracle")
SEEDS = [f"seed{k}" for k in range(5)]
CONSENSUS = ("mean_N3", "mean_N5", "median_N3", "median_N5")


def scores(path, subjects, cfg):
    """(mean % beats <= 50 ms, median of subject medians, n subjects <= 15 ms, per-subject medians)."""
    P = json.load(open(path))["by_subject"]
    rows = [P[f"unseen-val|{s}|cfg{cfg}"] for s in subjects]
    med = [r["median_abs_ms"] for r in rows]
    return {"pct50": round(100 * float(np.mean([r["frac_within_50ms"] for r in rows])), 2),
            "median_of_medians": float(np.median(med)), "n_floor": int(sum(m <= 15 for m in med)),
            "per_subject_median_ms": dict(zip(subjects, med))}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default=os.path.join(ROOT, "cluster_results/consensus"))
    args = p.parse_args()
    subjects = json.load(open(os.path.join(ROOT, "data/split_sync.json")))["val"]
    out = {}
    for v in VARIANTS:
        S = {r: {c: scores(os.path.join(args.root, v, r, "peak_error.json"), subjects, c) for c in ("0.0", "3.0")}
             for r in SEEDS + list(CONSENSUS)}
        single = [S[r]["3.0"]["pct50"] for r in SEEDS]
        out[v] = {"runs": S, "single_ref_pct50": round(float(np.mean(single)), 2),
                  "single_range_pct50": [min(single), max(single)]}
        print(f"\n[{v}] single sample (cfg 3): {np.mean(single):.1f} % (seeds {min(single):.1f}–{max(single):.1f}), "
              f"seed 42: {S['seed0']['3.0']['pct50']:.1f} % / {S['seed0']['3.0']['median_of_medians']:.1f} ms / "
              f"{S['seed0']['3.0']['n_floor']}/12 ≤15 ms; chance {S['seed0']['0.0']['pct50']:.1f} %")
        for r in CONSENSUS:
            a, z = S[r]["3.0"], S[r]["0.0"]
            print(f"   {r:<10} {a['pct50']:5.1f} %  {a['median_of_medians']:6.1f} ms  {a['n_floor']}/12 ≤15 ms"
                  f"   (cfg 0: {z['pct50']:.1f} %)")

    c = out["cw7"]
    mean5, med5 = c["runs"]["mean_N5"]["3.0"], c["runs"]["median_N5"]["3.0"]
    method = "median_N5" if med5["pct50"] - mean5["pct50"] >= 0.5 else "mean_N5"
    best = c["runs"][method]["3.0"]
    crit1 = best["pct50"] >= c["single_ref_pct50"] + 2
    crit2 = best["n_floor"] >= c["runs"]["seed0"]["3.0"]["n_floor"]
    decision = {"method": method, "pct50": best["pct50"], "single_ref_pct50": c["single_ref_pct50"],
                "crit1_plus_2pp": crit1, "n_floor": best["n_floor"], "crit2_floor": crit2, "adopted": crit1 and crit2}
    out["decision_cw7"] = decision
    print("\nDECISION (CW-7):", decision)
    path = os.path.join(args.root, "consensus_summary.json")
    json.dump(out, open(path, "w"), indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
