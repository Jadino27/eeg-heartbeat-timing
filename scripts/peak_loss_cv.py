"""CW-7 improvement 1: aggregate the λ × fold cross-validation and choose λ (rule fixed in the spec).

Reads checkpoints/cw7_peak/l{λ}_f{k}/heldout.json (src.main_mixture_decoder with --K 4 --fold k --peak-weight λ
--select-by peak). CV score of λ = mean over the 5 folds of the held-out fold's ŷ peak score (mean over its
subjects of the fraction of interior beats with |argmax(ŷ) error| <= 50 ms).
Choice: best score; every λ within 0.5 percentage points of it is tied → the smallest λ wins.

Exit status: 0 = λ* > 0 chosen; 2 = λ* = 0 (the peak loss does not help: stop, no final run);
1 = incomplete or inconsistent results (no choice).

Usage (cluster, from progetti/): python3 scripts/peak_loss_cv.py --out eda_output/cw7_peak/cv.json
"""

import argparse
import json
import os
import sys

import numpy as np

LAMBDAS = (0.0, 0.1, 0.3, 1.0)
FOLDS = (0, 1, 2, 3, 4)
TIE = 0.005
K = 4


def run_dir(lam, fold, root="checkpoints/cw7_peak"):
    """Checkpoint directory of one CV run."""
    return f"{root}/l{lam:g}_f{fold}"


def load(lam, fold, root):
    """heldout.json of one run, checked against the expected configuration (None if missing)."""
    path = os.path.join(run_dir(lam, fold, root), "heldout.json")
    if not os.path.exists(path):
        return None
    r = json.load(open(path))
    expect = {"K": K, "fold": fold, "peak_weight": lam, "select_by": "peak", "spectral_weight": 0.0}
    bad = {k: (r.get(k), v) for k, v in expect.items() if r.get(k) != v}
    if bad:
        raise ValueError(f"{path}: unexpected configuration {bad}")
    return r


def choose(scores, tie=TIE):
    """Smallest λ among those within `tie` of the best mean score."""
    best = max(scores.values())
    return min(lam for lam, s in scores.items() if s >= best - tie)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default="checkpoints/cw7_peak")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    table, missing = {}, []
    for lam in LAMBDAS:
        for f in FOLDS:
            r = load(lam, f, args.root)
            if r is None:
                missing.append((lam, f))
            else:
                table.setdefault(lam, {})[f] = r
    out = {"lambdas": LAMBDAS, "missing": missing, "per_lambda": {}}
    for lam, runs in table.items():
        pk = [runs[f]["heldout_peak50_mean"] for f in sorted(runs)]
        cr = [runs[f]["heldout_mean"] for f in sorted(runs)]
        out["per_lambda"][f"{lam:g}"] = {
            "cv_peak50": float(np.mean(pk)), "per_fold_peak50": pk, "cv_corr": float(np.mean(cr)),
            "per_fold_corr": cr, "tau": [runs[f]["tau"] for f in sorted(runs)],
            "best_sel_score": [runs[f]["best_sel_score"] for f in sorted(runs)]}
        print(f"λ={lam:<4g} held-out ŷ beats ≤50 ms {100 * np.mean(pk):5.1f} %  (folds "
              + " ".join(f"{100 * x:4.1f}" for x in pk) + f")   corr {np.mean(cr):.3f}")
    status = 1
    if missing:
        out["choice"] = None
        print("incomplete, missing:", missing)
    else:
        lam = choose({l: v["cv_peak50"] for l, v in ((float(k), v) for k, v in out["per_lambda"].items())})
        out["choice"] = lam
        status = 0 if lam > 0 else 2
        print(f"CHOICE λ* = {lam:g}" + ("" if lam > 0 else "  → NO-GO (the peak loss does not help)"))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    sys.exit(status)


if __name__ == "__main__":
    main()
