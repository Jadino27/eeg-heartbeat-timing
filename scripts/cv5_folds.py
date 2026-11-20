"""5-fold subject-wise CV fold assignment (spec docs/superpowers/specs/2026-10-23-subject-wise-cv-design.md §3, §7).

Strata = (group depressed/control, included/excluded). Within each stratum the subjects are shuffled (fixed seed) and
dealt round-robin to the folds, continuing the deal across strata (excluded strata first, so that both the fold sizes
and the excluded counts per fold differ by at most one). For each
fold: test_all = the fold; test_A = its included subjects; heldout = ~heldout_frac of the included non-test subjects
(stratified by group, fixed seed) for early stopping and choices, identical in both arms; train_A = included non-test
minus heldout; train_B = all non-test minus heldout.

Usage (cluster, from progetti/; needs ../dati/WP2/Depressi_e_control.mat for the groups):
    python3 scripts/cv5_folds.py --out data/cv5_folds.json
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def make_folds(sids, groups, excluded, n_folds=5, heldout_frac=0.15, seed=2026):
    """Fold assignment.

    Parameters
    ----------
    sids : list of str
    groups : dict
        sid -> 0/1 (control/depressed).
    excluded : list of str
    n_folds : int
    heldout_frac : float
    seed : int

    Returns
    -------
    dict
        {"seed", "n_folds", "heldout_frac", "excluded", "folds": [{"test_all", "test_A", "heldout", "train_A",
        "train_B"}, ...]} with sorted subject lists.
    """
    rng = np.random.default_rng(seed)
    exc = set(excluded)
    fold_of, pos = {}, 0
    for is_exc in (True, False):  # excluded first: contiguous deal keeps excluded counts per fold within one
        for g in sorted({groups[s] for s in sids}):
            stratum = sorted(s for s in sids if groups[s] == g and (s in exc) == is_exc)
            for s in rng.permutation(stratum).tolist():
                fold_of[s] = pos % n_folds
                pos += 1
    folds = []
    for k in range(n_folds):
        test = sorted(s for s in sids if fold_of[s] == k)
        inc_nontest = sorted(s for s in sids if fold_of[s] != k and s not in exc)
        heldout = []
        for g in sorted({groups[s] for s in inc_nontest}):
            pool = sorted(s for s in inc_nontest if groups[s] == g)
            n = int(round(heldout_frac * len(pool)))
            heldout += rng.choice(pool, n, replace=False).tolist() if n else []
        heldout = sorted(heldout)
        ho = set(heldout)
        folds.append({"test_all": test, "test_A": sorted(s for s in test if s not in exc), "heldout": heldout,
                      "train_A": sorted(s for s in inc_nontest if s not in ho),
                      "train_B": sorted(s for s in sids if fold_of[s] != k and s not in ho)})
    return {"seed": seed, "n_folds": n_folds, "heldout_frac": heldout_frac, "excluded": sorted(excluded), "folds": folds}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", default="data/split_sync.json")
    p.add_argument("--exclusion", default="data/exclusion.json")
    p.add_argument("--wp2-dir", default="../dati/WP2")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from src.data.preprocess import load_group_labels
    split = json.load(open(a.split))
    sids = sorted(split["train"] + split["val"] + split["test"])
    groups = load_group_labels(a.wp2_dir)
    missing = [s for s in sids if s not in groups]
    assert not missing, f"no group label for {missing}"
    excluded = json.load(open(a.exclusion))["excluded"]
    out = make_folds(sids, {s: groups[s] for s in sids}, excluded, seed=a.seed)
    out["groups"] = {s: int(groups[s]) for s in sids}
    for k, f in enumerate(out["folds"]):
        assert len(f["train_A"]) >= 32, f"fold {k}: {len(f['train_A'])} train_A subjects < generator batch 32"
        print(f"fold {k}: test {len(f['test_all'])} (A {len(f['test_A'])}), heldout {len(f['heldout'])}, "
              f"train_A {len(f['train_A'])}, train_B {len(f['train_B'])}")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
