"""Follow-up (spec docs/superpowers/specs/2026-10-30-followups-linear-tracker-and-vote69.md, Experiment 2): the Activity 2b
CW-7 vote on all 69 CV subjects.

Identical code path as scripts/cv5_cw7_vote.py (imported, not copied): its WORK folder is redirected to a NEW folder.
- The 54 included subjects are re-scored from the stored ŷ of Activity 2b (../dati/cv5_vote/yhat, read-only, linked).
- ŷ is computed only for the 15 excluded subjects, with the inner + final arm-A CW-7 of the fold that holds them out.
- Reproduction check: the re-scored 54 must equal the stored Activity 2b results exactly (else exit 3, nothing saved).
- Optional --recheck-yhat: ŷ of the 54 recomputed into WORK/recheck/yhat and compared with the stored ŷ (max |diff|).

Usage (cluster, from progetti/, BLAS threads pinned to 1):
    python3 scripts/cv5_vote69.py --out-dir eda_output/cv5_vote69 --recheck-yhat
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import cv5_cw7_vote as V  # noqa: E402

OLD_WORK = "../dati/cv5_vote"
NEW_WORK = "../dati/cv5_vote69"
OLD_RESULTS = "eda_output/cv5_vote/results.json"


def excluded_folds(folds):
    """Copy of the folds with test_A replaced by the excluded test subjects (test_all minus test_A)."""
    return [dict(f, test_A=[s for s in f["test_all"] if s not in set(f["test_A"])]) for f in folds]


def link_stored_yhat(sids, old_dir, new_dir):
    """Symlink the stored ŷ of `sids` into new_dir (never copies or modifies the originals)."""
    os.makedirs(new_dir, exist_ok=True)
    for s in sids:
        src, dst = os.path.abspath(os.path.join(old_dir, f"{s}.npz")), os.path.join(new_dir, f"{s}.npz")
        assert os.path.exists(src), src
        if not os.path.lexists(dst):
            os.symlink(src, dst)


def compare_results(new, old):
    """Subjects whose result differs (exact equality of the JSON-serialised dicts; NaN compared as equal)."""
    norm = lambda d: json.dumps(d, sort_keys=True)
    return sorted(s for s in old if s not in new or norm(new[s]) != norm(old[s]))


def yhat_max_diff(dir_a, dir_b, sids):
    """Max |difference| per subject over all arrays of the ŷ npz files (fold, start, T must be equal)."""
    out = {}
    for s in sids:
        a, b = np.load(os.path.join(dir_a, f"{s}.npz")), np.load(os.path.join(dir_b, f"{s}.npz"))
        assert sorted(a.files) == sorted(b.files), s
        for k in ("fold", "start", "T"):
            assert int(a[k]) == int(b[k]), (s, k)
        out[s] = max(float(np.abs(a[n].astype(np.float64) - b[n].astype(np.float64)).max()) for n in V.NAMES)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folds", default="data/cv5_folds.json")
    p.add_argument("--exclusion", default="data/exclusion.json")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", default="eda_output/cv5_vote69")
    p.add_argument("--recheck-yhat", action="store_true")
    a = p.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = json.load(open(a.folds))["folds"]
    included = sorted(s for f in folds for s in f["test_A"])
    excluded = sorted(s for f in excluded_folds(folds) for s in f["test_A"])
    assert len(included) == 54 and len(excluded) == 15, (len(included), len(excluded))
    assert set(excluded) == set(json.load(open(a.exclusion))["excluded"]) & {s for f in folds for s in f["test_all"]}
    os.makedirs(a.out_dir, exist_ok=True)
    check = {}

    # 1. ŷ: stored for the 54 (linked), computed for the 15 (same function, redirected WORK)
    link_stored_yhat(included, os.path.join(OLD_WORK, "yhat"), os.path.join(NEW_WORK, "yhat"))
    V.WORK = NEW_WORK
    V.stage_yhat(excluded_folds(folds), device)
    if a.recheck_yhat:
        V.WORK = os.path.join(NEW_WORK, "recheck")
        V.stage_yhat(folds, device)
        d = yhat_max_diff(os.path.join(OLD_WORK, "yhat"), os.path.join(NEW_WORK, "recheck", "yhat"), included)
        check["yhat_recompute_max_abs_diff"] = {"max": max(d.values()), "per_subject": d}
        print(f"ŷ recomputed for the 54: max |diff| vs stored {max(d.values()):.3e}", flush=True)
        V.WORK = NEW_WORK

    # 2. eval (forked workers inherit V.WORK = NEW_WORK)
    subjects = sorted(included + excluded)
    with Pool(a.workers) as pool:
        res = dict(pool.imap_unordered(V.eval_subject, subjects, chunksize=1))
    res = {s: res[s] for s in subjects}

    # 3. reproduction check on the 54
    old = json.load(open(OLD_RESULTS))["subjects"]
    assert sorted(old) == included
    bad = compare_results({s: res[s] for s in included}, old)
    check["reproduction_54"] = {"n": len(included), "n_differ": len(bad), "differ": bad, "passed": not bad}
    json.dump(check, open(os.path.join(a.out_dir, "check.json"), "w"), indent=1)
    if bad:
        print("REPRODUCTION FAILED for", bad, flush=True)
        sys.exit(3)
    print("reproduction check passed: 54/54 identical", flush=True)
    json.dump({"params": {"models": "cv5 arm A: 5 inner CW-7 (vote) + final CW-7 (reference)", "n_reps": 1,
                          "min_votes": V.MIN_VOTES, "taus_ms": V.TAUS_MS, "tracker": V.TRACKER,
                          "included": included, "excluded": excluded}, "subjects": res},
              open(os.path.join(a.out_dir, "results.json"), "w"), indent=1)
    print("saved", os.path.join(a.out_dir, "results.json"))


if __name__ == "__main__":
    main()
