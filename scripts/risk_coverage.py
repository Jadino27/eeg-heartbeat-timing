"""Risk–coverage curves (spec docs/superpowers/specs/2026-10-26-risk-coverage-design.md).

Stages:
  curves   (cluster) single-model confidences (recomputed; beats must equal the vote-threshold cache) and prefix counts
           of the single model and of the ensemble ranked by agreement, τ_r ∈ {20, 50, 100} ms
           → eda_output/risk_coverage/{cw7,linear}/curves.json (points as [m, N, A, C, W, S])
  summary  (local) → <results-root>/summary.json and the figure

Usage (cluster, from progetti/): python3 scripts/risk_coverage.py --stage curves
      (local):                    python3 scripts/risk_coverage.py --stage summary
"""

import os

# bit-exact reproduction of the original single-threaded runs (same reason as scripts/vote_sensitivity.py)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

FS = 500
TAU_R = (20, 50, 100)
KS_BOUNDS = (5, 4, 3, 2)
SWEEP = "eda_output/vote_sensitivity"
_SWEEP_CACHE = {}   # per worker process: the sweep results.json is large, load it once per kind


def _sweep_subject(kind, sid):
    """Sweep counts of one subject (results.json of the vote-threshold analysis, cached per process)."""
    if kind not in _SWEEP_CACHE:
        with open(os.path.join(SWEEP, kind, "results.json")) as f:
            _SWEEP_CACHE[kind] = json.load(f)["subjects"]
    return _SWEEP_CACHE[kind][sid]


def _pt(p):
    return [p["m"], p["N"], p["A"], p["C"], p["W"], p["S"]]


def ensemble_curves(cache, taus_ms=TAU_R):
    """Prefix counts of the ensemble answers ranked by (n_models, −span), per τ_r and repetition.

    Parameters
    ----------
    cache : dict
        {"loc", "reps": [[beats of the 5 models] per repetition]} (scripts/vote_sensitivity.load_cache).

    Returns
    -------
    dict
        {"curves": {τ: [[points] per rep]}, "bounds": {τ: [{str(k): m} per rep]}}; m = number of answers with n >= k.
    """
    from src.evaluation.risk_coverage import prefix_points
    from src.models.beat_vote import vote_support
    out = {"curves": {}, "bounds": {}}
    for tau in taus_ms:
        curves, bounds = [], []
        for beats in cache["reps"]:
            ans, n, span = vote_support(beats, tau * FS / 1000.0)
            b = {str(k): int((n >= k).sum()) for k in KS_BOUNDS}
            pts = prefix_points(ans, np.column_stack([n, -span]) if ans.size else np.zeros((0, 2)), cache["loc"],
                                extra=list(b.values()))
            curves.append([_pt(p) for p in pts])
            bounds.append(b)
        out["curves"][str(tau)] = curves
        out["bounds"][str(tau)] = bounds
    return out


def single_conf(kind, sid):
    """Beats and detection confidence of the single-model reference (CW-7 final / linear reference decoder).

    Returns
    -------
    beats : numpy.ndarray of int, conf : numpy.ndarray
    """
    if kind == "cw7":
        from cv5_cw7_vote import WORK, yext_beats
        z = np.load(os.path.join(WORK, "yhat", f"{sid}.npz"))
        b, _, conf = yext_beats(z["final"], int(z["T"]) - int(z["start"]), return_conf=True)
        return b, conf
    from loso_ensemble import WORK, linear_beats
    from vote_sensitivity import load_linear_recording
    eeg, start, ctx, _ = load_linear_recording(sid)
    b, _, conf = linear_beats(np.load(os.path.join(WORK, "W", "reference.npz"))[sid], eeg, start, ctx, return_conf=True)
    return b, conf


def curves_subject(args):
    """Single-model and ensemble prefix counts for one subject, with the consistency checks of spec §7.

    Raises
    ------
    RuntimeError
        If the recomputed single-model beats differ from the cached ones, or an n >= k boundary at τ_r = 50 ms differs
        from the vote-threshold sweep counts.
    """
    from src.evaluation.risk_coverage import prefix_points
    from vote_sensitivity import CACHE, load_cache
    kind, sid = args
    cache = load_cache(os.path.join(CACHE, kind, f"{sid}.npz"))
    b, conf = single_conf(kind, sid)
    if not np.array_equal(b, cache["ref"]):
        raise RuntimeError(f"{kind} {sid}: recomputed single-model beats differ from the cache")
    out = ensemble_curves(cache)
    out["single"] = [_pt(p) for p in prefix_points(b, conf, cache["loc"])]
    sweep = _sweep_subject(kind, sid)
    for r, bounds in enumerate(out["bounds"]["50"]):
        for k in (3, 4, 5):
            m = bounds[str(k)]
            pt = [p for p in out["curves"]["50"][r] if p[0] == m][0]
            ref = sweep["reps"][r][f"50|{k}"]
            if pt[1:] != [ref[x] for x in "NACWS"]:
                raise RuntimeError(f"{kind} {sid} rep {r} k {k}: boundary {pt[1:]} != sweep {ref}")
    print("curves", kind, sid, flush=True)
    return kind, sid, out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", choices=["curves", "summary"], required=True)
    p.add_argument("--exclusion", default="data/exclusion.json")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", default="eda_output/risk_coverage")
    p.add_argument("--results-root", default=os.path.join(ROOT, "cluster_results/risk_coverage"))
    a = p.parse_args()
    if a.stage == "summary":
        from risk_coverage_summary import run_summary
        run_summary(a.results_root)
        return
    with open(a.exclusion) as f:
        subjects = sorted(json.load(f)["included"])
    assert len(subjects) == 54, len(subjects)
    res = {"cw7": {}, "linear": {}}
    with Pool(a.workers) as pool:
        for kind, sid, out in pool.imap_unordered(curves_subject, [(k, s) for k in res for s in subjects]):
            res[kind][sid] = out
    for kind in res:
        os.makedirs(os.path.join(a.out_dir, kind), exist_ok=True)
        with open(os.path.join(a.out_dir, kind, "curves.json"), "w") as f:
            json.dump({"params": {"tau_r_ms": TAU_R, "point": ["m", "N", "A", "C", "W", "S"], "fs": FS},
                       "subjects": {s: res[kind][s] for s in subjects}}, f)
        print("saved", os.path.join(a.out_dir, kind, "curves.json"))


if __name__ == "__main__":
    main()
