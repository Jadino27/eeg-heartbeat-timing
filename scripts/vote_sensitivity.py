"""Vote-threshold sensitivity (spec docs/superpowers/specs/2026-10-26-vote-threshold-sensitivity-design.md).

Stages:
  cache    (cluster) beat positions of every model, once: CW-7 ensemble from ../dati/cv5_vote/yhat (5 inner models +
           final reference) and linear LOSO ensemble from ../dati/loso/W (10 reps × 5 groups + reference)
           → ../dati/vote_sensitivity/{cw7,linear}/{sid}.npz
  sweep    (cluster) every (τ, k) of the grid on the cached beats → <out-dir>/{cw7,linear}/results.json (counts only),
           with an exact reproduction check of the pre-registered grid points against the existing results
  summary  (local) tables, nested selection, figures from the backed-up results.json

Usage (cluster, from progetti/):  python3 scripts/vote_sensitivity.py --stage cache
                                  python3 scripts/vote_sensitivity.py --stage sweep --out-dir eda_output/vote_sensitivity
      (local):                    python3 scripts/vote_sensitivity.py --stage summary
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

# Single-threaded BLAS: Activity 2 (LOSO eval) ran with OMP_NUM_THREADS=1; pinning it here keeps the linear cache
# bit-exact with it (thread count changes float summation order).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

FS = 500
TAUS_MS = (2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200)
KS = (3, 4, 5)
CACHE = "../dati/vote_sensitivity"
OLD = {"cw7": "../dati/cv5_vote/eval", "linear": "../dati/loso/eval"}   # per-subject results of Activities 2b / 2
OLD_TAUS, OLD_K = (10, 20, 30, 50, 100), 3


# ---------------------------------------------------------------- cache (cluster)

def cache_cw7(sid):
    """Beats of the 5 inner CW-7 models and of the fold's final CW-7 for one subject."""
    from cv5_cw7_vote import NAMES, WORK, DATA, yext_beats
    path = os.path.join(CACHE, "cw7", f"{sid}.npz")
    if os.path.exists(path):
        return sid
    z = np.load(os.path.join(WORK, "yhat", f"{sid}.npz"))
    start, T = int(z["start"]), int(z["T"])
    rp = np.load(os.path.join(DATA, f"{sid}_rpeaks.npy")).astype(np.int64)
    loc = rp[(rp >= start) & (rp < T)] - start
    arrs = {"loc": loc, "ref": yext_beats(z["final"], T - start)[0]}
    for i, n in enumerate(NAMES[:5]):
        arrs[f"r0_m{i}"] = yext_beats(z[n], T - start)[0]
    _save(path, arrs)
    return sid


def load_linear_recording(sid):
    """EEG (float64, cut to min(EEG, ECG) length), start = 0.7·T, ctx = min(60 s, start) and the true R-peaks of the
    scored segment (relative to start), exactly as in loso_ensemble._eval_subject.

    Returns
    -------
    eeg : numpy.ndarray, start : int, ctx : int, loc : numpy.ndarray of int
    """
    from loso_ensemble import DATA
    eeg = np.asarray(np.load(os.path.join(DATA, f"{sid}_eeg.npy")), dtype=np.float64)
    rp = np.load(os.path.join(DATA, f"{sid}_rpeaks.npy")).astype(np.int64)
    T = min(eeg.shape[1], np.load(os.path.join(DATA, f"{sid}_ecg.npy"), mmap_mode="r").shape[0])
    eeg = eeg[:, :T]
    start = int(0.7 * T)
    ctx = min(60 * FS, start)
    loc = rp[(rp >= start) & (rp < T)] - start
    return eeg, start, ctx, loc


def cache_linear(sid):
    """Beats of the 10 × 5 group decoders and of the reference decoder for one subject."""
    from loso_ensemble import N_REPS, WORK, linear_beats
    path = os.path.join(CACHE, "linear", f"{sid}.npz")
    if os.path.exists(path):
        return sid
    eeg, start, ctx, loc = load_linear_recording(sid)
    arrs = {"loc": loc, "ref": linear_beats(np.load(os.path.join(WORK, "W", "reference.npz"))[sid], eeg, start, ctx)[0]}
    for r in range(N_REPS):
        for i, w in enumerate(np.load(os.path.join(WORK, "W", f"rep{r}.npz"))[sid]):
            arrs[f"r{r}_m{i}"] = linear_beats(w, eeg, start, ctx)[0]
    _save(path, arrs)
    return sid


def _save(path, arrs):
    """Atomically write the arrays of one subject to path (npz).

    Parameters
    ----------
    path : str
    arrs : dict
        name -> numpy.ndarray.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)
    print("cache", path, flush=True)


def load_cache(path):
    """{"loc", "ref", "reps": [[beats of model 0..4] per repetition]} from a cache file."""
    z = np.load(path)
    n_reps = 1 + max(int(k.split("_")[0][1:]) for k in z.files if k.startswith("r") and "_m" in k)
    return {"loc": z["loc"], "ref": z["ref"], "reps": [[z[f"r{r}_m{i}"] for i in range(5)] for r in range(n_reps)]}


# ---------------------------------------------------------------- sweep (cluster)

def sweep_subject(cache, taus_ms=TAUS_MS, ks=KS):
    """Counts for every (τ, k) and repetition, and for the single-model reference.

    Parameters
    ----------
    cache : dict
        From load_cache.

    Returns
    -------
    dict
        {"reference": counts, "reps": [{"τ|k": counts + n_indeterminate}], "raw": {"reference": score,
        "reps": [{"single_models": [score]*5, "τ|k": score}]}} — raw scores only for the single models and the
        pre-registered points (reproduction check).
    """
    from src.evaluation.vote_cost import counts_from_score
    from src.models.beat_vote import score_subject, vote
    loc = cache["loc"]
    ref = score_subject(cache["ref"], loc)
    out = {"reference": counts_from_score(ref), "reps": [], "raw": {"reference": ref, "reps": []}}
    for beats in cache["reps"]:
        rep, raw = {}, {"single_models": [score_subject(b, loc) for b in beats]}
        for tau in taus_ms:
            for k in ks:
                det, ind = vote(beats, tau * FS / 1000.0, k)
                sc = score_subject(det, loc)
                rep[f"{tau}|{k}"] = dict(counts_from_score(sc), n_indeterminate=int(ind.size))
                if k == OLD_K and tau in OLD_TAUS:
                    raw[f"{tau}|{k}"] = sc
        out["reps"].append(rep)
        out["raw"]["reps"].append(raw)
    return out


def _sweep_one(args):
    """Pool worker: sweep one (kind, subject) job.

    Parameters
    ----------
    args : tuple
        (kind, sid) with kind "cw7" or "linear".

    Returns
    -------
    tuple
        (kind, sid, sweep_subject output).
    """
    kind, sid = args
    return kind, sid, sweep_subject(load_cache(os.path.join(CACHE, kind, f"{sid}.npz")))


_SCORE_KEYS = ("n_beats", "n_answered", "coverage", "acc50", "median_ms", "n_answers", "spurious")


def _same_score(a, b, keys=_SCORE_KEYS):
    """True if two score dictionaries are exactly equal on keys (NaN == NaN).

    Parameters
    ----------
    a, b : dict
    keys : tuple of str
    """
    return all((a[x] == b[x]) or (a[x] != a[x] and b[x] != b[x]) for x in keys)


def check_reproduction(kind, sid, res):
    """Exact equality with the existing Activity 2 / 2b per-subject results.

    Compares the reference, every single model of every repetition and the pre-registered (τ, k=3) points
    (including n_indeterminate); extra keys of the old files (e.g. argmax_acc50) are ignored.

    Parameters
    ----------
    kind : str
        "cw7" or "linear".
    sid : str
    res : dict
        sweep_subject output (with "raw").

    Raises
    ------
    RuntimeError
        On any mismatch, naming kind, subject, repetition, τ / model and field.
    """
    with open(os.path.join(OLD[kind], f"{sid}.json")) as f:
        old = json.load(f)
    if len(res["raw"]["reps"]) != len(old["reps"]):
        raise RuntimeError(f"reproduction mismatch {kind} {sid}: {len(res['raw']['reps'])} reps vs {len(old['reps'])}")
    if not _same_score(res["raw"]["reference"], old["reference"]):
        raise RuntimeError(f"reproduction mismatch {kind} {sid}: reference")
    for r, raw in enumerate(res["raw"]["reps"]):
        old_models = old["reps"][r]["single_models"]
        if len(raw["single_models"]) != len(old_models):
            raise RuntimeError(f"reproduction mismatch {kind} {sid} rep {r}: number of single models")
        for i, (a, b) in enumerate(zip(raw["single_models"], old_models)):
            if not _same_score(a, b):
                raise RuntimeError(f"reproduction mismatch {kind} {sid} rep {r}: single model {i}")
        for tau in OLD_TAUS:
            new, o = raw[f"{tau}|{OLD_K}"], old["reps"][r][str(tau)]
            if not _same_score(new, o):
                raise RuntimeError(f"reproduction mismatch {kind} {sid} rep {r} tau {tau}: score")
            n_ind = res["reps"][r][f"{tau}|{OLD_K}"]["n_indeterminate"]
            if n_ind != o["n_indeterminate"]:
                raise RuntimeError(f"reproduction mismatch {kind} {sid} rep {r} tau {tau}: n_indeterminate "
                                   f"{n_ind} vs {o['n_indeterminate']}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", choices=["cache", "sweep", "summary"], required=True)
    p.add_argument("--exclusion", default="data/exclusion.json")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", default="eda_output/vote_sensitivity")
    p.add_argument("--results-root", default=os.path.join(ROOT, "cluster_results/vote_sensitivity"))
    a = p.parse_args()
    if a.stage == "summary":
        from vote_sensitivity_summary import run_summary
        run_summary(a.results_root)
        return
    with open(a.exclusion) as f:
        subjects = sorted(json.load(f)["included"])
    assert len(subjects) == 54, len(subjects)
    with Pool(a.workers) as pool:
        if a.stage == "cache":
            for _ in pool.imap_unordered(cache_cw7, subjects):
                pass
            for _ in pool.imap_unordered(cache_linear, subjects):
                pass
            return
        jobs = [(k, s) for k in ("cw7", "linear") for s in subjects]
        res = {"cw7": {}, "linear": {}}
        for kind, sid, r in pool.imap_unordered(_sweep_one, jobs):
            check_reproduction(kind, sid, r)
            r.pop("raw")
            res[kind][sid] = r
    for kind in res:
        os.makedirs(os.path.join(a.out_dir, kind), exist_ok=True)
        with open(os.path.join(a.out_dir, kind, "results.json"), "w") as f:
            json.dump({"params": {"taus_ms": TAUS_MS, "ks": KS, "fs": FS,
                                  "reproduced": {"taus_ms": OLD_TAUS, "k": OLD_K}},
                       "subjects": {s: res[kind][s] for s in subjects}}, f)
        print("saved", os.path.join(a.out_dir, kind, "results.json"), "— reproduction check passed for all subjects")


if __name__ == "__main__":
    main()
