"""Activity 2: Leave-One-Subject-Out ensemble with majority vote and abstention (spec 2026-10-25).

Stages (each skips work already done):
  stats  per-subject ridge sufficient statistics of the 54 included subjects (first 70 %, GPU float64, stored float32)
  solve  all ridge decoders on the GPU: for every repetition r (10) and test subject, 5 groups of the other 53
         (+ one reference decoder on all 53); check float32-stored vs float64 statistics on one group
  eval   CPU pool: ŷ (pooled_condition, from 0.7·T − 10 s), fixed rhythm tracker gate, beats, vote for every τ,
         scoring on the last 30 % (true R-peaks used only for scoring) → results.json

Usage (cluster, from progetti/): python3 scripts/loso_ensemble.py --stage all --out-dir eda_output/loso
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

from pooled_decoder import LAGS  # noqa: E402

FS = 500
ALPHA = 0.1
N_GROUPS = 5
N_REPS = 10
MIN_VOTES = 3
TAUS_MS = (10, 20, 30, 50, 100)
TRACKER = {"kind": "tracker", "s": 0.03, "mu": 3.0, "eps": 0.0}
DATA = "../dati/processed_cardio_sync"
WORK = "../dati/loso"


def sid_num(sid):
    return int(sid.lstrip("P"))


def group_split(others, test_sid, rep, n_groups=N_GROUPS):
    """Random split (fixed by repetition and test subject) of the other subjects into n_groups lists (sorted)."""
    rng = np.random.default_rng([rep, sid_num(test_sid)])
    perm = rng.permutation(sorted(others))
    return [sorted(g.tolist()) for g in np.array_split(perm, n_groups)]


def solve_torch(XtX, Xty, sx, sy, n, alpha, device):
    """Centred ridge as pooled_decoder.solve, float64 on `device`. XtX: torch tensor (D, D); others numpy/float."""
    import torch
    XtX = XtX.to(device=device, dtype=torch.float64)
    sx = torch.as_tensor(sx, dtype=torch.float64, device=device)
    Xty = torch.as_tensor(Xty, dtype=torch.float64, device=device)
    mx, my = sx / n, sy / n
    C = XtX - n * torch.outer(mx, mx)
    c = Xty - n * mx * my
    lam = alpha * torch.trace(C) / C.shape[0]
    L = torch.linalg.cholesky(C + lam * torch.eye(C.shape[0], dtype=torch.float64, device=device))   # SPD
    w = torch.cholesky_solve(c[:, None], L)[:, 0]
    return w.cpu().numpy()


def stage_stats(subjects, device):
    import torch
    from cv5_crossfit import accumulate_torch
    os.makedirs(os.path.join(WORK, "stats"), exist_ok=True)
    for sid in subjects:
        path = os.path.join(WORK, "stats", f"{sid}.npz")
        if os.path.exists(path):
            continue
        eeg = np.asarray(np.load(os.path.join(DATA, f"{sid}_eeg.npy")), dtype=np.float64)
        ecg = np.asarray(np.load(os.path.join(DATA, f"{sid}_ecg.npy")), dtype=np.float64)
        st = accumulate_torch(eeg, ecg, int(0.7 * min(eeg.shape[1], ecg.shape[0])), device)
        np.savez(path, XtX=st["XtX"].astype(np.float32), Xty=st["Xty"], sx=st["sx"], sy=st["sy"], syy=st["syy"], n=st["n"])
        print("stats", sid, flush=True)
        torch.cuda.empty_cache() if device.type == "cuda" else None


def stage_solve(subjects, device):
    import torch
    from cv5_crossfit import accumulate_torch
    os.makedirs(os.path.join(WORK, "W"), exist_ok=True)
    chk_path = os.path.join(WORK, "W", "float_check.json")
    outputs = [os.path.join(WORK, "W", "reference.npz")] + [os.path.join(WORK, "W", f"rep{r}.npz") for r in range(N_REPS)]
    if os.path.exists(chk_path) and all(os.path.exists(o) for o in outputs):
        print("solve: all outputs present, nothing to do", flush=True)
        return
    idx = {s: i for i, s in enumerate(subjects)}
    D = 128 * len(LAGS)
    XtX = torch.empty((len(subjects), D, D), dtype=torch.float32, device=device)   # ≈ 9.2 GB, filled one by one
    Xty, sx, sy, n = [], [], [], []
    for i, s in enumerate(subjects):
        z = np.load(os.path.join(WORK, "stats", f"{s}.npz"))
        XtX[i] = torch.as_tensor(z["XtX"], device=device)
        Xty.append(z["Xty"]); sx.append(z["sx"]); sy.append(float(z["sy"])); n.append(int(z["n"]))
        del z
    Xty, sx, sy, n = np.stack(Xty), np.stack(sx), np.array(sy), np.array(n)

    def fit(group):
        ii = [idx[s] for s in group]
        A = torch.zeros((D, D), dtype=torch.float64, device=device)
        for i in ii:                                                                 # running sum: no stacked copy
            A += XtX[i]
        return solve_torch(A, Xty[ii].sum(0), sx[ii].sum(0), float(sy[ii].sum()), int(n[ii].sum()), ALPHA, device)

    # float32-storage check on one group (spec §5): W from float64 statistics recomputed from the data;
    # the file is written only when the check passes, so a failure is never skipped on rerun
    if not os.path.exists(chk_path):
        group = group_split([s for s in subjects if s != subjects[0]], subjects[0], 0)[0]
        st64 = None
        for s in group:
            eeg = np.asarray(np.load(os.path.join(DATA, f"{s}_eeg.npy")), dtype=np.float64)
            ecg = np.asarray(np.load(os.path.join(DATA, f"{s}_ecg.npy")), dtype=np.float64)
            st = accumulate_torch(eeg, ecg, int(0.7 * min(eeg.shape[1], ecg.shape[0])), device)
            st64 = st if st64 is None else {k: st64[k] + st[k] for k in st64}
        w64 = solve_torch(torch.as_tensor(st64["XtX"]), st64["Xty"], st64["sx"], st64["sy"], st64["n"], ALPHA, device)
        w32 = fit(group)
        rel = float(np.linalg.norm(w32 - w64) / np.linalg.norm(w64))
        print("float32-storage check: relative difference", rel, flush=True)
        assert rel < 1e-4, f"float32-stored statistics change W by {rel}"
        json.dump({"group": group, "rel_diff": rel, "passed": True}, open(chk_path, "w"))

    base_path = os.path.join(WORK, "W", "reference.npz")
    if not os.path.exists(base_path):
        np.savez(base_path, **{s: fit([o for o in subjects if o != s]).astype(np.float32) for s in subjects})
        print("reference decoders done", flush=True)
    for r in range(N_REPS):
        path = os.path.join(WORK, "W", f"rep{r}.npz")
        if os.path.exists(path):
            continue
        out = {}
        for s in subjects:
            groups = group_split([o for o in subjects if o != s], s, r)
            out[s] = np.stack([fit(g) for g in groups]).astype(np.float32)                 # (5, D)
        np.savez(path, **out)
        print("rep", r, "done", flush=True)


def linear_beats(w, eeg, start, ctx, return_conf=False):
    """Beat positions and gated ŷ of one ridge decoder on one test recording.

    Parameters
    ----------
    w : numpy.ndarray
        Flattened weights (128 * len(LAGS)).
    eeg : numpy.ndarray
        (128, T) float64 recording.
    start : int
        First scored sample (0.7·T).
    ctx : int
        Samples used for robust scaling (first 60 s).
    return_conf : bool
        Also return the gate value at each beat (see detect_beats).

    Returns
    -------
    beats : numpy.ndarray of int
    y_gated : numpy.ndarray
    conf : numpy.ndarray
        Only with return_conf: gate value of each beat.
    """
    from src.evaluation.make_encoder_condition import pooled_condition
    from src.models.beat_vote import detect_beats
    from src.models.rhythm_tracker import CONTEXT, gate_series
    y_ext = pooled_condition(np.asarray(w, np.float64).reshape(128, len(LAGS)), LAGS, eeg, start - CONTEXT, ctx)
    g = gate_series(y_ext, CONTEXT, TRACKER)
    y = y_ext[CONTEXT:]
    if return_conf:
        b, conf = detect_beats(y, g, return_conf=True)
        return b, y * g, conf
    return detect_beats(y, g), y * g


def eval_subject(sid):
    """Evaluate one test subject (cached in WORK/eval/{sid}.json so a crash never loses finished subjects)."""
    path = os.path.join(WORK, "eval", f"{sid}.json")
    if os.path.exists(path):
        return sid, json.load(open(path))
    sid, res = _eval_subject(sid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    json.dump(res, open(tmp, "w"))
    os.replace(tmp, path)
    return sid, res


def _eval_subject(sid):
    from src.models.beat_vote import score_subject, vote
    from src.training.peak_loss import beat_errors_ms
    eeg = np.asarray(np.load(os.path.join(DATA, f"{sid}_eeg.npy")), dtype=np.float64)
    rp = np.load(os.path.join(DATA, f"{sid}_rpeaks.npy")).astype(np.int64)
    T = min(eeg.shape[1], np.load(os.path.join(DATA, f"{sid}_ecg.npy"), mmap_mode="r").shape[0])
    eeg = eeg[:, :T]
    start = int(0.7 * T)
    ctx = min(60 * FS, start)
    loc = rp[(rp >= start) & (rp < T)] - start

    W0 = np.load(os.path.join(WORK, "W", "reference.npz"))[sid]
    b0, yp0 = linear_beats(W0, eeg, start, ctx)
    e0 = np.abs(beat_errors_ms(yp0, loc))
    res = {"reference": dict(score_subject(b0, loc), argmax_acc50=float(np.mean(e0 <= 50)) if e0.size else float("nan")),
           "reps": []}
    for r in range(N_REPS):
        Ws = np.load(os.path.join(WORK, "W", f"rep{r}.npz"))[sid]
        beats = [linear_beats(w, eeg, start, ctx)[0] for w in Ws]
        rep = {}
        for tau in TAUS_MS:
            det, ind = vote(beats, tau * FS / 1000.0, MIN_VOTES)
            rep[str(tau)] = dict(score_subject(det, loc), n_indeterminate=int(ind.size))
        rep["single_models"] = [score_subject(b, loc) for b in beats]
        res["reps"].append(rep)
    print("eval", sid, flush=True)
    return sid, res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", choices=["stats", "solve", "eval", "all"], default="all")
    p.add_argument("--exclusion", default="data/exclusion.json")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", default="eda_output/loso")
    a = p.parse_args()
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subjects = sorted(json.load(open(a.exclusion))["included"])
    assert len(subjects) == 54, len(subjects)
    if a.stage in ("stats", "all"):
        stage_stats(subjects, device)
    if a.stage in ("solve", "all"):
        stage_solve(subjects, device)
    if a.stage in ("eval", "all"):
        os.makedirs(a.out_dir, exist_ok=True)
        with Pool(a.workers) as pool:
            res = dict(pool.imap_unordered(eval_subject, subjects, chunksize=1))
        res = {s: res[s] for s in subjects}
        json.dump({"params": {"alpha": ALPHA, "n_groups": N_GROUPS, "n_reps": N_REPS, "min_votes": MIN_VOTES,
                              "taus_ms": TAUS_MS, "tracker": TRACKER}, "subjects": res},
                  open(os.path.join(a.out_dir, "results.json"), "w"), indent=1)
        print("saved", os.path.join(a.out_dir, "results.json"))


if __name__ == "__main__":
    main()
