"""Activity 2b: majority vote on the main model (CW-7 + rhythm tracker), using the CV inner models (pre-registration in
EXPERIMENTS_CARDIOWAVE.md, "Activity 2b").

For every included subject (arm A test subject of its CV fold): ŷ from the fold's 5 inner CW-7 models
(checkpoints/cv5/fold{k}/A/K4_s0_f{i}) and from the fold's final CW-7 (reference, no vote); then the same fixed tracker,
beat detection, monotone vote and scoring as the LOSO ensemble (src/models/beat_vote.py, scripts/loso_ensemble.py).
Output has the LOSO results format with one repetition, so scripts/loso_summary.py summarises it.

Stages: yhat (GPU; cached per subject in ../dati/cv5_vote/yhat/{sid}.npz) → eval (CPU pool; cached per subject).
Usage (cluster, from progetti/): python3 scripts/cv5_cw7_vote.py --out-dir eda_output/cv5_vote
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

from loso_ensemble import FS, MIN_VOTES, TAUS_MS, TRACKER  # noqa: E402

DATA = "../dati/processed_cardio_sync"
WORK = "../dati/cv5_vote"
CKPT = "checkpoints/cv5/fold{k}/A/{name}/best_mixture_decoder.pth"
NAMES = [f"K4_s0_f{i}" for i in range(5)] + ["final"]


def stage_yhat(folds, device):
    """ŷ over [0.7·T − CONTEXT, T) of every included test subject for the 5 inner models and the final model."""
    from src.data.subject_context_dataset import load_recording
    from src.evaluation.eval_mixture_decoder import load_model
    from src.evaluation.make_encoder_condition import mixture_condition
    from src.models.rhythm_tracker import CONTEXT
    os.makedirs(os.path.join(WORK, "yhat"), exist_ok=True)
    for k, f in enumerate(folds):
        todo = [s for s in f["test_A"] if not os.path.exists(os.path.join(WORK, "yhat", f"{s}.npz"))]
        if not todo:
            continue
        models = {n: load_model(CKPT.format(k=k, name=n), device)[0] for n in NAMES}
        for sid in todo:
            rec = load_recording(DATA, sid, mmap=True)
            T = rec["T"]
            start = int(0.7 * T)
            eeg = np.asarray(rec["eeg"][:, :T], dtype=np.float32)
            ctx = min(60 * FS, start)
            ys = {n: mixture_condition(models[n], eeg, start - CONTEXT, ctx, device).astype(np.float32) for n in NAMES}
            np.savez(os.path.join(WORK, "yhat", f"{sid}.npz"), fold=k, start=start, T=T, **ys)
            print("yhat", sid, "fold", k, flush=True)


def yext_beats(y_ext, n, return_conf=False):
    """Beat positions and gated ŷ of one model from its ŷ with tracker context (y_ext[:CONTEXT] = past).

    Parameters
    ----------
    y_ext : numpy.ndarray
        ŷ from 0.7·T - CONTEXT to T.
    n : int
        Expected length of the scored segment (T - 0.7·T).
    return_conf : bool
        Also return the gate value at each beat (see detect_beats).

    Returns
    -------
    beats : numpy.ndarray of int
    y_gated : numpy.ndarray
    conf : numpy.ndarray
        Only with return_conf: gate value of each beat.
    """
    from src.models.beat_vote import detect_beats
    from src.models.rhythm_tracker import CONTEXT, gate_series
    y_ext = np.asarray(y_ext, dtype=np.float64)
    g = gate_series(y_ext, CONTEXT, TRACKER)
    y = y_ext[CONTEXT:]
    assert len(y) == len(g) == n, (len(y), len(g), n)
    if return_conf:
        b, conf = detect_beats(y, g, return_conf=True)
        return b, y * g, conf
    return detect_beats(y, g), y * g


def eval_subject(sid):
    """Tracker, beats, vote and scoring for one subject (cached in WORK/eval/{sid}.json)."""
    path = os.path.join(WORK, "eval", f"{sid}.json")
    if os.path.exists(path):
        return sid, json.load(open(path))
    from src.models.beat_vote import score_subject, vote
    from src.training.peak_loss import beat_errors_ms
    z = np.load(os.path.join(WORK, "yhat", f"{sid}.npz"))
    start, T = int(z["start"]), int(z["T"])
    rp = np.load(os.path.join(DATA, f"{sid}_rpeaks.npy")).astype(np.int64)
    loc = rp[(rp >= start) & (rp < T)] - start

    b0, yp0 = yext_beats(z["final"], T - start)
    e0 = np.abs(beat_errors_ms(yp0, loc))
    beats = [yext_beats(z[n], T - start)[0] for n in NAMES[:5]]
    rep = {}
    for tau in TAUS_MS:
        det, ind = vote(beats, tau * FS / 1000.0, MIN_VOTES)
        rep[str(tau)] = dict(score_subject(det, loc), n_indeterminate=int(ind.size))
    rep["single_models"] = [score_subject(b, loc) for b in beats]
    res = {"fold": int(z["fold"]),
           "reference": dict(score_subject(b0, loc), argmax_acc50=float(np.mean(e0 <= 50)) if e0.size else float("nan")),
           "reps": [rep]}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print("eval", sid, flush=True)
    return sid, res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folds", default="data/cv5_folds.json")
    p.add_argument("--stage", choices=["yhat", "eval", "all"], default="all")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", default="eda_output/cv5_vote")
    a = p.parse_args()
    folds = json.load(open(a.folds))["folds"]
    subjects = sorted(s for f in folds for s in f["test_A"])
    assert len(subjects) == 54, len(subjects)
    if a.stage in ("yhat", "all"):
        import torch
        stage_yhat(folds, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    if a.stage in ("eval", "all"):
        os.makedirs(a.out_dir, exist_ok=True)
        with Pool(a.workers) as pool:
            res = dict(pool.imap_unordered(eval_subject, subjects, chunksize=1))
        res = {s: res[s] for s in subjects}
        json.dump({"params": {"models": "cv5 arm A: 5 inner CW-7 (vote) + final CW-7 (reference)", "n_reps": 1,
                              "min_votes": MIN_VOTES, "taus_ms": TAUS_MS, "tracker": TRACKER}, "subjects": res},
                  open(os.path.join(a.out_dir, "results.json"), "w"), indent=1)
        print("saved", os.path.join(a.out_dir, "results.json"))


if __name__ == "__main__":
    main()
