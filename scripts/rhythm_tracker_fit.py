"""Rhythm tracker fit on the training subjects (spec §4): grid counts, nested 5-fold CV, final parameters.

Data: cross-fitted CW-7 ŷ (scripts/crossfit_yhat_train.py) over the first 70 % of the 45 training subjects;
20 windows of 5 s per subject (starts uniform in [70 s, 0.7·T - 15 s], one generator seeded 0, subjects
sorted), each with its full ±10 s context. Score = mean over subjects of the fraction of interior beats with
|argmax error| <= 50 ms (pooled over the subject's windows), in percent.

Tracker grid s × mu × eps; eps = 1 is CW-7 unchanged (the baseline). Comb grid K. Choice: best score, ties
within 0.5 pp → tracker: largest eps, then largest s, then smallest mu; comb: smallest K.
CV gain = mean over the 5 CW-7 folds of (held-out score of the setting chosen on the other 4) minus
(held-out baseline score). Early stop: tracker CV gain < 1 pp → exit status 2 (NO-GO). The comb filter's
own go flag (CV gain >= 1 pp) is written to the JSON.

Usage (cluster, from progetti/):
    python3 scripts/rhythm_tracker_fit.py --yhat-dir ../dati/cw7_crossfit_yhat --out eda_output/rhythm/fit.json
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.models.comb_filter import comb, local_period  # noqa: E402
from src.models.rhythm_tracker import BLOCK, CONTEXT, FS, beat_posterior, enhance, hazard  # noqa: E402
from src.training.peak_loss import beat_errors_ms  # noqa: E402

S_GRID = (0.03, 0.05, 0.08, 0.12)
MU_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
EPS_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
K_GRID = (1, 2, 3, 4)
N_WIN = 20
TIE_PP = 0.5
STOP_PP = 1.0
TOL_MS = 50.0
PERIOD_TOL = 15               # samples (30 ms): comb period counted correct if |T - median RR| < PERIOD_TOL


def tracker_settings():
    """All (s, mu, eps) in a fixed order."""
    return [(s, mu, eps) for s in S_GRID for mu in MU_GRID for eps in EPS_GRID]


def base_index():
    """Index of a baseline setting (eps = 1: ŷ unchanged, identical for every s, mu)."""
    return tracker_settings().index((S_GRID[0], MU_GRID[0], 1.0))


def window_starts(T, n, rng):
    """n sorted starts uniform in [70 s, 0.7·T - 15 s] (empty if the range is empty)."""
    lo, hi = 70 * FS, int(0.7 * T) - 15 * FS
    if hi <= lo:
        return []
    return sorted(int(x) for x in rng.integers(lo, hi + 1, n))


def subject_counts(job):
    """Beats and hits per setting for one subject. job = (sid, yhat_path, rpeaks_path, starts).

    Also counts the windows whose comb period ``local_period`` is within PERIOD_TOL samples of the median true RR
    of the R-peaks in the 25-s segment (windows with >= 3 R-peaks): ``comb_period_ok`` / ``comb_period_n``.
    """
    sid, yhat_path, rpeaks_path, starts = job
    y = np.load(yhat_path).astype(np.float64)
    rp = np.load(rpeaks_path).astype(np.int64)
    if starts:
        assert len(y) >= max(starts) + BLOCK + CONTEXT, f"{sid}: ŷ shorter than the last window's segment"
    trk = tracker_settings()
    Hs = {s: hazard(s) for s in S_GRID}
    hits_t, hits_c, n = np.zeros(len(trk)), np.zeros(len(K_GRID)), 0
    per_ok, per_n = 0, 0
    blk = slice(CONTEXT, CONTEXT + BLOCK)
    for b in starts:
        seg = y[b - CONTEXT:b + BLOCK + CONTEXT]
        loc = rp[(rp >= b) & (rp < b + BLOCK)] - b
        hit = lambda sig: int((np.abs(beat_errors_ms(sig[blk], loc)) <= TOL_MS).sum())
        nb = len(beat_errors_ms(seg[blk], loc))
        if nb == 0:
            continue
        n += nb
        for s in S_GRID:
            for mu in MU_GRID:
                gam = beat_posterior(seg, s, mu, Hs[s])
                for eps in EPS_GRID:
                    hits_t[trk.index((s, mu, eps))] += hit(enhance(seg, gam, eps))
        for j, K in enumerate(K_GRID):
            hits_c[j] += hit(comb(seg, K))
        rp_seg = rp[(rp >= b - CONTEXT) & (rp < b + BLOCK + CONTEXT)]
        if len(rp_seg) >= 3:
            per_n += 1
            per_ok += int(abs(local_period(seg) - np.median(np.diff(rp_seg))) < PERIOD_TOL)
    print(sid, n, flush=True)
    return sid, {"n_beats": n, "hits_tracker": hits_t.tolist(), "hits_comb": hits_c.tolist(),
                  "comb_period_ok": per_ok, "comb_period_n": per_n}


def scores(counts, sids, key):
    """Mean over subjects (with beats) of hits / beats, in percent, per setting."""
    sids = [s for s in sids if counts[s]["n_beats"] > 0]
    return 100.0 * np.mean([np.asarray(counts[s][key], dtype=float) / counts[s]["n_beats"] for s in sids], axis=0)


def choose_tracker(sc):
    """Index of the chosen tracker setting (tie rule in the module docstring)."""
    trk = tracker_settings()
    cand = [i for i in range(len(trk)) if sc[i] >= sc.max() - TIE_PP]
    return max(cand, key=lambda i: (trk[i][2], trk[i][0], -trk[i][1]))


def choose_comb(sc):
    """Index of the chosen K (smallest within the tie)."""
    return min(j for j in range(len(K_GRID)) if sc[j] >= sc.max() - TIE_PP)


def cv_gain(counts, folds, key, chooser):
    """Held-out gain (pp) over the baseline per fold, choosing on the other folds."""
    gains = []
    for f, held in enumerate(folds):
        inner = [s for g, fold in enumerate(folds) if g != f for s in fold]
        i = chooser(scores(counts, inner, key))
        gains.append(float(scores(counts, held, key)[i] - scores(counts, held, "hits_tracker")[base_index()]))
    return gains


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--yhat-dir", required=True)
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--split", default="data/split_sync.json")
    p.add_argument("--crossfit", default="../dati/processed_cardio_sync_pooledcf/crossfit_decoders.npz")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    train = sorted(json.load(open(a.split))["train"])
    folds = json.loads(str(np.load(a.crossfit)["folds"]))
    assert sorted(sum(folds, [])) == train
    rng = np.random.default_rng(0)
    jobs = []
    for sid in train:
        T = np.load(os.path.join(a.data_dir, f"{sid}_ecg.npy"), mmap_mode="r").shape[0]
        jobs.append((sid, os.path.join(a.yhat_dir, f"{sid}_yhat.npy"), os.path.join(a.data_dir, f"{sid}_rpeaks.npy"),
                     window_starts(T, N_WIN, rng)))
    with Pool(a.workers) as pool:
        counts = dict(pool.map(subject_counts, jobs))
    trk = tracker_settings()
    sc_t, sc_c = scores(counts, train, "hits_tracker"), scores(counts, train, "hits_comb")
    gt = cv_gain(counts, folds, "hits_tracker", choose_tracker)
    gc = cv_gain(counts, folds, "hits_comb", choose_comb)
    n_per = sum(c["comb_period_n"] for c in counts.values())
    per_acc = float(sum(c["comb_period_ok"] for c in counts.values()) / n_per) if n_per else float("nan")
    it, ic = choose_tracker(sc_t), choose_comb(sc_c)
    s, mu, eps = trk[it]
    out = {"baseline_score": float(sc_t[base_index()]),
           "tracker": {"cv_gain_pp": float(np.mean(gt)), "cv_gain_per_fold": gt,
                       "go": bool(np.mean(gt) >= STOP_PP),
                       "final": {"kind": "tracker", "s": s, "mu": mu, "eps": eps}, "final_score": float(sc_t[it]),
                       "grid": [{"s": a_, "mu": b_, "eps": c_, "score": float(x)} for (a_, b_, c_), x in zip(trk, sc_t)]},
           "comb": {"period_accuracy": per_acc, "cv_gain_pp": float(np.mean(gc)), "cv_gain_per_fold": gc, "go": bool(np.mean(gc) >= STOP_PP),
                    "final": {"kind": "comb", "K": K_GRID[ic]}, "final_score": float(sc_c[ic]),
                    "grid": [{"K": K, "score": float(x)} for K, x in zip(K_GRID, sc_c)]},
           "counts": counts, "windows": {j[0]: j[3] for j in jobs}}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"baseline (CW-7 ŷ) {out['baseline_score']:.1f} %")
    for k in ("tracker", "comb"):
        print(f"{k}: CV gain {out[k]['cv_gain_pp']:+.2f} pp (folds {', '.join(f'{x:+.1f}' for x in out[k]['cv_gain_per_fold'])})"
              f"  final {out[k]['final']} score {out[k]['final_score']:.1f} %  go={out[k]['go']}"
              + (f"  period accuracy {100 * per_acc:.1f} % ({n_per} windows)" if k == "comb" else ""))
    sys.exit(0 if out["tracker"]["go"] else 2)


if __name__ == "__main__":
    main()
