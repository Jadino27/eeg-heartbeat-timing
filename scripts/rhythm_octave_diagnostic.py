"""Octave-error diagnostic of the rhythm tracker on the TRAINING fit windows (no validation data).

For each fit window (eda_output/rhythm/fit.json "windows", cross-fitted ŷ), with the final tracker parameters:
ratio = expected number of tracked beats in the central 5 s (sum of gamma) / true number of R-peaks there.
ratio ≈ 0.5 → half rate (one beat in two), ≈ 2 → double rate. Also the per-window fraction of beats hit
(|argmax(ŷ′) error| <= 50 ms) split by ratio class, and the pooled RR distribution of the training subjects
(first 70 %), for a possible heart-rate prior.

Usage (cluster, from progetti/):
    python3 scripts/rhythm_octave_diagnostic.py --fit eda_output/rhythm/fit.json --yhat-dir ../dati/cw7_crossfit_yhat \
        --out eda_output/rhythm/octave_diagnostic.json
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.models.rhythm_tracker import BIN, BLOCK, CONTEXT, FS, beat_posterior, enhance, hazard  # noqa: E402
from src.training.peak_loss import beat_errors_ms  # noqa: E402

CLASSES = {"half": (0.0, 0.7), "ok": (0.7, 1.4), "double": (1.4, np.inf)}


def subject(job):
    sid, ypath, rpath, starts, p = job
    y = np.load(ypath).astype(np.float64)
    rp = np.load(rpath).astype(np.int64)
    H = hazard(p["s"])
    rows = []
    for b in starts:
        seg = y[b - CONTEXT:b + BLOCK + CONTEXT]
        gam = beat_posterior(seg, p["s"], p["mu"], H)
        loc = rp[(rp >= b) & (rp < b + BLOCK)] - b
        if len(loc) < 3:
            continue
        lo, hi = CONTEXT // BIN, (CONTEXT + BLOCK) // BIN
        out = enhance(seg, gam, p["eps"])[CONTEXT:CONTEXT + BLOCK]
        e = np.abs(beat_errors_ms(out, loc))
        e0 = np.abs(beat_errors_ms(seg[CONTEXT:CONTEXT + BLOCK], loc))
        rows.append({"ratio": float(gam[lo:hi].sum() / len(loc)), "hit": float(np.mean(e <= 50)),
                     "hit_raw": float(np.mean(e0 <= 50)), "rr_true_s": float(np.median(np.diff(loc)) / FS)})
    end = len(y)
    rr = np.diff(rp[rp < end]) / FS
    return sid, rows, rr[(rr > 0.3) & (rr < 2.0)].tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fit", required=True)
    p.add_argument("--yhat-dir", required=True)
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    fit = json.load(open(a.fit))
    par = fit["tracker"]["final"]
    jobs = [(sid, os.path.join(a.yhat_dir, f"{sid}_yhat.npy"), os.path.join(a.data_dir, f"{sid}_rpeaks.npy"), st, par)
            for sid, st in fit["windows"].items()]
    with Pool(a.workers) as pool:
        res = pool.map(subject, jobs)
    rows = [dict(r, sid=sid) for sid, rs, _ in res for r in rs]
    rr_all = np.concatenate([np.asarray(rr) for _, _, rr in res])
    ratio = np.array([r["ratio"] for r in rows])
    summ = {"params": par, "n_windows": len(rows), "ratio_quantiles": np.quantile(ratio, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist()}
    for c, (lo, hi) in CLASSES.items():
        m = (ratio >= lo) & (ratio < hi)
        summ[c] = {"frac_windows": float(m.mean()),
                   "hit_tracker": float(np.mean([r["hit"] for r, k in zip(rows, m) if k])) if m.any() else None,
                   "hit_raw": float(np.mean([r["hit_raw"] for r, k in zip(rows, m) if k])) if m.any() else None,
                   "n_subjects": len({r["sid"] for r, k in zip(rows, m) if k})}
    summ["rr_train_s"] = {"quantiles_1_5_25_50_75_95_99": np.quantile(rr_all, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).tolist(),
                          "n": int(len(rr_all))}
    print(json.dumps(summ, indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"summary": summ, "rows": rows, "rr_hist": np.histogram(rr_all, bins=np.arange(0.3, 2.01, 0.02))[0].tolist()},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
