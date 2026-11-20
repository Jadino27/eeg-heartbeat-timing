"""Heart-rate prior for the rhythm tracker (octave-error fix), fitted on the TRAINING subjects only.

The adopted tracker (s, mu, eps from eda_output/rhythm/fit.json) gets per-beat weights w(r') = (pi(r') / max pi)^alpha,
pi = smoothed histogram of the training subjects' RR intervals (first 70 % of each recording; src.models.rhythm_tracker.
rr_prior_weights). Only alpha is fitted, alpha ∈ {0, 0.5, 1, 2}; alpha = 0 is the adopted tracker (baseline).
Same windows and score as the tracker fit (ŷ′ beats <= 50 ms, mean over subjects, cross-fitted ŷ).

Nested 5-fold CV without leakage: for held-out fold f, pi_f is built from the other 4 folds' subjects; alpha is chosen on
those subjects (scored with pi_f) and the held-out gain over alpha = 0 is measured with pi_f. Ties within 0.5 pp →
smaller alpha. Final: pi from all 45 subjects, alpha chosen on all 45. Early stop: CV gain < 1 pp → exit 2 (NO-GO).
Output JSON has the condition-builder shape {"tracker": {"final": {..., "alpha", "rr_prior"}}}.

Usage (cluster, from progetti/):
    python3 scripts/rhythm_prior_fit.py --fit eda_output/rhythm/fit.json --yhat-dir ../dati/cw7_crossfit_yhat \
        --out eda_output/rhythm_prior/fit.json
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.models.rhythm_tracker import BLOCK, CONTEXT, FS, beat_posterior, enhance, hazard, rr_prior_weights  # noqa: E402
from src.training.peak_loss import beat_errors_ms  # noqa: E402

ALPHAS = (0.0, 0.5, 1.0, 2.0)
TIE_PP = 0.5
STOP_PP = 1.0
TOL_MS = 50.0


def train_rr(data_dir, sids):
    """Pooled RR intervals (s) of the subjects' R-peaks in the first 70 % of each recording."""
    out = []
    for sid in sids:
        T = np.load(os.path.join(data_dir, f"{sid}_ecg.npy"), mmap_mode="r").shape[0]
        rp = np.load(os.path.join(data_dir, f"{sid}_rpeaks.npy")).astype(np.int64)
        rr = np.diff(rp[rp < int(0.7 * T)]) / FS
        out.append(rr[(rr > 0.3) & (rr < 2.0)])
    return np.concatenate(out)


def subject_hits(job):
    """Hits per (prior, alpha) for one subject. job = (sid, yhat_path, rpeaks_path, starts, params, priors)."""
    sid, ypath, rpath, starts, par, priors = job
    y = np.load(ypath).astype(np.float64)
    rp = np.load(rpath).astype(np.int64)
    H = hazard(par["s"])
    hits = {name: np.zeros(len(ALPHAS)) for name in priors}
    n = 0
    blk = slice(CONTEXT, CONTEXT + BLOCK)
    for b in starts:
        seg = y[b - CONTEXT:b + BLOCK + CONTEXT]
        loc = rp[(rp >= b) & (rp < b + BLOCK)] - b
        nb = len(beat_errors_ms(seg[blk], loc))
        if nb == 0:
            continue
        n += nb
        g0 = beat_posterior(seg, par["s"], par["mu"], H)
        h0 = int((np.abs(beat_errors_ms(enhance(seg, g0, par["eps"])[blk], loc)) <= TOL_MS).sum())
        for name, pi in priors.items():
            for i, a in enumerate(ALPHAS):
                if a == 0:
                    hits[name][i] += h0
                    continue
                g = beat_posterior(seg, par["s"], par["mu"], H, np.asarray(pi) ** a)
                hits[name][i] += int((np.abs(beat_errors_ms(enhance(seg, g, par["eps"])[blk], loc)) <= TOL_MS).sum())
    print(sid, n, flush=True)
    return sid, {"n_beats": n, "hits": {k: v.tolist() for k, v in hits.items()}}


def score(res, sids, prior):
    """Mean over subjects of hits / beats (%) per alpha, under the given prior name."""
    sids = [s for s in sids if res[s]["n_beats"] > 0]
    return 100.0 * np.mean([np.asarray(res[s]["hits"][prior]) / res[s]["n_beats"] for s in sids], axis=0)


def choose(sc):
    """Smallest alpha within TIE_PP of the best."""
    return min(i for i in range(len(ALPHAS)) if sc[i] >= sc.max() - TIE_PP)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fit", required=True)
    p.add_argument("--yhat-dir", required=True)
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--crossfit", default="../dati/processed_cardio_sync_pooledcf/crossfit_decoders.npz")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    fit = json.load(open(a.fit))
    par = {k: fit["tracker"]["final"][k] for k in ("kind", "s", "mu", "eps")}
    folds = json.loads(str(np.load(a.crossfit)["folds"]))
    train = sorted(sum(folds, []))
    assert sorted(fit["windows"]) == train
    priors = {"all": rr_prior_weights(train_rr(a.data_dir, train), 1.0).tolist()}
    for f in range(len(folds)):
        inner = [s for g, fold in enumerate(folds) if g != f for s in fold]
        priors[f"f{f}"] = rr_prior_weights(train_rr(a.data_dir, inner), 1.0).tolist()
    jobs = [(sid, os.path.join(a.yhat_dir, f"{sid}_yhat.npy"), os.path.join(a.data_dir, f"{sid}_rpeaks.npy"),
             fit["windows"][sid], par, priors) for sid in train]
    with Pool(a.workers) as pool:
        res = dict(pool.map(subject_hits, jobs))
    gains, chosen = [], []
    for f, held in enumerate(folds):
        inner = [s for g, fold in enumerate(folds) if g != f for s in fold]
        i = choose(score(res, inner, f"f{f}"))
        sc_h = score(res, held, f"f{f}")
        chosen.append(ALPHAS[i])
        gains.append(float(sc_h[i] - sc_h[0]))
    sc_all = score(res, train, "all")
    i = choose(sc_all)
    final = dict(par, alpha=ALPHAS[i], rr_prior=priors["all"])
    out = {"tracker": {"final": final, "cv_gain_pp": float(np.mean(gains)), "cv_gain_per_fold": gains,
                       "cv_alpha_per_fold": chosen, "go": bool(np.mean(gains) >= STOP_PP),
                       "scores_all": dict(zip([str(x) for x in ALPHAS], sc_all.tolist()))},
           "baseline_params": par, "results": res}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("scores (all 45):", {str(x): round(v, 2) for x, v in zip(ALPHAS, sc_all)})
    print(f"CV gain {np.mean(gains):+.2f} pp (folds {', '.join(f'{g:+.1f}' for g in gains)}; alpha per fold {chosen})"
          f"  final alpha {ALPHAS[i]}  go={out['tracker']['go']}")
    sys.exit(0 if out["tracker"]["go"] else 2)


if __name__ == "__main__":
    main()
