"""Test 1 for an EEG-only condition: ONE linear EEG->ECG decoder shared by all subjects.

After the EEG-ECG re-synchronisation the per-subject decoders share a common
spatial pattern and all peak at 0 ms, with a consistent sign (96 % of training
pairs positive). So a single decoder W (128 channels x 51 lags, +-100 ms) fitted
on the training subjects may be applied to new subjects with no calibration.

Variants (all EEG-only at use time; ECG only from TRAINING subjects):
  mean    mean of the training subjects' own decoders (unit-norm), no refit
  pooled  one ridge regression on all training subjects together (first 70 % of
          each recording); ridge strength chosen by 5-fold cross-validation
          ACROSS TRAINING SUBJECTS (group CV, from sufficient statistics), so
          the validation subjects are never used for any choice.

Evaluation, identical to the CW-5 stage-1 table: mean over the CW-4b-sync
evaluation windows (last 30 %) of corr(yhat, ECG) at lag 0, per subject.
Reference values (same windows) from eda_output/cw5_sync/diag/stage1_results.json:
oracle (per-subject ECG calibration) and the SubjectEncoder.

Usage (cluster, from progetti/):
    python3 scripts/pooled_decoder.py --data-dir ../dati/processed_cardio_sync \
        --split data/split_sync.json --eval-windows ../dati/cw5_sync/eval_windows.json \
        --fits-dir eda_output/bcg_atlas_sync/fits --stage1 eda_output/cw5_sync/diag/stage1_results.json \
        --output-dir eda_output/pooled_decoder
"""

import argparse
import glob
import json
import os

import numpy as np

LAGS = np.arange(-50, 51, 2)          # +-100 ms at 4 ms, as the per-subject decoders
STRIDE = 3                             # time subsampling for the normal equations
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1]
N_FOLDS = 5
WIN = 2500


def lagged(eeg, t_idx):
    """(len(t_idx), C*L) features X[t] = eeg[:, t + lag], channel-major like ridge_w.ravel()."""
    idx = t_idx[:, None] + LAGS[None, :]
    return eeg[:, idx].transpose(1, 0, 2).reshape(len(t_idx), -1)


def accumulate(eeg, ecg, n_fit, chunk=3000):
    lo, hi = -LAGS.min(), n_fit - LAGS.max()
    t_all = np.arange(lo, hi, STRIDE)
    D = eeg.shape[0] * len(LAGS)
    st = {"XtX": np.zeros((D, D)), "Xty": np.zeros(D), "sx": np.zeros(D), "sy": 0.0, "syy": 0.0, "n": 0}
    for a in range(0, len(t_all), chunk):
        t = t_all[a:a + chunk]
        X = lagged(eeg, t)
        y = ecg[t]
        st["XtX"] += X.T @ X; st["Xty"] += X.T @ y; st["sx"] += X.sum(0)
        st["sy"] += y.sum(); st["syy"] += (y * y).sum(); st["n"] += len(t)
    return st


def add(a, b):
    return {k: a[k] + b[k] for k in a}


def solve(st, alpha):
    """Centered ridge: returns (w, intercept)."""
    n = st["n"]
    mx, my = st["sx"] / n, st["sy"] / n
    C = st["XtX"] - n * np.outer(mx, mx)
    c = st["Xty"] - n * mx * my
    lam = alpha * np.trace(C) / len(C)
    w = np.linalg.solve(C + lam * np.eye(len(C)), c)
    return w, my - mx @ w


def corr_from_stats(w, b, st):
    """Pooled corr(Xw + b, y) on the samples summarised by st."""
    n = st["n"]
    mx, my = st["sx"] / n, st["sy"] / n
    p_mean = mx @ w + b
    cov = (w @ st["Xty"] + b * st["sy"]) / n - p_mean * my
    var_p = (w @ st["XtX"] @ w + 2 * b * (w @ st["sx"]) + n * b * b) / n - p_mean ** 2
    var_y = st["syy"] / n - my ** 2
    return float(cov / np.sqrt(max(var_p, 1e-12) * max(var_y, 1e-12)))


def window_corrs(eeg, ecg, starts, w):
    C, T = eeg.shape
    W = w.reshape(C, len(LAGS))
    out = []
    for s in starts:
        t = np.arange(s, s + WIN)
        ok = (t + LAGS.min() >= 0) & (t + LAGS.max() < T)
        X = lagged(eeg, t[ok])
        y = np.zeros(WIN); y[ok] = X @ W.ravel()
        out.append(float(np.corrcoef(y, ecg[s:s + WIN])[0, 1]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--eval-windows", required=True)
    p.add_argument("--fits-dir", required=True)
    p.add_argument("--stage1", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    split = json.load(open(a.split))
    windows = json.load(open(a.eval_windows))
    train = sorted(split["train"])
    load = lambda s: (np.load(os.path.join(a.data_dir, f"{s}_eeg.npy"), mmap_mode="r"),
                      np.load(os.path.join(a.data_dir, f"{s}_ecg.npy"), mmap_mode="r"))

    # (a) mean of the training subjects' own decoders
    Wm = np.mean([(lambda w: w / np.linalg.norm(w))(np.load(os.path.join(a.fits_dir, f"{s}.npz"))["ridge_w"]
                  .astype(np.float64).ravel()) for s in train], axis=0)

    # (b) pooled ridge, group CV over training subjects
    folds = [train[i::N_FOLDS] for i in range(N_FOLDS)]
    fold_st = []
    for k, fs in enumerate(folds):
        st = None
        for s in fs:
            eeg, ecg = load(s)
            eeg = np.asarray(eeg, dtype=np.float64); ecg = np.asarray(ecg, dtype=np.float64)
            st_s = accumulate(eeg, ecg, int(0.7 * eeg.shape[1]))
            st = st_s if st is None else add(st, st_s)
            print(f"  fold {k} {s} n={st_s['n']}", flush=True)
        fold_st.append(st)
    cv = {}
    for alpha in ALPHAS:
        rs = []
        for k in range(N_FOLDS):
            rest = None
            for j in range(N_FOLDS):
                if j != k:
                    rest = fold_st[j] if rest is None else add(rest, fold_st[j])
            w, b = solve(rest, alpha)
            rs.append(corr_from_stats(w, b, fold_st[k]))
        cv[alpha] = float(np.mean(rs))
        print(f"alpha {alpha:g}: CV corr across training-subject folds {cv[alpha]:.3f}  {np.round(rs, 3).tolist()}", flush=True)
    best = max(cv, key=cv.get)
    total = fold_st[0]
    for st in fold_st[1:]:
        total = add(total, st)
    Wp, _ = solve(total, best)
    np.savez(os.path.join(a.output_dir, "pooled_decoder.npz"), w_pooled=Wp, w_mean=Wm, lags=LAGS,
             alpha=best, cv=json.dumps({str(k): v for k, v in cv.items()}))

    # evaluation on the CW-4b-sync windows
    s1 = json.load(open(a.stage1))["per_subject"]
    res = {}
    for set_name in ("val", "trainheld"):
        res[set_name] = {}
        for sid, starts in windows[set_name].items():
            eeg, ecg = load(sid)
            eeg = np.asarray(eeg, dtype=np.float64); ecg = np.asarray(ecg, dtype=np.float64)
            ref = s1.get(set_name, {}).get(sid, {}).get("context", {}).get("60", {})
            res[set_name][sid] = {"pooled": float(np.mean(window_corrs(eeg, ecg, starts, Wp))),
                                  "mean": float(np.mean(window_corrs(eeg, ecg, starts, Wm))),
                                  "oracle": ref.get("oracle", {}).get("lag0"),
                                  "encoder": ref.get("encoder", {}).get("lag0"),
                                  "tier": split["tier"].get(sid, "?")}
        r = res[set_name]
        summ = {m: float(np.mean([v[m] for v in r.values() if v[m] is not None])) for m in ("pooled", "mean", "oracle", "encoder")}
        print(f"\n{set_name}: " + "  ".join(f"{m} {x:+.3f}" for m, x in summ.items()))
        if set_name == "val":
            for sid, v in r.items():
                print(f"  {sid} {v['tier']:<6} pooled {v['pooled']:+.3f}  mean {v['mean']:+.3f}  "
                      f"encoder {v['encoder']:+.3f}  oracle {v['oracle']:+.3f}")
    json.dump({"alpha": best, "cv": {str(k): v for k, v in cv.items()}, "results": res},
              open(os.path.join(a.output_dir, "pooled_decoder.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
