"""Pooled ridge decoders for one CV arm (same procedure as scripts/pooled_crossfit.py, arbitrary training list).

Inner folds = sorted(train)[i::5]; W_k = ridge on the other 4 inner folds; W_all = ridge on all training subjects;
first 70 % of each recording; ridge strength alpha fixed (0.1, chosen by the original group CV of
scripts/pooled_decoder.py — a reused hyperparameter, declared in the spec). Output npz has the keys
src.main_mixture_decoder expects: W_k, W_all, lags, alpha, folds (JSON string).

Usage (cluster): python3 scripts/cv5_crossfit.py --split ../dati/cv5/fold0/split_A.json --out ../dati/cv5/fold0/crossfit_A.npz
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from pooled_decoder import LAGS, N_FOLDS, STRIDE, add, solve  # noqa: E402

ALPHA = 0.1


def accumulate_torch(eeg, ecg, n_fit, device, chunk=3000):
    """Same sufficient statistics as pooled_decoder.accumulate (float64), with the X^T X products on `device`.

    The lagged design matrix is built on `device` with the same indexing as pooled_decoder.lagged (channel-major,
    STRIDE, chunk) and the products run there in float64, so the result equals the CPU version to rounding.
    """
    import torch
    lo, hi = -LAGS.min(), n_fit - LAGS.max()
    t_all = np.arange(lo, hi, STRIDE)
    D = eeg.shape[0] * len(LAGS)
    XtX = torch.zeros((D, D), dtype=torch.float64, device=device)
    Xty = torch.zeros(D, dtype=torch.float64, device=device)
    sx = torch.zeros(D, dtype=torch.float64, device=device)
    sy = syy = 0.0
    n = 0
    eeg_t = torch.as_tensor(np.asarray(eeg, dtype=np.float64), device=device)   # (C, T) once per subject
    ecg_t = torch.as_tensor(np.asarray(ecg, dtype=np.float64), device=device)
    lags_t = torch.as_tensor(LAGS, device=device)
    for a in range(0, len(t_all), chunk):
        t = torch.as_tensor(t_all[a:a + chunk], device=device)
        idx = t[:, None] + lags_t[None, :]                                          # same layout as pooled_decoder.lagged
        X = eeg_t[:, idx].permute(1, 0, 2).reshape(len(t), -1)
        y = ecg_t[t]
        XtX += X.T @ X
        Xty += X.T @ y
        sx += X.sum(0)
        sy += float(y.sum())
        syy += float((y * y).sum())
        n += len(t)
    return {"XtX": XtX.cpu().numpy(), "Xty": Xty.cpu().numpy(), "sx": sx.cpu().numpy(), "sy": sy, "syy": syy, "n": n}


def build_crossfit(data_dir, train, alpha=ALPHA, device=None):
    """Dict of arrays for np.savez (see module docstring)."""
    import torch
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = sorted(train)
    folds = [train[i::N_FOLDS] for i in range(N_FOLDS)]
    fold_st = []
    for fs in folds:
        st = None
        for s in fs:
            eeg = np.asarray(np.load(os.path.join(data_dir, f"{s}_eeg.npy")), dtype=np.float64)
            ecg = np.asarray(np.load(os.path.join(data_dir, f"{s}_ecg.npy")), dtype=np.float64)
            st_s = accumulate_torch(eeg, ecg, int(0.7 * eeg.shape[1]), device)
            st = st_s if st is None else add(st, st_s)
        fold_st.append(st)
    W_k = []
    for k in range(N_FOLDS):
        rest = None
        for j in range(N_FOLDS):
            if j != k:
                rest = fold_st[j] if rest is None else add(rest, fold_st[j])
        W_k.append(solve(rest, alpha)[0].reshape(128, len(LAGS)))
    all_st = None
    for st in fold_st:
        all_st = st if all_st is None else add(all_st, st)
    W_all = solve(all_st, alpha)[0].reshape(128, len(LAGS))
    return {"W_k": np.stack(W_k), "W_all": W_all, "lags": LAGS, "alpha": alpha, "folds": json.dumps(folds)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = build_crossfit(a.data_dir, json.load(open(a.split))["train"])
    np.savez(a.out, **out)
    print("saved", a.out, "folds", [len(f) for f in json.loads(out["folds"])])


if __name__ == "__main__":
    main()
