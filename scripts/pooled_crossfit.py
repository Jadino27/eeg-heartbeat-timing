"""Proposal A: generator training data with CROSS-FITTED pooled (shared) decoder conditions.

The generator must be trained on the kind of condition it receives at use time:
the shared EEG->ECG decoder applied to a subject it has never seen. For training
subjects that requires cross-fitting: the 45 training subjects are split into the
same 5 folds as scripts/pooled_decoder.py (sorted ids, fold k = train[k::5]); the
decoder W_k is fitted on the other 4 folds (first 70 % of each recording, ridge
strength = the one chosen by the group CV of pooled_decoder.py) and gives the
condition of the subjects in fold k. Val/test subjects use the decoder fitted on
all training subjects (eda_output/pooled_decoder/pooled_decoder.npz), as at use time.

Condition = shared decoder output, robust-scaled with its statistics over the first
`context_sec` of the recording, clipped at +-10 (src.evaluation.make_encoder_condition
.pooled_condition) — EEG only.

Output (same layout as processed_cardio_sync_yhat, so src.main_diffusion runs unchanged):
  <output-dir>/            train subjects: first 70 %; val/test subjects: last 30 %
  <heldout-dir>/           train subjects: last 30 % (within-subject evaluation)
  <output-dir>/crossfit_decoders.npz, crossfit_log.json

Usage (cluster, from progetti/):
    python3 scripts/pooled_crossfit.py --data-dir ../dati/processed_cardio_sync --split data/split_sync.json \
        --pooled-dir eda_output/pooled_decoder --output-dir ../dati/processed_cardio_sync_pooledcf \
        --heldout-dir ../dati/processed_cardio_sync_pooledcf_trainheld
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from pooled_decoder import LAGS, N_FOLDS, accumulate, add, solve  # noqa: E402
from src.evaluation.make_encoder_condition import pooled_condition  # noqa: E402

FS = 500


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--pooled-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--heldout-dir", required=True)
    p.add_argument("--context-sec", type=float, default=60.0)
    p.add_argument("--check-dir", default="../dati/processed_cardio_sync_pooled",
                   help="val conditions built by make_encoder_condition --method pooled (must match)")
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    os.makedirs(a.heldout_dir, exist_ok=True)
    split = json.load(open(a.split))
    pz = np.load(os.path.join(a.pooled_dir, "pooled_decoder.npz"))
    alpha = float(pz["alpha"])
    assert np.array_equal(pz["lags"], LAGS)
    W_all = pz["w_pooled"].reshape(128, len(LAGS))
    train = sorted(split["train"])
    folds = [train[i::N_FOLDS] for i in range(N_FOLDS)]
    load = lambda s: (np.asarray(np.load(os.path.join(a.data_dir, f"{s}_eeg.npy")), dtype=np.float64),
                      np.asarray(np.load(os.path.join(a.data_dir, f"{s}_ecg.npy")), dtype=np.float64),
                      np.load(os.path.join(a.data_dir, f"{s}_rpeaks.npy")))

    # 1. per-fold sufficient statistics, then W_k without fold k
    fold_st = []
    for k, fs in enumerate(folds):
        st = None
        for s in fs:
            eeg, ecg, _ = load(s)
            st_s = accumulate(eeg, ecg, int(0.7 * eeg.shape[1]))
            st = st_s if st is None else add(st, st_s)
        fold_st.append(st)
        print(f"fold {k}: {len(fs)} subjects accumulated", flush=True)
    W_k = []
    for k in range(N_FOLDS):
        rest = None
        for j in range(N_FOLDS):
            if j != k:
                rest = fold_st[j] if rest is None else add(rest, fold_st[j])
        w, _ = solve(rest, alpha)
        W_k.append(w.reshape(128, len(LAGS)))
    np.savez(os.path.join(a.output_dir, "crossfit_decoders.npz"), W_k=np.stack(W_k), W_all=W_all, lags=LAGS,
             alpha=alpha, folds=json.dumps(folds))
    del fold_st

    # 2. conditions
    json.dump(split, open(os.path.join(a.output_dir, "split.json"), "w"), indent=2)
    held_split = {k: v for k, v in split.items() if k not in ("train", "val", "test")}
    held_split.update(train=[], val=list(split["train"]), test=[],
                      note="train subjects, last 30 % (not seen in training); cross-fitted pooled condition")
    json.dump(held_split, open(os.path.join(a.heldout_dir, "split.json"), "w"), indent=2)
    fold_of = {s: k for k, fs in enumerate(folds) for s in fs}
    log = {}
    for s in split["train"] + split["val"] + split["test"]:
        eeg, ecg, rp = load(s)
        T = eeg.shape[1]
        L = min(int(a.context_sec * FS), int(0.7 * T))
        W = W_k[fold_of[s]] if s in fold_of else W_all
        y = pooled_condition(W, LAGS, eeg, 0, L).astype(np.float32)
        cut = int(0.7 * T)
        parts = []
        if s in fold_of:
            parts.append((a.output_dir, 0, cut))
            parts.append((a.heldout_dir, cut, T))
        else:
            parts.append((a.output_dir, cut, T))
        for d, lo, hi in parts:
            r = rp[(rp >= lo) & (rp < hi)] - lo
            np.save(os.path.join(d, f"{s}_eeg.npy"), y[lo:hi][None])
            np.save(os.path.join(d, f"{s}_ecg.npy"), ecg[lo:hi].astype(np.float32))
            np.save(os.path.join(d, f"{s}_rpeaks.npy"), r.astype(np.int32))
        entry = {"fold": fold_of.get(s), "corr_first70": float(np.corrcoef(y[:cut], ecg[:cut])[0, 1]),
                 "corr_last30": float(np.corrcoef(y[cut:], ecg[cut:])[0, 1])}
        if s in split["val"] and os.path.exists(os.path.join(a.check_dir, f"{s}_eeg.npy")):
            ref = np.load(os.path.join(a.check_dir, f"{s}_eeg.npy"))[0]
            entry["max_abs_diff_vs_stage2_condition"] = float(np.abs(ref - y[cut:]).max())
        log[s] = entry
        print(s, entry, flush=True)
    json.dump(log, open(os.path.join(a.output_dir, "crossfit_log.json"), "w"), indent=2)
    for name, ids in (("train (cross-fitted)", split["train"]), ("val", split["val"])):
        print(f"{name}: corr last 30 % mean {np.mean([log[s]['corr_last30'] for s in ids]):+.3f}")


if __name__ == "__main__":
    main()
