"""Follow-up (spec docs/superpowers/specs/2026-10-30-followups-linear-tracker-and-vote69.md, Experiment 1): the pooled
linear decoder + rhythm tracker through the CV pipeline (arm B).

The decoders are the fold's existing arm-B ridge decoders (../dati/cv5/fold{k}/crossfit_B.npz, scripts/cv5_crossfit.py):
W_k (without inner fold k) and W_all (all training subjects). The condition is `pooled_condition` of
src/evaluation/make_encoder_condition.py (robust scaling on the first 60 s, clip ±10).

Stages
------
yhat_cf  Out-of-sample ŷ over [0, 0.7·T) of every training subject from the W_k of the inner fold that holds it out
         (the linear analogue of scripts/crossfit_yhat_train.py) → <out-dir>/{sid}_yhat.npy + crossfit_log.json.
         Input of scripts/rhythm_tracker_fit.py.
cond     Test conditions of the fold, in the format of make_encoder_condition (split.json with the set stored as val,
         {sid}_eeg.npy (1, T'), {sid}_ecg.npy, {sid}_rpeaks.npy, condition_log.json), for src.main_eval_diffusion:
         --rhythm-params absent → ŷ of W_all over [0.7·T, T); present → ŷ over [0.7·T − CONTEXT, T) then
         enhance_series with the fitted tracker (checked: its ŷ on [0.7·T, T) equals the no-tracker ŷ).

Usage (cluster, from progetti/):
    python3 scripts/cv5_linear.py yhat_cf --crossfit ../dati/cv5/fold0/crossfit_B.npz --out-dir ../dati/cv5_linear/fold0/yhat_cf_B
    python3 scripts/cv5_linear.py cond --crossfit ../dati/cv5/fold0/crossfit_B.npz --split ../dati/cv5/fold0/split_B.json \
        [--rhythm-params eda_output/cv5_linear/fold0/B/fit.json] --output-dir ../dati/cv5_linear/fold0/cond_B_lintrk
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.evaluation.make_encoder_condition import pooled_condition  # noqa: E402
from src.models.rhythm_tracker import CONTEXT, FS, enhance_series  # noqa: E402

CONTEXT_SEC = 60.0


def load_crossfit(path):
    """W_k (5, 128, L), W_all (128, L), lags, inner folds (list of lists)."""
    z = np.load(path)
    return z["W_k"], z["W_all"], z["lags"], json.loads(str(z["folds"]))


def ctx_len(T):
    """Length of the scaling context: first 60 s, never beyond 0.7·T (as make_encoder_condition)."""
    return min(int(CONTEXT_SEC * FS), int(0.7 * T))


def yhat_train(W, lags, eeg):
    """Out-of-sample ŷ over [0, 0.7·T) of a training subject (eeg (C, T) float64)."""
    T = eeg.shape[1]
    return pooled_condition(W, lags, eeg, 0, ctx_len(T))[:int(0.7 * T)]


def condition(W, lags, eeg, rhythm=None):
    """Test condition over [0.7·T, T); with `rhythm` (tracker params) the tracker-enhanced ŷ′.

    Returns
    -------
    y : numpy.ndarray
        Condition over [0.7·T, T).
    y_plain : numpy.ndarray
        ŷ over [0.7·T, T) before the tracker (equal to y when rhythm is None).
    """
    T = eeg.shape[1]
    start, L = int(0.7 * T), ctx_len(T)
    if rhythm is None:
        y = pooled_condition(W, lags, eeg, start, L)
        return y, y
    y_ext = pooled_condition(W, lags, eeg, start - CONTEXT, L)
    return enhance_series(y_ext, CONTEXT, rhythm), y_ext[CONTEXT:]


def stage_yhat_cf(a):
    from src.data.subject_context_dataset import load_recording
    W_k, _, lags, folds = load_crossfit(a.crossfit)
    os.makedirs(a.out_dir, exist_ok=True)
    log = {}
    for k, fold in enumerate(folds):
        for sid in fold:
            rec = load_recording(a.data_dir, sid, mmap=True)
            eeg = np.asarray(rec["eeg"], dtype=np.float64)
            y = yhat_train(W_k[k], lags, eeg)
            np.save(os.path.join(a.out_dir, f"{sid}_yhat.npy"), y.astype(np.float32))
            ecg = np.asarray(rec["ecg"][:len(y)], dtype=np.float64)
            log[sid] = {"fold": k, "corr_first70": float(np.corrcoef(y, ecg)[0, 1]), "n": int(len(y))}
            print(f"{sid} fold {k} corr {log[sid]['corr_first70']:+.3f}", flush=True)
    json.dump(log, open(os.path.join(a.out_dir, "crossfit_log.json"), "w"), indent=2)
    print("mean corr", np.mean([v["corr_first70"] for v in log.values()]))


def stage_cond(a):
    from src.data.subject_context_dataset import load_recording
    _, W_all, lags, _ = load_crossfit(a.crossfit)
    rhythm = json.load(open(a.rhythm_params))["tracker"]["final"] if a.rhythm_params else None
    split = json.load(open(a.split))
    os.makedirs(a.output_dir, exist_ok=True)
    out_split = {k: v for k, v in split.items() if k not in ("train", "val", "test")}
    out_split.update(train=[], val=list(split["test"]), test=[])
    out_split["note"] = f"pooled linear (crossfit W_all {a.crossfit}) condition, set 'test' stored as val, context {CONTEXT_SEC} s"
    out_split["rhythm"] = rhythm
    json.dump(out_split, open(os.path.join(a.output_dir, "split.json"), "w"), indent=2)
    log = {}
    for sid in split["test"]:
        rec = load_recording(a.data_dir, sid, mmap=True)
        T = rec["T"]
        eeg = np.asarray(rec["eeg"], dtype=np.float64)
        y, y_plain = condition(W_all, lags, eeg, rhythm)
        if rhythm is not None:
            y_chk, _ = condition(W_all, lags, eeg, None)
            assert np.array_equal(y_chk, y_plain), f"{sid}: extended ŷ differs from the no-tracker ŷ"
        ecg = np.load(os.path.join(a.yhat_dir, f"{sid}_ecg.npy"))
        rp = np.load(os.path.join(a.yhat_dir, f"{sid}_rpeaks.npy"))
        start = int(0.7 * T)
        assert len(ecg) == len(y) == T - start, (sid, len(ecg), len(y), T - start)
        ecg_diff = float(np.abs(ecg - np.asarray(rec["ecg"][start:], dtype=np.float32)).max())
        log[sid] = {"T_segment": int(len(y)), "ecg_max_diff_vs_recording": ecg_diff,
                    "corr_segment": float(np.corrcoef(y, ecg)[0, 1]),
                    "corr_segment_before_tracker": float(np.corrcoef(y_plain, ecg)[0, 1])}
        np.save(os.path.join(a.output_dir, f"{sid}_eeg.npy"), y.astype(np.float32)[None])
        np.save(os.path.join(a.output_dir, f"{sid}_ecg.npy"), ecg)
        np.save(os.path.join(a.output_dir, f"{sid}_rpeaks.npy"), rp)
        print(f"{sid}: segment corr {log[sid]['corr_segment']:+.3f} (before tracker "
              f"{log[sid]['corr_segment_before_tracker']:+.3f})  ECG diff {ecg_diff:.1e}", flush=True)
    json.dump(log, open(os.path.join(a.output_dir, "condition_log.json"), "w"), indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=["yhat_cf", "cond"])
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--yhat-dir", default="../dati/cv5/last30", help="ECG / R-peaks of the last 30 % (as the CV)")
    p.add_argument("--crossfit", required=True)
    p.add_argument("--split", default=None)
    p.add_argument("--rhythm-params", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--output-dir", default=None)
    a = p.parse_args()
    if a.stage == "yhat_cf":
        assert a.out_dir, "--out-dir required"
        stage_yhat_cf(a)
    else:
        assert a.split and a.output_dir, "--split and --output-dir required"
        stage_cond(a)


if __name__ == "__main__":
    main()
