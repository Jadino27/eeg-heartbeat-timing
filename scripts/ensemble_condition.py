"""Ensemble condition for the generator (option 1, no retraining; pre-registration in EXPERIMENTS_CARDIOWAVE.md,
"Ensemble condition for the generator").

For the included test subjects of one CV fold: the condition is the mean of the tracked estimates ŷ′ of the fold's
5 inner arm-A CW-7 models (the vote members of Activity 2b), from the cached ŷ of scripts/cv5_cw7_vote.py
(../dati/cv5_vote/yhat/{sid}.npz, ŷ from 0.7·T − CONTEXT with 60-s scaling) and the fold's arm-A tracker parameters.
Output in the format of make_encoder_condition (split.json with the set stored as val, {sid}_eeg.npy (1, T'),
{sid}_ecg.npy, {sid}_rpeaks.npy, condition_log.json), for src.main_eval_diffusion.

Check (stop on failure): the tracked ŷ′ of the fold's final arm-A model equals the stored CV condition cond_A_trk.
Usage (cluster, from progetti/):
    python3 scripts/ensemble_condition.py --fold 0 --output-dir ../dati/ensemble_cond/fold0
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.models.rhythm_tracker import CONTEXT, enhance_series  # noqa: E402

YHAT = "../dati/cv5_vote/yhat"
MEMBERS = [f"K4_s0_f{i}" for i in range(5)]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    ref_dir = f"../dati/cv5/fold{a.fold}/cond_A_trk"
    rhythm = json.load(open(f"eda_output/cv5/fold{a.fold}/A/fit.json"))["tracker"]["final"]
    split = json.load(open(os.path.join(ref_dir, "split.json")))
    os.makedirs(a.output_dir, exist_ok=True)
    split["note"] = f"mean of the tracked ŷ′ of the 5 inner arm-A CW-7 models (fold {a.fold}); set stored as val"
    json.dump(split, open(os.path.join(a.output_dir, "split.json"), "w"), indent=2)
    log = {}
    for sid in split["val"]:
        z = np.load(os.path.join(YHAT, f"{sid}.npz"))
        assert int(z["fold"]) == a.fold, (sid, int(z["fold"]), a.fold)
        ref = np.load(os.path.join(ref_dir, f"{sid}_eeg.npy"))[0]
        final = enhance_series(np.asarray(z["final"], dtype=np.float64), CONTEXT, rhythm)
        diff = float(np.abs(final - ref).max())
        assert final.shape == ref.shape and diff < 1e-4, (sid, "final model check", final.shape, ref.shape, diff)
        members = np.stack([enhance_series(np.asarray(z[n], dtype=np.float64), CONTEXT, rhythm) for n in MEMBERS])
        cond = members.mean(0)
        ecg = np.load(os.path.join(ref_dir, f"{sid}_ecg.npy"))
        np.save(os.path.join(a.output_dir, f"{sid}_eeg.npy"), cond.astype(np.float32)[None])
        for f in ("ecg", "rpeaks"):
            shutil.copy(os.path.join(ref_dir, f"{sid}_{f}.npy"), os.path.join(a.output_dir, f"{sid}_{f}.npy"))
        log[sid] = {"final_check_max_diff": diff,
                    "corr_ensemble": float(np.corrcoef(cond, ecg)[0, 1]),
                    "corr_final": float(np.corrcoef(ref, ecg)[0, 1]),
                    "corr_members": [float(np.corrcoef(m, ecg)[0, 1]) for m in members]}
        print(f"{sid}: corr ensemble {log[sid]['corr_ensemble']:+.3f}  final {log[sid]['corr_final']:+.3f}  "
              f"check {diff:.1e}", flush=True)
    json.dump(log, open(os.path.join(a.output_dir, "condition_log.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
