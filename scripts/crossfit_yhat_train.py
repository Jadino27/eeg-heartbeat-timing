"""Out-of-fold CW-7 ŷ over the first 70 % of every training subject (rhythm tracker fit data).

Subject in fold k → the CW-7 CV model trained without fold k (checkpoints/cw7/K4_s0_f{k}, same configuration
as the final CW-7). ŷ is computed exactly like the stage-2 condition (`mixture_condition`: whole recording,
robust statistics of the first 60 s, clip ±10) and saved for [0, 0.7·T).

Output: <out-dir>/{sid}_yhat.npy (float32) and crossfit_log.json (fold, corr with the ECG over the first 70 %).
Usage (cluster, from progetti/):
    python3 scripts/crossfit_yhat_train.py --out-dir ../dati/cw7_crossfit_yhat
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.subject_context_dataset import load_recording  # noqa: E402
from src.evaluation.eval_mixture_decoder import load_model  # noqa: E402
from src.evaluation.make_encoder_condition import mixture_condition  # noqa: E402
from src.models.mixture_decoder import FS  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--crossfit", default="../dati/processed_cardio_sync_pooledcf/crossfit_decoders.npz")
    p.add_argument("--cv-root", default="checkpoints/cw7")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = json.loads(str(np.load(a.crossfit)["folds"]))
    log = {}
    for k, fold in enumerate(folds):
        run = os.path.join(a.cv_root, f"K4_s0_f{k}")
        held = json.load(open(os.path.join(run, "heldout.json")))["heldout_subjects"]
        assert sorted(held) == sorted(fold), f"{run} was not trained without fold {k}"
        model, _ = load_model(os.path.join(run, "best_mixture_decoder.pth"), device)
        for sid in fold:
            rec = load_recording(a.data_dir, sid, mmap=True)
            T = rec["T"]
            end = int(0.7 * T)
            eeg = np.asarray(rec["eeg"], dtype=np.float32)
            L = min(int(60 * FS), end)
            y = mixture_condition(model, eeg, 0, L, device)[:end]
            np.save(os.path.join(a.out_dir, f"{sid}_yhat.npy"), y.astype(np.float32))
            ecg = np.asarray(rec["ecg"][:end], dtype=np.float64)
            log[sid] = {"fold": k, "corr_first70": float(np.corrcoef(y, ecg)[0, 1]), "n": int(end)}
            print(f"{sid} fold {k} corr {log[sid]['corr_first70']:+.3f}", flush=True)
    json.dump(log, open(os.path.join(a.out_dir, "crossfit_log.json"), "w"), indent=2)
    print("mean corr", np.mean([v["corr_first70"] for v in log.values()]))


if __name__ == "__main__":
    main()
