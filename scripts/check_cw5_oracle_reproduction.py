"""
Check that apply_condition + oracle parameters reproduce the CW-4b condition
files (dati/processed_cardio_yhat) on the evaluation windows, and that the
oracle corr(yhat, ECG) means match CW-4b (0.174 val / 0.141 test).

Usage (cluster):
    python3 scripts/check_cw5_oracle_reproduction.py --cardio-dir ../dati/processed_cardio \
        --yhat-dir ../dati/processed_cardio_yhat --params-dir ../dati/cw5/oracle_params \
        --eval-windows ../dati/cw5/eval_windows.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.subject_context_dataset import load_recording, build_eval_item  # noqa: E402
from src.models.subject_encoder import apply_condition  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cardio-dir", required=True)
    p.add_argument("--yhat-dir", required=True)
    p.add_argument("--params-dir", required=True)
    p.add_argument("--eval-windows", required=True)
    args = p.parse_args()
    windows = json.load(open(args.eval_windows))
    for split in ("val", "test"):
        max_err, corrs = 0.0, []
        for sid, starts in windows[split].items():
            rec = load_recording(args.cardio_dir, sid, mmap=True)
            item = build_eval_item(rec, starts, context_sec=60)
            P = np.load(os.path.join(args.params_dir, f"{sid}.npz"))
            stats = tuple(torch.tensor([float(P[k])], dtype=torch.float64) for k in ("z_med", "z_iqr", "y_med", "y_iqr"))
            y = apply_condition(torch.tensor(P["s"])[None], torch.tensor(P["w"])[None],
                                torch.tensor(item["win"], dtype=torch.float64)[None], None,
                                valid=torch.tensor(item["valid"])[None], stats=stats)[0].numpy()
            seg = np.load(os.path.join(args.yhat_dir, f"{sid}_eeg.npy"))[0]
            seg0 = int(0.7 * rec["T"])
            for i, a in enumerate(starts):
                ref = seg[a - seg0:a - seg0 + 2500]
                max_err = max(max_err, float(np.abs(y[i] - ref).max()))
            corrs.append(np.mean([np.corrcoef(y[i], item["ecg"][i])[0, 1] for i in range(len(starts))]))
        print(f"{split}: max |yhat - file| = {max_err:.2e}   mean corr(yhat, ECG) = {np.mean(corrs):.3f}")
        assert max_err < 1e-3, "oracle reproduction failed"


if __name__ == "__main__":
    main()
