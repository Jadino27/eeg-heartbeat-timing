"""
Map the CW-4b evaluation windows to absolute positions in the 128-channel
recordings, so CW-5 stage 1 is evaluated on exactly the same 5 s windows.

    start_abs = int(0.7 * T) + start_segment

Output JSON: {"val": {sid: [start_abs, ...]}, "test": {...}, "trainheld": {...}}.
Check: the ECG at start_abs in processed_cardio equals the ECG of the CW-4b
window (same preprocessing; verified 2026-10-13).

Usage (cluster):
    python3 scripts/make_cw5_eval_windows.py --cardio-dir ../dati/processed_cardio \
        --yhat-dir ../dati/processed_cardio_yhat --trainheld-dir ../dati/processed_cardio_yhat_trainheld \
        --output ../dati/cw5/eval_windows.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.dataset import CardioDataset  # noqa: E402
from src.main_eval_diffusion import sample_deterministic_windows  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cardio-dir", required=True)
    p.add_argument("--yhat-dir", required=True)
    p.add_argument("--trainheld-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n-windows", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out, max_err = {}, 0.0
    for name, d, split in (("val", args.yhat_dir, "val"), ("test", args.yhat_dir, "test"),
                           ("trainheld", args.trainheld_dir, "val")):
        ds = CardioDataset(d, split, load_eeg=True)
        out[name] = {}
        for idx, sid in enumerate(ds.subjects):
            ecg_full = np.load(os.path.join(args.cardio_dir, f"{sid}_ecg.npy"), mmap_mode="r")
            T = min(np.load(os.path.join(args.cardio_dir, f"{sid}_eeg.npy"), mmap_mode="r").shape[1], len(ecg_full))
            seg0 = int(0.7 * T)
            starts = []
            for _, ecg_win, _, start in sample_deterministic_windows(ds, idx, args.n_windows, args.seed):
                a = seg0 + int(start)
                max_err = max(max_err, float(np.abs(np.asarray(ecg_full[a:a + 2500]) - ecg_win.numpy()).max()))
                starts.append(a)
            out[name][sid] = starts
        print(f"{name}: {len(out[name])} subjects")
    print(f"max |ECG(processed_cardio) - ECG(CW-4b window)| = {max_err:.2e}")
    assert max_err < 1e-5, "window mapping does not land on the same ECG samples"
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
