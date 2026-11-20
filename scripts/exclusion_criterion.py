"""A-priori exclusion criterion for the subject-wise CV: per-beat SNR (d′) of an out-of-sample CW-7 ŷ on the FIRST 70 %
of each recording (never the evaluated last 30 %), for all 69 subjects of data/split_sync.json.

ŷ is out-of-sample for every subject: training subjects use the cross-fitted ŷ (CW-7 CV model of the fold that excluded
them, ../dati/cw7_crossfit_yhat), validation/test subjects use the final CW-7 (trained on the 45 training subjects only),
computed exactly like the stage-2 condition (mixture_condition, 60-s context statistics) over the whole recording and cut
at 0.7·T. d′ = (mean ŷ at R - median of the R-locked average over ±400 ms) / std over beats of ŷ at R (the same definition
as scripts/failure_beat_snr.py). No evaluation result is read.

Usage (cluster, from progetti/):
    python3 scripts/exclusion_criterion.py --out eda_output/exclusion/criterion.json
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

FS = 500
HALF = int(0.4 * FS)


def beat_dprime(y, rp):
    """Per-beat d′ of y at the R-peaks rp (absolute indices inside y); NaN if fewer than 10 beats."""
    rp = rp[(rp - HALF >= 0) & (rp + HALF < len(y))]
    if len(rp) < 10:
        return float("nan")
    y = (y - y.mean()) / (y.std() + 1e-12)
    B = np.stack([y[r - HALF:r + HALF + 1] for r in rp])
    avg = B.mean(0)
    return float((avg[HALF] - np.median(avg)) / (B[:, HALF].std() + 1e-12))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--split", default="data/split_sync.json")
    p.add_argument("--crossfit-dir", default="../dati/cw7_crossfit_yhat")
    p.add_argument("--final", default="checkpoints/cw7/final/best_mixture_decoder.pth")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    split = json.load(open(a.split))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(a.final, device)
    out = {}
    for st in ("train", "val", "test"):
        for sid in split[st]:
            rec = load_recording(a.data_dir, sid, mmap=True)
            end = int(0.7 * rec["T"])
            if st == "train":
                y = np.load(os.path.join(a.crossfit_dir, f"{sid}_yhat.npy")).astype(np.float64)
            else:
                eeg = np.asarray(rec["eeg"], dtype=np.float32)
                y = mixture_condition(model, eeg, 0, min(60 * FS, end), device)[:end]
            rp = np.asarray(rec["rpeaks"], dtype=np.int64)
            rp = rp[(rp >= 60 * FS) & (rp < end)]          # skip the 60-s scaling context
            out[sid] = {"set": st, "dprime_first70": beat_dprime(y, rp), "n_beats": int(len(rp))}
            print(sid, st, f"{out[sid]['dprime_first70']:.2f}", flush=True)
    v = np.array([x["dprime_first70"] for x in out.values()])
    summ = {f"n_below_{t}": int(np.sum(v < t)) for t in (0.5, 0.75, 1.0, 1.25)}
    summ["quantiles"] = np.nanquantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
    print(json.dumps(summ, indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"subjects": out, "summary": summ}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
