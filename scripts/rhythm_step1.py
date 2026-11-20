"""Rhythm tracker step 1 (validation): ŷ / ŷ′ peak score and corr on the generator's 20 deterministic windows.

For each condition directory (same format as processed_cardio_sync_cw7), the windows are those of
`main_eval_diffusion.sample_deterministic_windows(dataset, i, 20, seed 42)`, i.e. exactly the windows the
generator evaluation uses. Also saves, for P047 and P010, window 0 of every variant (ŷ, R-peaks) for the figure.

Block-boundary diagnostic: ŷ′ is built in 5-s blocks starting at the beginning of the condition file, so a
generator window usually straddles a block edge. For every beat with |argmax error| > 50 ms, we record whether
the wrong argmax lies within ±25 samples of a block edge; by chance this happens for about 50 / 2500 = 2 % of them.
A much larger fraction would mean that the edges themselves create spurious peaks.

Usage (cluster, from progetti/):
    python3 scripts/rhythm_step1.py --variants cw7=../dati/processed_cardio_sync_cw7 \
        tracker=../dati/processed_cardio_sync_rhythm comb=../dati/processed_cardio_sync_rhythm_comb \
        --out eda_output/rhythm/step1.json
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.dataset import CardioDataset  # noqa: E402
from src.main_eval_diffusion import sample_deterministic_windows  # noqa: E402
from src.models.rhythm_tracker import BLOCK  # noqa: E402
from src.training.peak_loss import beat_errors_ms, peak_score  # noqa: E402

EXAMPLES = ("P047", "P010")
EDGE = 25


def wrong_near_edge(cond, rp, starts):
    """(# wrong beats whose argmax is within EDGE samples of a block edge, # wrong beats)."""
    near = wrong = 0
    for c, r, st in zip(cond, rp, starts):
        r = np.asarray(r)
        err = np.asarray(beat_errors_ms(c, r))
        if len(err) == 0:
            continue
        est = r[1:-1] + np.round(err * 500 / 1000).astype(int) + st      # absolute position in the condition file
        bad = np.abs(err) > 50
        d = np.minimum(est % BLOCK, BLOCK - est % BLOCK)
        near += int((bad & (d <= EDGE)).sum())
        wrong += int(bad.sum())
    return near, wrong


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variants", nargs="+", required=True, help="name=condition_dir")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res, ex = {}, {}
    for item in a.variants:
        name, d = item.split("=", 1)
        if not os.path.isdir(d):
            print(f"skip {name}: {d} missing")
            continue
        ds = CardioDataset(d, "val", load_eeg=True)
        per = {}
        for i, sid in enumerate(ds.subjects):
            W = sample_deterministic_windows(ds, i, 20, 42)
            cond = [w[0][0, 0].numpy() for w in W]
            ecg = [w[1].numpy() for w in W]
            rp = [np.asarray(w[2]) for w in W]
            near, wrong = wrong_near_edge(cond, rp, [int(w[3]) for w in W])
            per[sid] = {"peak50": peak_score(cond, rp),
                        "corr": float(np.nanmean([np.corrcoef(c, e)[0, 1] for c, e in zip(cond, ecg)])),
                        "wrong_near_edge": near, "wrong": wrong}
            if sid in EXAMPLES:
                ex[f"{name}/{sid}/cond"], ex[f"{sid}/rpeaks"], ex[f"{sid}/ecg"] = cond[0], rp[0], ecg[0]
        res[name] = {"per_subject": per, "mean_peak50": float(np.nanmean([v["peak50"] for v in per.values()])),
                     "mean_corr": float(np.nanmean([v["corr"] for v in per.values()])),
                     "frac_wrong_near_edge": sum(v["wrong_near_edge"] for v in per.values())
                     / max(1, sum(v["wrong"] for v in per.values()))}
        print(f"{name:<8} ŷ beats ≤50 ms {100 * res[name]['mean_peak50']:5.1f} %  corr {res[name]['mean_corr']:.3f}  "
              f"wrong beats at a block edge {100 * res[name]['frac_wrong_near_edge']:.1f} % (chance ≈ 2 %)")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    np.savez_compressed(os.path.join(os.path.dirname(a.out), "examples.npz"), **ex)


if __name__ == "__main__":
    main()
