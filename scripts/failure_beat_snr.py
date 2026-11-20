"""Exploratory follow-up of failure_analysis.py (defined after seeing its results): per-beat SNR of CW-7's ŷ.

failure_analysis.py showed that the R-locked AVERAGE of ŷ peaks at the R-peak (±8 ms) in all 24 subjects, failing
ones included. Hypothesis: failing subjects differ in how much each SINGLE beat stands out.
beat SNR = (mean over beats of ŷ at the R-peak - median of the R-locked average over ±400 ms)
           / std over beats of ŷ at the R-peak  (d' of one beat; ŷ = CW-7 condition, evaluated last 30 %).
Also saves, for two example subjects, the R-locked average and 40 single beats (small npz for the figure).

Usage (cluster, from progetti/): python3 scripts/failure_beat_snr.py --output-dir eda_output/failure_analysis
"""

import argparse
import json
import os

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

FS = 500
HALF = int(0.4 * FS)
COND = {"val": "../dati/processed_cardio_sync_cw7", "test": "../dati/processed_cardio_sync_cw7_test"}
EXAMPLES = ("P047", "P010")


def beats(sid, st):
    y = np.load(f"{COND[st]}/{sid}_eeg.npy", mmap_mode="r")[0].astype(np.float64)
    rp = np.load(f"{COND[st]}/{sid}_rpeaks.npy").astype(np.int64)
    y = (y - y.mean()) / y.std()
    rp = rp[(rp - HALF >= 0) & (rp + HALF < len(y))]
    return np.stack([y[r - HALF:r + HALF + 1] for r in rp])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", default="data/split_sync.json")
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    split = json.load(open(a.split))
    fa = json.load(open(os.path.join(a.output_dir, "failure_analysis.json")))["rows"]
    out, ex = {}, {}
    for st in ("val", "test"):
        for s in split[st]:
            B = beats(s, st)
            avg = B.mean(0)
            out[s] = float((avg[HALF] - np.median(avg)) / B[:, HALF].std())
            if s in EXAMPLES:
                ex[f"{s}/avg"], ex[f"{s}/beats"] = avg, B[np.linspace(0, len(B) - 1, 40).astype(int)]
            print(s, st, fa[s]["case"], f"err {fa[s]['err_cw7_ms']:5.0f}  beat SNR {out[s]:.2f}", flush=True)
    err = np.array([fa[s]["err_cw7_ms"] for s in out])
    v = np.array(list(out.values()))
    w = err <= 50
    rho = spearmanr(v, err)
    summ = {"spearman_rho_vs_cw7_err": float(rho.statistic), "p": float(rho.pvalue),
            "auc_works_vs_fails": float(mannwhitneyu(v[w], v[~w]).statistic / (w.sum() * (~w).sum())),
            "median_works": float(np.median(v[w])), "median_fails": float(np.median(v[~w])),
            "role": "exploratory (defined after failure_analysis results)"}
    print(json.dumps(summ, indent=1))
    json.dump({"beat_snr": out, "summary": summ}, open(os.path.join(a.output_dir, "beat_snr.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.output_dir, "beat_examples.npz"), **ex)


if __name__ == "__main__":
    main()
