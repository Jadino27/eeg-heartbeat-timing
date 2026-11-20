"""Independent checks of the EEG-ECG synchronisation-offset hypothesis.

Inputs (already computed): eda_output/cw6_sync_all/sync_drift.json (QRS-field
latency per 60 s segment, scripts/cw6_sync_drift.py) and
eda_output/cw6_feasibility/feasibility.json (latency of the ECG-free slow
periodic wave c0, scripts/cw6_beat_feasibility.py).

Test 1 - co-shift of two independent cardiac components. A recording offset
shifts the whole EEG, so the slow pulse-like wave must move with the QRS field
(slope ~1) and their difference must be a physiological constant; an early
physiological event would not drag the pulse wave with it.

Test 2 - out-of-sample prediction. Offset (+ common drift) estimated on
segments fully inside the first 70 % of the recording predicts the QRS-field
latency on segments fully inside the last 30 %. A clock error is predicted to
the sample; a physiological latency would vary with heart rate etc.

Usage: python3 scripts/cw6_sync_verification.py
"""

import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMON_DRIFT_MS_PER_MIN = -1.64     # median over reliable subjects, cw6_sync_drift.py


def reliable(R):
    out = {}
    for sid, r in R.items():
        c, l, s = map(np.array, (r["centre_s"], r["lat_ms"], r["snr"]))
        ok = s >= 3
        if ok.sum() >= 3 and ok.sum() >= 0.6 * len(ok):
            fit = np.polyfit(c[ok], l[ok], 1)
            if np.median(np.abs(l[ok] - np.polyval(fit, c[ok]))) <= 10 and abs(np.median(l[ok])) < 400:
                out[sid] = (c[ok], l[ok], r["T_s"])
    return out


def main():
    R = json.load(open(os.path.join(ROOT, "eda_output/cw6_sync_all/sync_drift.json")))
    F = json.load(open(os.path.join(ROOT, "eda_output/cw6_feasibility/feasibility.json")))["offsets"]["per_subject"]
    rel = reliable(R)

    rows = [(sid, float(np.median(l)), F[f"{sid}|c0"]["offset_ms"]) for sid, (c, l, T) in rel.items()
            if F[f"{sid}|c0"]["lat_within_25ms_of_median"] >= 0.4]
    q, w = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    d = w - q
    t1 = {"n": len(rows), "pearson_r": float(pearsonr(q, w)[0]), "pearson_p": float(pearsonr(q, w)[1]),
          "spearman_rho": float(spearmanr(q, w)[0]), "slope": float(np.polyfit(q, w, 1)[0]),
          "qrs_latency_sd_ms": float(q.std()), "slow_latency_sd_ms": float(w.std()),
          "difference_median_ms": float(np.median(d)), "difference_sd_ms": float(d.std()),
          "difference_iqr_ms": np.percentile(d, [25, 75]).tolist(),
          "per_subject": {r[0]: {"qrs_ms": r[1], "slow_ms": r[2]} for r in rows}}

    errs = {"offset_plus_common_drift": [], "offset_plus_own_drift": [], "offset_only": []}
    n_subj = 0
    k = COMMON_DRIFT_MS_PER_MIN / 60
    for sid, (c, l, T) in rel.items():
        tr, te = c + 30 <= 0.7 * T, c - 30 >= 0.7 * T
        if tr.sum() < 2 or te.sum() < 1:
            continue
        n_subj += 1
        b = np.median(l[tr] - k * c[tr])
        errs["offset_plus_common_drift"] += list(l[te] - (b + k * c[te]))
        errs["offset_plus_own_drift"] += list(l[te] - np.polyval(np.polyfit(c[tr], l[tr], 1), c[te]))
        errs["offset_only"] += list(l[te] - np.median(l[tr]))
    t2 = {"n_subjects": n_subj}
    for name, e in errs.items():
        a = np.abs(e)
        t2[name] = {"n_segments": len(a), "median_abs_ms": float(np.median(a)),
                    "p95_abs_ms": float(np.percentile(a, 95)), "max_abs_ms": float(a.max())}

    out = {"test1_coshift": t1, "test2_prediction": t2}
    json.dump(out, open(os.path.join(ROOT, "eda_output/cw6_sync_all/sync_verification.json"), "w"), indent=2)
    print(f"Test 1 (n={t1['n']}): r={t1['pearson_r']:.2f} (p={t1['pearson_p']:.1e}), slope={t1['slope']:.2f}, "
          f"slow-QRS median {t1['difference_median_ms']:.0f} ms (SD {t1['difference_sd_ms']:.0f})")
    for name in errs:
        v = t2[name]
        print(f"Test 2 {name:<26} subj={n_subj} seg={v['n_segments']} median {v['median_abs_ms']:.1f} ms, "
              f"p95 {v['p95_abs_ms']:.1f}, max {v['max_abs_ms']:.0f}")


if __name__ == "__main__":
    main()
