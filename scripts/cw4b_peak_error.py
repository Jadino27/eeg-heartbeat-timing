"""R-peak timing error of CW-4b generated ECG (supervisor's metric, 2026-10-14).

Primary performance measure: the time difference between the estimated
R-peak and the real one, instead of Pearson correlation.

Method (detector-free, one estimate per real beat)
--------------------------------------------------
For every annotated R-peak r_j in a window, the beat interval is bounded by
the midpoints to its neighbours, [(r_{j-1}+r_j)/2, (r_j+r_{j+1})/2]. Beats
whose interval is not fully inside the window (first and last) are skipped.
The estimated peak is the argmax of the generated ECG inside that interval;
the error is (estimated - real) in ms.

This avoids the threshold detector, which also produces spurious peaks on the
true ECG (tall T waves), see cw4b_waveform_analysis.py.

References computed on the same beats:
  cfg 0      generation without EEG -> chance level (~RR/4 expected |error|)
  true-ECG   argmax of the real ECG -> sanity check (should be ~0 ms)

Secondary (detector-based, reported in the JSON only): for each real R-peak,
distance to the nearest peak found by detect_rpeaks in the generated ECG.

Usage
-----
python3 scripts/cw4b_peak_error.py \
    --samples cluster_results/cw4b_oracle_samples/samples_val.npz \
              cluster_results/cw4b_oracle_samples/samples_test.npz \
              cluster_results/cw4b_oracle_trainheld_samples/samples_val.npz \
    --labels unseen-val unseen-test heldout-train \
    --split data/split_tiered.json
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.evaluation.evaluate_cardio import detect_rpeaks  # noqa: E402
from cw4b_waveform_analysis import load_samples  # noqa: E402

FS = 500
TOLS_MS = (25, 50, 100)


def beat_errors(signal, rpeaks):
    """Signed error (ms) of argmax(signal) within each interior beat interval."""
    errs = []
    for j in range(1, len(rpeaks) - 1):
        lo = (rpeaks[j - 1] + rpeaks[j]) // 2
        hi = (rpeaks[j] + rpeaks[j + 1]) // 2
        est = lo + int(np.argmax(signal[lo:hi]))
        errs.append((est - rpeaks[j]) / FS * 1000.0)
    return errs


def detector_errors(signal, rpeaks):
    """|distance| (ms) from each interior real R-peak to the nearest detected peak."""
    det = detect_rpeaks(signal, FS)
    if len(det) == 0:
        return [np.nan] * max(len(rpeaks) - 2, 0)
    return [float(np.min(np.abs(det - r))) / FS * 1000.0 for r in rpeaks[1:-1]]


def stats(errs):
    e = np.asarray(errs, dtype=float)
    e = e[np.isfinite(e)]
    if len(e) == 0:
        return {"n_beats": 0}
    a = np.abs(e)
    out = {"n_beats": int(len(e)),
           "median_abs_ms": round(float(np.median(a)), 1),
           "mean_abs_ms": round(float(np.mean(a)), 1),
           "median_signed_ms": round(float(np.median(e)), 1)}
    for t in TOLS_MS:
        out[f"frac_within_{t}ms"] = round(float(np.mean(a <= t)), 3)
    return out


def analyse(samples, tiers, label):
    """Returns {(sid, cfg): {"beat": [...], "det": [...]}} plus tier map."""
    per = {}
    for sid, v in samples.items():
        for w, rp in enumerate(v["rpeaks_list"]):
            rp = np.asarray(rp)
            if len(rp) < 3:
                continue
            sigs = dict(v["gen"])
            sigs["true-ECG"] = v["ecg"]
            for cfg, arr in sigs.items():
                d = per.setdefault((label, sid, cfg), {"beat": [], "det": [], "tier": tiers.get(sid, "?")})
                d["beat"] += beat_errors(arr[w], rp)
                d["det"] += detector_errors(arr[w], rp)
    return per


def main():
    p = argparse.ArgumentParser(description="CW-4b R-peak timing error")
    p.add_argument("--samples", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--split", required=True, help="split json with a 'tier' map")
    p.add_argument("--output-dir", default="eda_output/cw4b_peak_error")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.split) as f:
        tiers = json.load(f)["tier"]

    per = {}
    for path, label in zip(args.samples, args.labels):
        per.update(analyse(load_samples(path), tiers, label))

    by_subject, pooled = {}, {}
    for (label, sid, cfg), d in per.items():
        s = stats(d["beat"])
        s["tier"] = d["tier"]
        s["detector"] = stats(d["det"])
        by_subject[f"{label}|{sid}|cfg{cfg}"] = s
        keys = [(label, "all", cfg), (label, d["tier"], cfg)]
        if d["tier"] in ("top", "strong"):
            keys.append((label, "top+strong", cfg))
        for key in keys:
            pooled.setdefault(key, {"beat": [], "subj_median": []})
            pooled[key]["beat"] += d["beat"]
            if s["n_beats"]:
                pooled[key]["subj_median"].append(s["median_abs_ms"])

    summary = {}
    for (label, tier, cfg), d in sorted(pooled.items()):
        s = stats(d["beat"])
        s["n_subjects"] = len(d["subj_median"])
        s["median_of_subject_medians_ms"] = round(float(np.median(d["subj_median"])), 1)
        summary[f"{label}|{tier}|cfg{cfg}"] = s

    with open(os.path.join(args.output_dir, "peak_error.json"), "w") as f:
        json.dump({"method": __doc__.split("Usage")[0].strip(), "summary": summary,
                   "by_subject": by_subject}, f, indent=2)

    hdr = f"{'set|tier|cfg':<32}{'subj':>5}{'beats':>7}{'med|e|':>8}{'mean|e|':>8}{'bias':>7}" + \
          "".join(f"{'≤' + str(t):>7}" for t in TOLS_MS)
    print(hdr)
    for k, s in summary.items():
        print(f"{k:<32}{s['n_subjects']:>5}{s['n_beats']:>7}{s['median_abs_ms']:>8.1f}{s['mean_abs_ms']:>8.1f}"
              f"{s['median_signed_ms']:>7.1f}" + "".join(f"{s[f'frac_within_{t}ms']:>7.2f}" for t in TOLS_MS))
    cfgs = sorted({k.rsplit("|cfg", 1)[1] for k in by_subject if not k.endswith("true-ECG")})
    print(f"\nPer subject (median |error| ms, frac <=50 ms) for cfg {', '.join(cfgs)}:")
    for label in args.labels:
        sids = sorted({k.split("|")[1] for k in by_subject if k.startswith(label + "|")})
        for sid in sids:
            parts = [f"cfg{c} {by_subject[f'{label}|{sid}|cfg{c}']['median_abs_ms']:>6.1f} ms "
                     f"({by_subject[f'{label}|{sid}|cfg{c}']['frac_within_50ms']:.2f})"
                     for c in cfgs if f"{label}|{sid}|cfg{c}" in by_subject]
            print(f"  {label:<14}{sid} {by_subject[f'{label}|{sid}|cfgtrue-ECG']['tier']:<7} " + "   ".join(parts))
    print(f"\nSaved to {args.output_dir}/peak_error.json")


if __name__ == "__main__":
    main()
