"""Single-split score of the conditions themselves (no generator), validation and held-out test, with a time-shift
chance level.

Why: the diffusion generator moves to the appendix (supervisor, 2026-11-19), so the single-split results of the
thesis (Table 5.1 validation, Table 5.4 test) must be measured on the decoder estimates: ŷ of the shared linear
decoder and of CW-7, ŷ′ of CW-7 + rhythm tracker, and the per-subject ECG-calibrated estimate ŷ^cal (oracle).
The test conditions are those of the declared test runs of 2026-10-18 (scripts/cluster/final_test*.sh); no model,
parameter or condition is recomputed, only the readout changes (argmax of the condition instead of argmax of the
ECG generated from it). This is the third declared use of the test set.

Scoring and chance: as scripts/cv5_condition_score.py (same function), with the windows of the single-split
evaluation (sample_deterministic_windows(ds, i, 20, seed 42), seeded by list position: --window-seed-mode index).

Checks (stop on failure): the subjects of each directory are the expected set of data/split_sync.json; the number of
scored beats per subject equals that of the generated-ECG score of the same run (same windows, same beats).

Usage (cluster, from progetti/):
    python3 scripts/split_condition_score.py --out eda_output/split_condition/split_condition_score.json
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.data.dataset import CardioDataset  # noqa: E402
from cv5_condition_score import FLOOR_MS, score_subject  # noqa: E402

D = "../dati"
G = "eda_output/final_test"
# name -> (set, condition dir, split inside the dir, generated-ECG score file, its label, guidance scale of the run)
RUNS = {
    "val|pooled": ("val", f"{D}/processed_cardio_sync_pooled", "val", f"{G}/val_pooled", "unseen-val", "3.0"),
    "val|cw7": ("val", f"{D}/processed_cardio_sync_cw7", "val", f"{G}/val_cw7", "unseen-val", "3.0"),
    "val|trk": ("val", f"{D}/processed_cardio_sync_rhythm", "val", f"{G}/val_tracker", "unseen-val", "1.0"),
    "val|oracle": ("val", f"{D}/processed_cardio_sync_yhat", "val", f"{G}/val_oracle", "unseen-val", "3.0"),
    "test|pooled": ("test", f"{D}/processed_cardio_sync_pooled_test", "val", f"{G}/test_pooled", "unseen-test", "3.0"),
    "test|cw7": ("test", f"{D}/processed_cardio_sync_cw7_test", "val", f"{G}/test_cw7", "unseen-test", "3.0"),
    "test|trk": ("test", f"{D}/processed_cardio_sync_rhythm_test", "val", f"{G}/test_tracker", "unseen-test", "1.0"),
    "test|oracle": ("test", f"{D}/processed_cardio_sync_yhat", "test", f"{G}/test_oracle", "unseen-test", "3.0"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split-file", default="data/split_sync.json")
    p.add_argument("--exclusion", default="data/exclusion.json")
    p.add_argument("--runs", nargs="+", default=list(RUNS))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    split = json.load(open(a.split_file))
    excluded = set(json.load(open(a.exclusion))["excluded"])
    out = {"method": __doc__, "config": vars(a), "runs": {k: RUNS[k] for k in a.runs}, "results": {}}
    for name in a.runs:
        st, d, sp, gdir, label, cfg = RUNS[name]
        ds = CardioDataset(d, sp, load_eeg=True)
        assert set(ds.subjects) == set(split[st]), f"{d} ({sp}): {sorted(ds.subjects)} != {st} of {a.split_file}"
        P = json.load(open(os.path.join(gdir, "peak_error.json")))["by_subject"]
        rows = {}
        for i, sid in enumerate(ds.subjects):
            r = score_subject(ds, i, np.random.default_rng([a.seed, int(sid.lstrip("P"))]), sid_seed=False)
            g = P[f"{label}|{sid}|cfg{cfg}"]
            assert r["n_beats"] == g["n_beats"], f"{name} {sid}: {r['n_beats']} beats, generator {g['n_beats']}"
            r.update(gen_frac_within_50ms=g["frac_within_50ms"], gen_median_abs_ms=g["median_abs_ms"],
                     chance_gen_w0_frac_within_50ms=P[f"{label}|{sid}|cfg0.0"]["frac_within_50ms"],
                     true_ecg_frac_within_50ms=P[f"{label}|{sid}|cfgtrue-ECG"]["frac_within_50ms"],
                     excluded=sid in excluded)
            rows[sid] = r
            print(f"{name:<12}{sid}  condition {100 * r['frac_within_50ms']:5.1f} %  generated "
                  f"{100 * g['frac_within_50ms']:5.1f} %  shift {100 * r['shift_frac_within_50ms']:5.1f} %  "
                  f"median {r['median_abs_ms']:.0f} ms")
        sig = np.array([rows[s]["frac_within_50ms"] for s in sorted(rows)])
        gen = np.array([rows[s]["gen_frac_within_50ms"] for s in sorted(rows)])
        med = [r["median_abs_ms"] for r in rows.values()]
        mean = lambda k: 100 * float(np.mean([r[k] for r in rows.values()]))   # noqa: E731
        res = {"n": len(rows), "signal": mean("frac_within_50ms"), "generated": mean("gen_frac_within_50ms"),
               "chance_shift": mean("shift_frac_within_50ms"), "chance_analytic": mean("analytic_frac_within_50ms"),
               "chance_generator_w0": mean("chance_gen_w0_frac_within_50ms"),
               "true_ecg": mean("true_ecg_frac_within_50ms"),
               "signal_median_of_medians_ms": float(np.median(med)),
               "chance_shift_median_of_medians_ms": float(np.median([r["shift_median_abs_ms"] for r in rows.values()])),
               "signal_n_floor": int(sum(m <= FLOOR_MS for m in med)), "signal_n_25ms": int(sum(m <= 25 for m in med)),
               "signal_n_over_50ms": int(sum(m > 50 for m in med)),
               "generated_median_of_medians_ms": float(np.median([r["gen_median_abs_ms"] for r in rows.values()])),
               "signal_minus_generated_pp": 100 * float(np.mean(sig - gen)),
               "n_signal_better": int((sig > gen).sum()), "n_generated_better": int((sig < gen).sum()),
               "wilcoxon_p": float(wilcoxon(sig, gen).pvalue) if np.any(sig != gen) else float("nan"),
               "frac_beats_argmax_at_clip": float(np.mean([r["frac_beats_argmax_at_clip"] for r in rows.values()])),
               "per_subject": rows}
        out["results"][name] = res
        print(f"== {name:<12} n={res['n']}  condition {res['signal']:5.1f} % (median {res['signal_median_of_medians_ms']:.0f} ms, "
              f"<=15 {res['signal_n_floor']}, <=25 {res['signal_n_25ms']})  generated {res['generated']:5.1f} % "
              f"(median {res['generated_median_of_medians_ms']:.0f} ms)  chance shift {res['chance_shift']:5.1f} %  "
              f"analytic {res['chance_analytic']:5.1f} %  w=0 {res['chance_generator_w0']:5.1f} %  true ECG {res['true_ecg']:5.1f} %")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
