"""CW-7 improvement 1, validation steps 1–2 and the pre-registered decision (test stays closed).

Step 1 (ŷ, from the `cond` saved with the generated samples = ŷ on the 20 evaluation windows per subject):
per subject, fraction of interior beats with |argmax(ŷ) error| <= 50 ms and mean corr(ŷ, ECG), for the new
decoder and the references (CW-7, pooled linear).
Step 2: the generator's R-peak error (cw4b_peak_error.py output) at cfg 0–3; cfg chosen by the fixed rule
(lowest median of subject medians over cfg 1–3, ties → lower). Adopted if beats <= 50 ms at that cfg
>= CW-7 + 2 pp (CW-7 seed 42, cfg 3) and subjects <= 15 ms >= CW-7's.

Usage (cluster, from progetti/):
python3 scripts/cw7_peak_decision.py --new-samples evaluation_output/cw7_peak_stage2/samples_val.npz \
    --new-peak eda_output/cw7_peak/stage2_peak_error/peak_error.json --out eda_output/cw7_peak/decision.json
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from cw4b_waveform_analysis import load_samples  # noqa: E402
from src.training.peak_loss import peak_score  # noqa: E402

REF_SAMPLES = {"cw7": "evaluation_output/cw7_stage2_samples/samples_val.npz",
               "pooled": "evaluation_output/final_val_pooled/samples_val.npz"}
REF_PEAK_CW7 = "eda_output/cw7/stage2_peak_error/peak_error.json"
REF_CFG_CW7 = "3.0"


def yhat_stats(path, subjects):
    """sid -> {peak50, corr} of the condition ŷ against the true ECG on the saved windows."""
    S = load_samples(path)
    out = {}
    for s in subjects:
        c, e = S[s]["cond"][:, 0], S[s]["ecg"]
        r = [np.corrcoef(a, b)[0, 1] for a, b in zip(c, e)]
        out[s] = {"peak50": peak_score(c, S[s]["rpeaks_list"]), "corr": float(np.nanmean(r))}
    return out


def gen_stats(path, subjects, cfg):
    P = json.load(open(path))["by_subject"]
    rows = [P[f"unseen-val|{s}|cfg{cfg}"] for s in subjects]
    med = [r["median_abs_ms"] for r in rows]
    return {"pct50": 100 * float(np.mean([r["frac_within_50ms"] for r in rows])),
            "median_of_medians": float(np.median(med)), "n_floor": int(sum(m <= 15 for m in med)),
            "per_subject_median_ms": dict(zip(subjects, med))}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--new-samples", required=True)
    p.add_argument("--new-peak", required=True)
    p.add_argument("--split", default="data/split_sync.json")
    p.add_argument("--out", required=True)
    p.add_argument("--ref-peak", default=REF_PEAK_CW7, help="reference peak_error.json (default: CW-7)")
    p.add_argument("--ref-cfg", default=REF_CFG_CW7, help="reference CFG key (default: CW-7's 3.0)")
    p.add_argument("--matched-cfg", action="store_true",
                   help="criteria must also hold against the reference at the new run's chosen cfg (amended rule)")
    args = p.parse_args()
    val = json.load(open(args.split))["val"]

    step1 = {"new": yhat_stats(args.new_samples, val), **{k: yhat_stats(v, val) for k, v in REF_SAMPLES.items()}}
    print("Step 1 — ŷ on the evaluation windows (mean over 12 subjects): beats ≤50 ms / corr")
    for k, d in step1.items():
        print(f"  {k:<7} {100 * np.nanmean([x['peak50'] for x in d.values()]):5.1f} %   "
              f"{np.mean([x['corr'] for x in d.values()]):.3f}")
    for s in val:
        print(f"    {s} " + "  ".join(f"{k} {100 * step1[k][s]['peak50']:5.1f}%/{step1[k][s]['corr']:.2f}"
                                   for k in step1))

    agg = {c: gen_stats(args.new_peak, val, c)["median_of_medians"] for c in ("1.0", "2.0", "3.0")}
    cfg = sorted(c for c, x in agg.items() if x == min(agg.values()))[0]
    new, chance = gen_stats(args.new_peak, val, cfg), gen_stats(args.new_peak, val, "0.0")
    ref = gen_stats(args.ref_peak, val, args.ref_cfg)
    crit1 = new["pct50"] >= ref["pct50"] + 2.0
    crit2 = new["n_floor"] >= ref["n_floor"]
    ref_m = gen_stats(args.ref_peak, val, cfg) if args.matched_cfg else None
    if ref_m is not None:
        crit1 = crit1 and new["pct50"] >= ref_m["pct50"] + 2.0
        crit2 = crit2 and new["n_floor"] >= ref_m["n_floor"]
    print(f"\nStep 2 — generator: cfg rule (median of medians cfg1/2/3) {agg} → cfg {cfg}")
    print(f"  new   {new['pct50']:5.1f} %  {new['median_of_medians']:6.1f} ms  {new['n_floor']}/12 ≤15 ms"
          f"   (chance {chance['pct50']:.1f} %)")
    print(f"  ref   {ref['pct50']:5.1f} %  {ref['median_of_medians']:6.1f} ms  {ref['n_floor']}/12 ≤15 ms  (cfg {args.ref_cfg})")
    if ref_m is not None:
        print(f"  ref   {ref_m['pct50']:5.1f} %  {ref_m['median_of_medians']:6.1f} ms  {ref_m['n_floor']}/12 ≤15 ms  "
              f"(same cfg {cfg} as new)")
    for s in sorted(val, key=lambda s: new["per_subject_median_ms"][s]):
        print(f"    {s}  new {new['per_subject_median_ms'][s]:6.1f} ms   ref {ref['per_subject_median_ms'][s]:6.1f} ms")
    decision = {"cfg": cfg, "cfg_rule_medians": agg, "crit1_plus_2pp": crit1, "crit2_floor": crit2,
                "adopted": bool(crit1 and crit2)}
    print("\nDECISION:", decision)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    decision.update(ref_peak=args.ref_peak, ref_cfg=args.ref_cfg, matched_cfg=bool(args.matched_cfg))
    json.dump({"step1": step1, "step2": {"new": new, "chance": chance, "cw7": ref, "ref_matched_cfg": ref_m},
               "decision": decision},
              open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
