"""Subject-wise CV score of the tracked estimate itself (no generator), with a time-shift chance level.

Why: the supervisor moves the diffusion generator to the appendix (2026-11-19), so the main score of the
thesis must be measured on the tracked estimate ŷ′ (and on ŷ for CW-7 alone) instead of on the generated ECG.
On the single split this was done for the validation subjects (Table 5.1, column "condition",
scripts/rhythm_step1.py); this script does the same for every test subject of the 5-fold CV.

Scoring (identical to the generated-ECG score, scripts/cv5_summary.py):
  * windows: the 20 windows of 5 s that main_eval_diffusion scored, i.e.
    sample_deterministic_windows(ds, i, 20, seed 42, sid_seed=True) on the fold's condition directory;
  * per beat: argmax of the signal inside the beat interval (midpoints to the neighbouring R-peaks,
    first and last beat of each window skipped), error to the true R-peak (src.training.peak_loss);
  * per subject: fraction of beats with |error| <= 50 ms and median |error|;
  * population: mean over folds of each fold's mean over subjects (+ SD over folds), median of subject
    medians, subjects at the floor (median <= 15 ms).

Chance level (no generator, so the guidance-scale-0 reference no longer applies):
  * shift: the same signal, taken DELTA samples away from the window it is scored against
    (|DELTA| uniform in [2, 20] s, random sign, N_SHIFTS draws per window, seeded by subject and window;
    if the shifted window leaves the segment the sign is flipped, and if it still does the draw is repeated).
    Everything about the signal is kept (amplitude, noise, the regularity imposed by the tracker); only its
    alignment with the true beats is destroyed;
  * analytic: for each scored beat, the fraction of its interval within +-50 ms of the R-peak, i.e. the
    score of a position drawn uniformly inside the interval. Reported for comparison only.

Checks (stop on failure):
  * the subjects of each condition directory are the expected test subjects of the fold and arm;
  * every scored window equals the slice of the condition file at its start (the shift reads the same file);
  * the number of scored beats per subject equals that of the generated-ECG score (same windows, same beats).

Diagnostic: fraction of scored beats whose argmax sits on the clipping value of the condition (+-10): on a
plateau the argmax takes its first sample, which can add a few ms of error.

Inputs (cluster, from progetti/):
  ../dati/cv5/fold{k}/cond_{arm}_{var}/   condition files ({sid}_eeg.npy (1, T), _ecg.npy, _rpeaks.npy, split.json)
  eda_output/cv5/fold{k}/{arm}/{var}/peak_error.json   generated-ECG scores (for the checks and the
                                                               paired comparison)
  data/cv5_folds.json, data/exclusion.json
Linear decoder (scripts/cv5_linear.py): --cond-template ../dati/cv5_linear/fold{fold}/cond_{arm}_{var}
--gen-template eda_output/cv5_linear/fold{fold}/{arm}/{var}/peak_error.json --arms B --variants lintrk lin.
Arms: B (trained on all, the main configuration), A (trained on the included subjects, scored on them),
Aall (arm A on the excluded test subjects). Variants: trk (CW-7 + tracker, generator at w = 1), cw7 (CW-7 alone,
generator at w = 3).

Usage (cluster, from progetti/; first check the directory names):
    ls ../dati/cv5/fold0/ eda_output/cv5/fold0/
    python3 scripts/cv5_condition_score.py --out eda_output/cv5_condition/condition_score.json
Then back up eda_output/cv5_condition/ to cluster_results/cv5_condition/.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.dataset import WINDOW_SAMPLES, CardioDataset  # noqa: E402
from src.main_eval_diffusion import sample_deterministic_windows  # noqa: E402
from src.training.peak_loss import FS, TOL_MS, beat_errors_ms, beat_table  # noqa: E402

N_WINDOWS, WINDOW_SEED = 20, 42
GEN_CFG = {"trk": "1.0", "cw7": "3.0", "lintrk": "1.0", "lin": "3.0"}
SHIFT_MIN_S, SHIFT_MAX_S, N_SHIFTS = 2.0, 20.0, 20
CLIP = 10.0
FLOOR_MS = 15.0


def shifted_starts(start, seg_len, rng, n):
    """Starts of `n` windows shifted by 2–20 s from `start`, inside [0, seg_len - WINDOW_SAMPLES].

    Parameters
    ----------
    start : int
        Start of the scored window in the segment.
    seg_len : int
        Length of the condition segment (samples).
    rng : numpy.random.Generator
    n : int

    Returns
    -------
    list of int
    """
    max_start = seg_len - WINDOW_SAMPLES
    lo, hi = int(SHIFT_MIN_S * FS), int(SHIFT_MAX_S * FS)
    assert max_start >= lo, f"segment of {seg_len} samples too short for a shift of {SHIFT_MIN_S} s"
    out = []
    while len(out) < n:
        d = int(rng.integers(lo, hi + 1)) * (1 if rng.random() < 0.5 else -1)
        for s in (start + d, start - d):
            if 0 <= s <= max_start:
                out.append(s)
                break
    return out


def analytic_chance(rpeaks_local):
    """Per scored beat, the fraction of its interval within +-TOL_MS of the R-peak.

    Parameters
    ----------
    rpeaks_local : numpy.ndarray
        R-peaks of one window, relative to its start.

    Returns
    -------
    list of float
    """
    tol = int(round(TOL_MS * FS / 1000))
    out = []
    for lo, hi, r in beat_table(rpeaks_local, jmax=max(len(rpeaks_local), 1)):
        if lo < 0:
            continue
        out.append((min(hi, r + tol + 1) - max(lo, r - tol)) / (hi - lo))
    return out


def score_subject(ds, i, rng, sid_seed=True):
    """Scores of one subject: the signal itself, its time-shifted copies and the analytic chance.

    Parameters
    ----------
    ds : CardioDataset
        Condition directory loaded with load_eeg=True ("eeg" holds the one-channel condition).
    i : int
        Subject index.
    rng : numpy.random.Generator
    sid_seed : bool
        Seed the windows by subject id (subject-wise CV) or by list position (single split, as its evaluation).

    Returns
    -------
    dict
    """
    rec = ds.recordings[i]
    full = np.asarray(rec["eeg"][0], dtype=np.float64)
    seg_len = rec["length"]
    errs, shift_errs, analytic, n_clip = [], [], [], 0
    for eeg, _, rp, start in sample_deterministic_windows(ds, i, N_WINDOWS, WINDOW_SEED, sid_seed=sid_seed):
        sig = eeg[0, 0].numpy().astype(np.float64)
        assert np.array_equal(sig, full[start:start + WINDOW_SAMPLES]), "window does not match the condition file"
        rp = np.asarray(rp)
        e = beat_errors_ms(sig, rp)
        errs += e
        for lo, hi, _ in beat_table(rp, jmax=max(len(rp), 1)):
            if lo >= 0 and sig[lo:hi].max() >= CLIP - 1e-6:      # argmax on the clipping plateau
                n_clip += 1
        analytic += analytic_chance(rp)
        for s in shifted_starts(start, seg_len, rng, N_SHIFTS):
            es = beat_errors_ms(full[s:s + WINDOW_SAMPLES], rp)
            shift_errs += es
    errs = np.abs(np.asarray(errs))
    shift_errs = np.abs(np.asarray(shift_errs))
    return {"n_beats": int(len(errs)),
            "frac_within_50ms": float(np.mean(errs <= TOL_MS)) if len(errs) else float("nan"),
            "median_abs_ms": float(np.median(errs)) if len(errs) else float("nan"),
            "shift_frac_within_50ms": float(np.mean(shift_errs <= TOL_MS)) if len(shift_errs) else float("nan"),
            "shift_median_abs_ms": float(np.median(shift_errs)) if len(shift_errs) else float("nan"),
            "analytic_frac_within_50ms": float(np.mean(analytic)) if analytic else float("nan"),
            "frac_beats_argmax_at_clip": n_clip / max(1, len(errs))}


def population(per_fold, key):
    """Mean over folds of the fold mean over subjects, SD over folds, and the per-fold values (in %)."""
    folds = [100 * float(np.mean([r[key] for r in rows.values()])) for rows in per_fold if rows]
    return {"mean": float(np.mean(folds)), "sd": float(np.std(folds, ddof=1)) if len(folds) > 1 else float("nan"),
            "per_fold": folds}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cond-template", default="../dati/cv5/fold{fold}/cond_{arm}_{var}")
    p.add_argument("--gen-template", default="eda_output/cv5/fold{fold}/{arm}/{var}/peak_error.json")
    p.add_argument("--split", default="val", help="set of split.json that holds the fold's test subjects")
    p.add_argument("--folds", default="data/cv5_folds.json")
    p.add_argument("--exclusion", default="data/exclusion.json")
    p.add_argument("--arms", nargs="+", default=["B", "A", "Aall"])
    p.add_argument("--variants", nargs="+", default=["trk", "cw7"])
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    F = json.load(open(a.folds))["folds"]
    excluded = set(json.load(open(a.exclusion))["excluded"])
    per = {}          # (arm, var) -> list over folds of {sid: scores}
    for arm in a.arms:
        for var in a.variants:
            for k, f in enumerate(F):
                d = a.cond_template.format(fold=k, arm=arm, var=var)
                if not os.path.isdir(d):
                    print(f"skip {arm}/{var} fold {k}: {d} missing")
                    continue
                ds = CardioDataset(d, a.split, load_eeg=True)
                expected = {"B": set(f["test_all"]), "A": set(f["test_A"]),
                            "Aall": set(f["test_all"]) & excluded}[arm]
                assert set(ds.subjects) == expected, f"{d}: subjects {sorted(ds.subjects)} != {sorted(expected)}"
                G = json.load(open(a.gen_template.format(fold=k, arm=arm, var=var)))["by_subject"]
                rows = {}
                for i, sid in enumerate(ds.subjects):
                    rng = np.random.default_rng([a.seed, int(sid.lstrip("P")), k])
                    r = score_subject(ds, i, rng)
                    g = G[f"cv-test|{sid}|cfg{GEN_CFG[var]}"]
                    assert r["n_beats"] == g["n_beats"], f"{sid} fold {k} {arm}/{var}: {r['n_beats']} beats, generator {g['n_beats']}"
                    r["fold"] = k
                    r["gen_frac_within_50ms"] = g["frac_within_50ms"]
                    r["gen_median_abs_ms"] = g["median_abs_ms"]
                    r["chance_gen_w0_frac_within_50ms"] = G[f"cv-test|{sid}|cfg0.0"]["frac_within_50ms"]
                    rows[sid] = r
                    print(f"fold {k} {arm:<4}{var:<4}{sid}  ŷ {100 * r['frac_within_50ms']:5.1f} %  "
                          f"generated {100 * g['frac_within_50ms']:5.1f} %  shift {100 * r['shift_frac_within_50ms']:5.1f} %")
                per.setdefault((arm, var), [{} for _ in F])[k] = rows

    for var in a.variants:      # arm A on all subjects = A (included) + Aall (excluded), as in scripts/cv5_summary.py
        if ("A", var) in per and ("Aall", var) in per:
            per[("A+Aall", var)] = [{**x, **y} for x, y in zip(per[("A", var)], per[("Aall", var)])]

    out = {"method": __doc__, "config": vars(a), "results": {}}
    for (arm, var), folds in per.items():
        groups = {"included": lambda s: s not in excluded, "excluded": lambda s: s in excluded, "all": lambda s: True}
        for gname, keep in groups.items():
            if gname == "all" and arm in ("A", "Aall"):      # only one group of subjects in these arms
                continue
            sub = [{s: r for s, r in rows.items() if keep(s)} for rows in folds]
            if not any(sub):
                continue
            flat = {s: r for rows in sub for s, r in rows.items()}
            sig = np.array([flat[s]["frac_within_50ms"] for s in sorted(flat)])
            gen = np.array([flat[s]["gen_frac_within_50ms"] for s in sorted(flat)])
            diff = sig - gen
            res = {"n": len(flat),
                   "signal": population(sub, "frac_within_50ms"),
                   "generated": population(sub, "gen_frac_within_50ms"),
                   "chance_shift": population(sub, "shift_frac_within_50ms"),
                   "chance_analytic": population(sub, "analytic_frac_within_50ms"),
                   "chance_generator_w0": population(sub, "chance_gen_w0_frac_within_50ms"),
                   "signal_median_of_medians_ms": float(np.median([r["median_abs_ms"] for r in flat.values()])),
                   "signal_n_floor": int(sum(r["median_abs_ms"] <= FLOOR_MS for r in flat.values())),
                   "signal_n_25ms": int(sum(r["median_abs_ms"] <= 25 for r in flat.values())),
                   "chance_shift_median_of_medians_ms": float(np.median([r["shift_median_abs_ms"] for r in flat.values()])),
                   "generated_median_of_medians_ms": float(np.median([r["gen_median_abs_ms"] for r in flat.values()])),
                   "generated_n_floor": int(sum(r["gen_median_abs_ms"] <= FLOOR_MS for r in flat.values())),
                   "signal_minus_generated": {
                       "mean_pp": 100 * float(np.mean(diff)), "n_signal_better": int((diff > 0).sum()),
                       "n_generated_better": int((diff < 0).sum()), "n_ties": int((diff == 0).sum()),
                       "wilcoxon_p": float(wilcoxon(sig, gen).pvalue) if np.any(diff != 0) else float("nan")},
                   "frac_beats_argmax_at_clip": float(np.mean([r["frac_beats_argmax_at_clip"] for r in flat.values()])),
                   "per_subject": flat}
            out["results"][f"{arm}|{var}|{gname}"] = res
            print(f"{arm:<4}{var:<4}{gname:<9} n={res['n']:2d}  ŷ {res['signal']['mean']:5.1f} ± {res['signal']['sd']:4.1f} %  "
                  f"generated {res['generated']['mean']:5.1f} %  chance shift {res['chance_shift']['mean']:5.1f} %  "
                  f"analytic {res['chance_analytic']['mean']:5.1f} %  w=0 {res['chance_generator_w0']['mean']:5.1f} %  "
                  f"ŷ-gen {res['signal_minus_generated']['mean_pp']:+.1f} pp (p={res['signal_minus_generated']['wilcoxon_p']:.2g})")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
