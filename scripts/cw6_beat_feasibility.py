"""
CW-6 feasibility (no training): how well can heartbeats be timed from raw EEG
alone? Upper bound for "detect beats, then generate" — the generator cannot
place R-peaks better than the beats it is conditioned on.

Stage `cache` (per subject, EEG only on the subject):
  context = first min(300 s, 70 %) of the recording (never the evaluated last 30 %);
  k most periodic directions of the context EEG (src/evaluation/cw6_beats.py),
  plus a random direction (null control); their channels z over the whole
  recording are cached together with the ECG and R-peaks (ECG used only below).

Stage `eval`:
  1. beats detected on each channel (template + threshold learned on the context);
  2. latency offset beat -> R-peak. Per subject, offset = median over its
     first 70 % of (argmax of the beat score in each real beat interval - R).
     Population offset = median of the training subjects' offsets
     (leave-one-out for the training subjects' own held-out evaluation).
     Variants:  raw  (no offset)
                pop  (population offset; the ECG-free variant)
                own  (subject's own offset from its first 70 % ECG; diagnostic,
                      same calibration level as CW-4b-oracle)
  3. R-peak timing error on the CW-4b evaluation windows
     (eda_output/cw5/eval_windows.json), supervisor's metric:
       A  continuous beat score, argmax in each real beat interval
          (scripts/cw4b_peak_error.py protocol)
       B  discrete detected beats (what a beat-conditioned generator receives):
          highest-scoring detection in the interval, no detection = miss
          (counted as error > 100 ms)
     References on the same beats: true ECG (measurement floor), null random
     direction (chance of this pipeline), CW-4b cfg 0 / cfg 1 / cfg 2
     (eda_output/cw4b_peak_error/peak_error.json).

Usage
-----
python3 scripts/cw6_beat_feasibility.py --stage cache --data-dir data/WP2
python3 scripts/cw6_beat_feasibility.py --stage eval      (also writes the figure; --stage plot redraws it)
"""

import argparse
import json
import os
import sys

import numpy as np
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.preprocess import load_subject, preprocess_subject  # noqa: E402
from src.evaluation.cw5_baselines import null_direction  # noqa: E402
from src.evaluation.cw6_beats import (FS, cardiac_directions, detect_beats,  # noqa: E402
                                      detection_errors, signal_errors, interior_intervals)

WIN = 2500
CONTEXT_S = 300
N_COMP = 3
TOLS_MS = (25, 50, 100)
SETS = {"val": "unseen-val", "test": "unseen-test", "trainheld": "heldout-train"}


# --------------------------------------------------------------------------- #
# Stage 1: cache
# --------------------------------------------------------------------------- #

def cache_subject(data_dir, sid, out_path):
    eeg, ecg, rp = load_subject(data_dir, sid)
    T = min(eeg.shape[1], ecg.shape[0])
    eeg, ecg = preprocess_subject(eeg[:, :T], ecg[:T])
    rp = rp[(rp >= 0) & (rp < T)]
    ctx_end = min(CONTEXT_S * FS, int(0.7 * T))
    U, info = cardiac_directions(eeg[:, :ctx_end], k=N_COMP)
    D = np.concatenate([U, null_direction(sid, eeg.shape[0])[None]])
    Z = np.stack([np.asarray(d @ eeg, dtype=np.float32) for d in D])
    np.savez(out_path, z=Z, ecg=ecg, rpeaks=rp, T=T, ctx_end=ctx_end,
             period_s=np.array(info["period_s"] + [info["period_s"][0]]),
             tau_s=info["tau_s"], eig=np.array(info["eig"]))


# --------------------------------------------------------------------------- #
# Stage 2: eval
# --------------------------------------------------------------------------- #

def stats(errs):
    """Median |e| and fractions within tolerances; NaN = miss (counted as > every tolerance)."""
    e = np.asarray(errs, dtype=float)
    if len(e) == 0:
        return {"n_beats": 0}
    a = np.where(np.isfinite(e), np.abs(e), np.inf)
    out = {"n_beats": int(len(e)), "median_abs_ms": round(float(np.median(a)), 1),
           "miss_frac": round(float(np.mean(~np.isfinite(e))), 3),
           "median_signed_ms": round(float(np.nanmedian(e)), 1) if np.isfinite(e).any() else None}
    for t in TOLS_MS:
        out[f"frac_within_{t}ms"] = round(float(np.mean(a <= t)), 3)
    return out


def subject_offset(score, rpeaks, end):
    """Median latency (samples) of the beat-score argmax relative to the R-peak on [0, end)."""
    rp = rpeaks[rpeaks < end]
    lat = [lo + int(np.argmax(score[lo:hi])) - r for r, lo, hi in interior_intervals(rp)]
    lat = np.asarray(lat)
    return float(np.median(lat)), lat


def shifted(x, off):
    """y[t] = x[t + off] (integer off), zero-padded."""
    y = np.zeros_like(x)
    if off >= 0:
        y[:len(x) - off] = x[off:]
    else:
        y[-off:] = x[:len(x) + off]
    return y


def window_errors(det_out, ecg, rpeaks, starts, off):
    """Errors on the evaluation windows for one channel and one offset (samples)."""
    score = shifted(det_out["score"], int(round(off)))
    beats = det_out["beats"] - int(round(off))
    res = {"A": [], "B": [], "ecg": [], "n_det": 0, "n_true": 0}
    for w in starts:
        rp = rpeaks[(rpeaks >= w) & (rpeaks < w + WIN)] - w
        if len(rp) < 3:
            continue
        m = (beats >= w) & (beats < w + WIN)
        b, bs = beats[m] - w, det_out["beat_score"][m]
        res["A"] += signal_errors(score[w:w + WIN], rp)
        res["B"] += detection_errors(b, bs, rp)
        res["ecg"] += signal_errors(ecg[w:w + WIN], rp)
        lo, hi = (rp[0] + rp[1]) // 2, (rp[-2] + rp[-1]) // 2   # interior span
        res["n_det"] += int(np.sum((b >= lo) & (b < hi)))
        res["n_true"] += len(rp) - 2
    return res


def run_eval(args):
    with open(args.split) as f:
        split = json.load(f)
    with open(args.windows) as f:
        windows = json.load(f)
    with open(args.cw4b) as f:
        cw4b = json.load(f)["by_subject"]
    tiers = split["tier"]
    comps = list(range(N_COMP)) + ["null"]
    cidx = {c: (i if c != "null" else N_COMP) for i, c in enumerate(comps)}

    # detection + per-subject offsets (first 70 %) for every subject and channel
    det, offs, lat_spread = {}, {}, {}
    sids = split["train"] + split["val"] + split["test"]
    for sid in tqdm(sids, desc="detect"):
        d = np.load(os.path.join(args.cache_dir, f"{sid}.npz"))
        T, ctx_end, rp = int(d["T"]), int(d["ctx_end"]), d["rpeaks"]
        for c in comps:
            out = detect_beats(d["z"][cidx[c]], ctx_end, float(d["period_s"][cidx[c]]))
            det[(sid, c)] = out
            off, lat = subject_offset(out["score"], rp, int(0.7 * T))
            offs[(sid, c)] = off
            # consistency of the latency within the subject: fraction of beats within +-25 ms of its median
            lat_spread[(sid, c)] = float(np.mean(np.abs(lat - off) <= 12.5))
        det[(sid, "_data")] = {"ecg": d["ecg"], "rpeaks": rp, "T": T, "period_s": d["period_s"].tolist(),
                               "tau_s": float(d["tau_s"])}

    train = split["train"]
    pop = {c: float(np.median([offs[(s, c)] for s in train])) for c in comps}
    # training subjects whose own latency is consistent (>= 40 % of beats within +-25 ms of their median)
    consistent = {c: [s for s in train if lat_spread[(s, c)] >= 0.4] for c in comps}
    pop_cons = {c: float(np.median([offs[(s, c)] for s in consistent[c]])) if consistent[c] else pop[c]
                for c in comps}

    by_subject, pooled = {}, {}
    for key, label in SETS.items():
        for sid, starts in windows[key].items():
            data = det[(sid, "_data")]
            tier = tiers.get(sid, "?")
            for c in comps:
                if key == "trainheld":   # leave-one-out population offset
                    others = [s for s in train if s != sid]
                    pop_off = float(np.median([offs[(s, c)] for s in others]))
                    cons = [s for s in consistent[c] if s != sid]
                    popc_off = float(np.median([offs[(s, c)] for s in cons])) if cons else pop_off
                else:
                    pop_off, popc_off = pop[c], pop_cons[c]
                for var, off in (("raw", 0.0), ("pop", pop_off), ("popc", popc_off), ("own", offs[(sid, c)])):
                    r = window_errors(det[(sid, c)], data["ecg"], data["rpeaks"], starts, off)
                    for mode in ("A", "B"):
                        s = stats(r[mode])
                        s.update(tier=tier, offset_ms=round(off / FS * 1000, 1),
                                 det_per_beat=round(r["n_det"] / max(r["n_true"], 1), 3))
                        by_subject[f"{label}|{sid}|c{c}|{var}|{mode}"] = s
                        for t in {"all", tier} | ({"top+strong"} if tier in ("top", "strong") else set()):
                            pooled.setdefault(f"{label}|{t}|c{c}|{var}|{mode}", []).append((sid, r[mode]))
            # references on the same beats
            r = window_errors(det[(sid, 0)], data["ecg"], data["rpeaks"], starts, 0.0)
            s = stats(r["ecg"]); s["tier"] = tier
            by_subject[f"{label}|{sid}|true-ECG"] = s
            for cfg in ("0.0", "1.0", "2.0"):
                k = f"{label}|{sid}|cfg{cfg}"
                if k in cw4b:
                    by_subject[f"{label}|{sid}|cw4b-cfg{cfg}"] = cw4b[k]

    summary = {}
    for k, lst in sorted(pooled.items()):
        s = stats(sum((e for _, e in lst), []))
        meds = [stats(e)["median_abs_ms"] for _, e in lst if len(e)]
        s["n_subjects"] = len(lst)
        s["median_of_subject_medians_ms"] = round(float(np.median(meds)), 1)
        summary[k] = s

    # CW-4b and ECG references pooled with the same grouping (median of subject medians)
    ref = {}
    for k, s in by_subject.items():
        label, sid, what = k.split("|", 2)
        if what in ("true-ECG", "cw4b-cfg0.0", "cw4b-cfg1.0", "cw4b-cfg2.0"):
            for t in {"all", s["tier"]} | ({"top+strong"} if s["tier"] in ("top", "strong") else set()):
                ref.setdefault(f"{label}|{t}|{what}", []).append(s["median_abs_ms"])
    ref = {k: {"n_subjects": len(v), "median_of_subject_medians_ms": round(float(np.median(v)), 1)}
           for k, v in sorted(ref.items())}

    offsets = {
        "population_offset_ms": {str(c): round(pop[c] / FS * 1000, 1) for c in comps},
        "population_offset_consistent_ms": {str(c): round(pop_cons[c] / FS * 1000, 1) for c in comps},
        "n_consistent_train": {str(c): len(consistent[c]) for c in comps},
        "per_subject": {f"{s}|c{c}": {"offset_ms": round(offs[(s, c)] / FS * 1000, 1),
                                       "lat_within_25ms_of_median": round(lat_spread[(s, c)], 3),
                                       "tier": tiers.get(s, "?"),
                                       "set": "train" if s in train else ("val" if s in split["val"] else "test")}
                        for s in sids for c in comps},
        "period": {s: {"tau_s": det[(s, "_data")]["tau_s"], "period_s": det[(s, "_data")]["period_s"]}
                   for s in sids},
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "feasibility.json"), "w") as f:
        json.dump({"method": __doc__.split("Usage")[0].strip(), "summary": summary, "references": ref,
                   "offsets": offsets, "by_subject": by_subject}, f, indent=2)
    print_report(summary, ref, offsets, by_subject, comps)
    print(f"\nSaved to {args.output_dir}/feasibility.json")


def print_report(summary, ref, offsets, by_subject, comps):
    print("\nPopulation offset (ms, beat anchor - R):", offsets["population_offset_ms"],
          " consistent-only:", offsets["population_offset_consistent_ms"],
          " n consistent:", offsets["n_consistent_train"])
    hdr = f"{'set|tier|comp|offset|mode':<40}{'subj':>5}{'beats':>7}{'med|e|':>8}{'medSubj':>8}{'miss':>6}" + \
          "".join(f"{'≤' + str(t):>7}" for t in TOLS_MS)
    for label in SETS.values():
        print("\n" + hdr)
        for t in ("all", "top+strong", "top", "strong", "mid", "null"):
            for what in ("true-ECG", "cw4b-cfg0.0", "cw4b-cfg1.0"):
                k = f"{label}|{t}|{what}"
                if k in ref:
                    print(f"{k:<40}{ref[k]['n_subjects']:>5}{'':>7}{'':>8}{ref[k]['median_of_subject_medians_ms']:>8.1f}")
            for c in comps:
                for var in ("raw", "pop", "own"):
                    for mode in ("A", "B"):
                        k = f"{label}|{t}|c{c}|{var}|{mode}"
                        if k not in summary or (c != 0 and var != "pop"):
                            continue
                        s = summary[k]
                        print(f"{k:<40}{s['n_subjects']:>5}{s['n_beats']:>7}{s['median_abs_ms']:>8.1f}"
                              f"{s['median_of_subject_medians_ms']:>8.1f}{s['miss_frac']:>6.2f}"
                              + "".join(f"{s[f'frac_within_{tt}ms']:>7.2f}" for tt in TOLS_MS))


def plot_results(output_dir):
    """Figures from feasibility.json: offset spread across subjects, per-subject error vs CW-4b."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(os.path.join(output_dir, "feasibility.json")) as f:
        F = json.load(f)
    B, O = F["by_subject"], F["offsets"]["per_subject"]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    ax = axes[0]
    train = [v for k, v in O.items() if k.endswith("|c0") and v["set"] == "train"]
    cons = np.array([v["offset_ms"] for v in train if v["lat_within_25ms_of_median"] >= 0.4])
    rest = np.array([v["offset_ms"] for v in train if v["lat_within_25ms_of_median"] < 0.4])
    bins = np.arange(-350, 351, 25)
    ax.hist([cons, rest], bins=bins, stacked=True, color=["#0072B2", "#BBBBBB"],
            label=[f"stable latency (n={len(cons)})", f"unstable (n={len(rest)})"])
    ax.axvspan(-22, 22, color="#009E73", alpha=0.15, label="±22 ms (success bar)")
    ax.set_xlabel("beat anchor − R-peak (ms), per training subject")
    ax.set_ylabel("subjects")
    ax.set_title(f"Latency of the EEG beat vs R: SD {cons.std():.0f} ms across stable subjects", fontsize=9)
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    colors = {"top": "#D55E00", "strong": "#E69F00", "mid": "#0072B2", "null": "#999999"}
    for label, marker in (("unseen-val", "o"), ("unseen-test", "s"), ("heldout-train", ".")):
        for k, v in B.items():
            lab, sid, rest_ = k.split("|", 2)
            if lab != label or rest_ != "c0|own|B":
                continue
            x = B[f"{lab}|{sid}|cw4b-cfg1.0"]["median_abs_ms"]
            y_own = v["median_abs_ms"]
            y_pop = B[f"{lab}|{sid}|c0|pop|B"]["median_abs_ms"]
            y_own, y_pop = min(y_own, 400), min(y_pop, 400)
            ax.scatter(x, y_pop, marker=marker, s=16 if marker != "." else 30, facecolor="none",
                       edgecolor=colors[v["tier"]], linewidth=0.8)
            ax.scatter(x, y_own, marker=marker, s=16 if marker != "." else 30, color=colors[v["tier"]])
    ax.plot([0, 400], [0, 400], color="black", lw=0.6, ls="--")
    ax.axhline(22, color="#009E73", lw=0.8, ls=":")
    ax.set_xscale("symlog", linthresh=10); ax.set_yscale("symlog", linthresh=10)
    ax.set_xlim(0, 450); ax.set_ylim(0, 450)
    ax.set_xlabel("CW-4b-oracle cfg 1, median |error| (ms)")
    ax.set_ylabel("detected EEG beats, median |error| (ms)")
    ax.set_title("Filled: own offset (1 ECG scalar)  ·  hollow: population offset (EEG only)", fontsize=8.5)
    for t, c in colors.items():
        ax.scatter([], [], color=c, s=14, label=t)
    ax.legend(fontsize=7, frameon=False, title="tier (o val, □ test, · held-out train)", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "cw6_feasibility.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_dir}/cw6_feasibility.png")


def main():
    p = argparse.ArgumentParser(description="CW-6 feasibility: beat timing from EEG alone")
    p.add_argument("--stage", choices=["cache", "eval", "plot"], required=True)
    p.add_argument("--data-dir", default="data/WP2")
    p.add_argument("--split", default="data/split_tiered.json")
    p.add_argument("--windows", default="eda_output/cw5/eval_windows.json")
    p.add_argument("--cw4b", default="eda_output/cw4b_peak_error/peak_error.json")
    p.add_argument("--cache-dir", default="evaluation_output/cw6_feasibility_cache")
    p.add_argument("--output-dir", default="eda_output/cw6_feasibility")
    p.add_argument("--subjects", nargs="+", default=None)
    args = p.parse_args()

    if args.stage == "cache":
        os.makedirs(args.cache_dir, exist_ok=True)
        with open(args.split) as f:
            split = json.load(f)
        sids = args.subjects or (split["train"] + split["val"] + split["test"])
        for sid in tqdm(sids, desc="cache"):
            out = os.path.join(args.cache_dir, f"{sid}.npz")
            if not os.path.exists(out):
                cache_subject(args.data_dir, sid, out)
    elif args.stage == "eval":
        run_eval(args)
        plot_results(args.output_dir)
    else:
        plot_results(args.output_dir)


if __name__ == "__main__":
    main()
