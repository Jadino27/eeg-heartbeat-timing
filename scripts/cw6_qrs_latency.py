"""CW-6 test (a): estimate each subject's beat -> R latency from the EEG alone.

Context (cw6_beat_feasibility.py + verification, EXPERIMENTS_CARDIOWAVE.md): the
ECG-free periodic direction c0 is a slow, beat-locked wave. Its detected beats
are a precise clock within a subject, but their latency to the R-peak varies
across subjects (SD 124 ms), which made CW-6 fail. The QRS-synchronous field is
too weak to be found by the periodicity criterion, but it should emerge in an
average of the high-frequency EEG locked to the slow-wave beats.

Method (per subject, EEG only on [0, ctx_end) = first min(300 s, 70 %)):
  1. beats of c0 (detect_beats, cache of cw6_beat_feasibility.py);
  2. EEG band-passed 10-40 Hz, epochs of all 128 channels within +-P/2 of each
     context beat (P = EEG-estimated period), averaged -> A (128, P+1);
  3. global field power GFP(t) = std over channels of A(:, t);
     t_qrs = argmax GFP (time of the QRS-like field relative to the beat anchor),
     snr = max GFP / median GFP;
  4. predicted offset (beat anchor - R) = wrap(-t_qrs + c), with c a population
     constant = median over training subjects of wrap(off_true + t_qrs)
     (leave-one-out for training subjects). wrap() maps to [-P/2, P/2).
The true offset (diagnostic / target) is that of cw6_beat_feasibility.py:
median over the first 70 % of (argmax of the beat score in each real beat
interval - R). Diagnostic only: t_qrs measured on an R-locked average (uses ECG).

Evaluation: offset error per subject, and the supervisor's R-peak timing error on
the CW-4b evaluation windows (last 30 %) with the predicted offset ("qrs"),
against "own" (true offset, needs ECG), "pop" (population offset) and CW-4b.

Stages (run on the cluster; bulky data stays there):
  subject : per-subject features -> <work-dir>/<sid>.json (+ .npz with A, GFP)
  eval    : offsets, errors, summary -> <output-dir>/qrs_latency.json, figure

Usage
-----
python3 scripts/cw6_qrs_latency.py --stage subject --workers 4
python3 scripts/cw6_qrs_latency.py --stage eval
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import scipy.signal as sps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.evaluation.cw6_beats import FS, detect_beats  # noqa: E402

BAND = (10.0, 40.0)


def wrap(x, P):
    """Map x (samples) to [-P/2, P/2)."""
    return (np.asarray(x, dtype=float) + P / 2) % P - P / 2


def locked_average(x, events, half):
    """Mean of x[:, e-half : e+half+1] over events (C, 2*half+1); edge events skipped."""
    ev = events[(events - half >= 0) & (events + half < x.shape[1])]
    acc = np.zeros((x.shape[0], 2 * half + 1))
    for e in ev:
        acc += x[:, e - half:e + half + 1]
    return acc / max(len(ev), 1), len(ev)


def gfp_peak(A):
    """Global field power of a (C, L) average: (gfp, argmax index, max/median)."""
    A = A - A.mean(axis=1, keepdims=True)
    g = A.std(axis=0)
    return g, int(np.argmax(g)), float(g.max() / (np.median(g) + 1e-12))


def run_subject(job):
    sid, a = job
    out_json = os.path.join(a["work_dir"], f"{sid}.json")
    if os.path.exists(out_json):
        return sid
    from src.data.preprocess import load_subject, preprocess_subject
    from cw6_beat_feasibility import subject_offset
    d = np.load(os.path.join(a["cache_dir"], f"{sid}.npz"))
    T, ctx_end, rp = int(d["T"]), int(d["ctx_end"]), d["rpeaks"]
    z, period = d["z"][0].astype(np.float64), float(d["period_s"][0])
    P = int(round(period * FS))
    half = P // 2
    det = detect_beats(z, ctx_end, period)
    off_true, lat = subject_offset(det["score"], rp, int(0.7 * T))

    eeg, ecg, _ = load_subject(a["data_dir"], sid)
    eeg, ecg = preprocess_subject(eeg[:, :T], ecg[:T])
    sos = sps.butter(4, BAND, btype="band", fs=FS, output="sos")
    x = sps.sosfiltfilt(sos, eeg[:, :ctx_end], axis=1)
    del eeg

    beats_ctx = det["beats"][det["beats"] < ctx_end]
    A, n_ep = locked_average(x, beats_ctx, half)
    g, i_max, snr = gfp_peak(A)
    t_qrs = i_max - half                                     # samples, relative to the beat anchor

    # diagnostic (uses ECG): QRS field time relative to R on an R-locked average
    A_r, _ = locked_average(x, rp[rp < ctx_end], half)
    g_r, i_r, snr_r = gfp_peak(A_r)

    np.savez(os.path.join(a["work_dir"], f"{sid}.npz"), A=A.astype(np.float32), gfp=g, gfp_R=g_r,
             beats=det["beats"], beat_score=det["beat_score"])
    row = {"sid": sid, "T": T, "ctx_end": ctx_end, "P": P, "n_epochs": n_ep,
           "off_true": off_true, "off_true_consistency": float(np.mean(np.abs(lat - off_true) <= 12.5)),
           "t_qrs": t_qrs, "snr": snr, "t_qrs_R": i_r - half, "snr_R": snr_r}
    with open(out_json, "w") as f:
        json.dump(row, f)
    return sid


def run_eval(args):
    from cw6_beat_feasibility import stats, window_errors
    split = json.load(open(args.split))
    windows = json.load(open(args.windows))
    cw4b = json.load(open(args.cw4b))["by_subject"]
    tiers, train = split["tier"], split["train"]
    rows = {s: json.load(open(os.path.join(args.work_dir, f"{s}.json")))
            for s in train + split["val"] + split["test"]}

    def const(excl=None):
        v = [wrap(rows[s]["off_true"] + rows[s]["t_qrs"], rows[s]["P"]) for s in train if s != excl]
        return float(np.median(v))

    def pop(excl=None):
        return float(np.median([rows[s]["off_true"] for s in train if s != excl]))

    c_all, pop_all = const(), pop()
    per, pooled = {}, {}
    for s, r in rows.items():
        st = "train" if s in train else ("val" if s in split["val"] else "test")
        c = const(s) if st == "train" else c_all
        p_off = pop(s) if st == "train" else pop_all
        r["off_qrs"] = float(wrap(-r["t_qrs"] + c, r["P"]))
        r["err_off_qrs_ms"] = float(wrap(r["off_qrs"] - r["off_true"], r["P"]) / FS * 1000)
        r["err_off_pop_ms"] = float(wrap(p_off - r["off_true"], r["P"]) / FS * 1000)
        r["off_pop"] = p_off
        r.update(set=st, tier=tiers.get(s, "?"))
        per[s] = r

    by_subject = {}
    sets = {"val": "unseen-val", "test": "unseen-test", "trainheld": "heldout-train"}
    for key, label in sets.items():
        for sid, starts in windows[key].items():
            r = per[sid]
            d = np.load(os.path.join(args.cache_dir, f"{sid}.npz"))
            det = detect_beats(d["z"][0].astype(np.float64), int(d["ctx_end"]), float(d["period_s"][0]))
            for var in ("qrs", "own", "pop"):
                off = {"qrs": r["off_qrs"], "own": r["off_true"], "pop": r["off_pop"]}[var]
                res = window_errors(det, d["ecg"], d["rpeaks"], starts, off)
                for mode in ("A", "B"):
                    s_ = stats(res[mode]); s_["tier"] = r["tier"]
                    by_subject[f"{label}|{sid}|{var}|{mode}"] = s_
                    for t in {"all", r["tier"]} | ({"top+strong"} if r["tier"] in ("top", "strong") else set()):
                        pooled.setdefault(f"{label}|{t}|{var}|{mode}", []).append(res[mode])
            for cfg in ("0.0", "1.0"):
                k = f"{label}|{sid}|cfg{cfg}"
                if k in cw4b:
                    by_subject[f"{label}|{sid}|cw4b-cfg{cfg}"] = cw4b[k]
                    for t in {"all", r["tier"]} | ({"top+strong"} if r["tier"] in ("top", "strong") else set()):
                        pooled.setdefault(f"{label}|{t}|cw4b-cfg{cfg}|subjmed", []).append(cw4b[k]["median_abs_ms"])

    summary = {}
    for k, v in sorted(pooled.items()):
        if k.endswith("|subjmed"):
            summary[k] = {"n_subjects": len(v), "median_of_subject_medians_ms": float(np.median(v))}
        else:
            s_ = stats(sum(v, [])); s_["n_subjects"] = len(v)
            s_["median_of_subject_medians_ms"] = float(np.median([stats(e)["median_abs_ms"] for e in v if len(e)]))
            summary[k] = s_

    def off_table(group):
        e_q = np.array([abs(per[s]["err_off_qrs_ms"]) for s in group])
        e_p = np.array([abs(per[s]["err_off_pop_ms"]) for s in group])
        return {"n": len(group), "qrs_median_abs_ms": float(np.median(e_q)), "pop_median_abs_ms": float(np.median(e_p)),
                "qrs_frac_within_25ms": float(np.mean(e_q <= 25)), "pop_frac_within_25ms": float(np.mean(e_p <= 25)),
                "qrs_frac_within_50ms": float(np.mean(e_q <= 50)), "pop_frac_within_50ms": float(np.mean(e_p <= 50))}

    groups = {}
    for st in ("train", "val", "test"):
        for tg in ("all", "top+strong", "mid", "null"):
            g = [s for s, r in per.items() if r["set"] == st and
                 (tg == "all" or r["tier"] == tg or (tg == "top+strong" and r["tier"] in ("top", "strong")))]
            if g:
                groups[f"{st}|{tg}"] = off_table(g)
    stable_train = [s for s in train if per[s]["off_true_consistency"] >= 0.4]
    groups["train|stable"] = off_table(stable_train)

    os.makedirs(args.output_dir, exist_ok=True)
    out = {"method": __doc__.split("Usage")[0].strip(), "population_constant_ms": c_all / FS * 1000,
           "population_offset_ms": pop_all / FS * 1000, "offset_error": groups,
           "summary": summary, "per_subject": per, "by_subject": by_subject}
    with open(os.path.join(args.output_dir, "qrs_latency.json"), "w") as f:
        json.dump(out, f, indent=2)

    print(f"population constant c = {c_all / FS * 1000:.0f} ms, population offset = {pop_all / FS * 1000:.0f} ms")
    print("\nOffset error |predicted - true| (ms): median, frac<=25, frac<=50   [qrs | pop]")
    for k, v in groups.items():
        print(f"  {k:<18} n={v['n']:>2}  qrs {v['qrs_median_abs_ms']:>6.0f} {v['qrs_frac_within_25ms']:.2f} "
              f"{v['qrs_frac_within_50ms']:.2f} | pop {v['pop_median_abs_ms']:>6.0f} {v['pop_frac_within_25ms']:.2f} "
              f"{v['pop_frac_within_50ms']:.2f}")
    print("\nR-peak timing error, mode B (discrete beats), median |e| ms / <=50 ms / median of subject medians")
    for label in sets.values():
        for t in ("all", "top+strong"):
            line = f"  {label + '|' + t:<26}"
            for var in ("qrs", "pop", "own"):
                s_ = summary.get(f"{label}|{t}|{var}|B")
                if s_:
                    line += f" {var} {s_['median_abs_ms']:>5.0f}/{s_['frac_within_50ms']:.2f}/{s_['median_of_subject_medians_ms']:>4.0f}"
            cw = summary.get(f"{label}|{t}|cw4b-cfg1.0|subjmed")
            if cw:
                line += f"   CW-4b {cw['median_of_subject_medians_ms']:.0f}"
            print(line)
    print("\nPer subject (unseen + strong/top train): true off, qrs pred, err, snr, t_qrs_R(diag)")
    for s, r in per.items():
        if r["set"] != "train" or r["tier"] in ("top", "strong"):
            print(f"  {r['set']:<5} {s} {r['tier']:<6} off_true {r['off_true'] / FS * 1000:>6.0f}  "
                  f"pred {r['off_qrs'] / FS * 1000:>6.0f}  err {r['err_off_qrs_ms']:>6.0f}  snr {r['snr']:.1f}  "
                  f"t_qrs_R {r['t_qrs_R'] / FS * 1000:>5.0f}")
    plot(per, args.output_dir)


def plot(per, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"top": "#D55E00", "strong": "#E69F00", "mid": "#0072B2", "null": "#999999"}
    marks = {"train": ".", "val": "o", "test": "s"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for r in per.values():
        axes[0].scatter(r["off_true"] / FS * 1000, r["off_qrs"] / FS * 1000, marker=marks[r["set"]],
                        color=colors.get(r["tier"], "k"), s=22 if r["set"] != "train" else 30)
        axes[1].scatter(r["snr"], abs(r["err_off_qrs_ms"]), marker=marks[r["set"]],
                        color=colors.get(r["tier"], "k"), s=22 if r["set"] != "train" else 30)
    axes[0].plot([-400, 400], [-400, 400], "k--", lw=0.6)
    axes[0].set_xlabel("true beat-anchor − R offset (ms, uses ECG)")
    axes[0].set_ylabel("offset predicted from EEG only (ms)")
    axes[0].set_title("Latency from the beat-locked 10–40 Hz field", fontsize=9)
    axes[1].axhline(22, color="#009E73", ls=":", lw=0.8)
    axes[1].set_xlabel("GFP peak / median (beat-locked average)")
    axes[1].set_ylabel("|offset error| (ms)")
    axes[1].set_yscale("symlog", linthresh=10)
    for t, c in colors.items():
        axes[1].scatter([], [], color=c, label=t)
    axes[1].legend(fontsize=7, frameon=False, title="tier (· train, o val, □ test)", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "qrs_latency.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="CW-6 (a): beat -> R latency from the beat-locked EEG field")
    p.add_argument("--stage", choices=["subject", "eval"], required=True)
    p.add_argument("--data-dir", default="../dati/WP2")
    p.add_argument("--split", default="data/split_tiered.json")
    p.add_argument("--windows", default="eda_output/cw5/eval_windows.json")
    p.add_argument("--cw4b", default="eda_output/cw4b_peak_error/peak_error.json")
    p.add_argument("--cache-dir", default="evaluation_output/cw6_feasibility_cache")
    p.add_argument("--work-dir", default="evaluation_output/cw6_qrs_latency")
    p.add_argument("--output-dir", default="eda_output/cw6_qrs_latency")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--subjects", nargs="+", default=None)
    args = p.parse_args()
    if args.stage == "subject":
        os.makedirs(args.work_dir, exist_ok=True)
        split = json.load(open(args.split))
        sids = args.subjects or (split["train"] + split["val"] + split["test"])
        a = {"work_dir": args.work_dir, "cache_dir": args.cache_dir, "data_dir": args.data_dir}
        with Pool(args.workers) as pool:
            for i, sid in enumerate(pool.imap_unordered(run_subject, [(s, a) for s in sids])):
                print(f"[{i + 1}/{len(sids)}] {sid}", flush=True)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
