"""
Offline analysis of generated ECG windows saved by
`main_eval_diffusion.py --save-samples` (CW-4b-oracle).

Three questions:

1. Where do the spurious R-peak detections in the generated ECG fall?
   Each detected peak that is not within +-25 ms of a true R-peak is a false
   positive (FP); its offset from the preceding true R-peak is histogrammed.
   A T wave would show up as a mode at roughly +200..+350 ms.

2. Which heart-rate estimate is meaningful on 5 s windows? Compared against
   the true HR (60 / median true RR from the annotations):
     mean_rr    60 / mean RR of detected peaks   (current eval metric)
     median_rr  60 / median RR of detected peaks
     acf        60 / period of the generated signal, taken as the lag of the
                highest autocorrelation peak in [0.4, 1.5] s; does not depend
                on how many peaks per beat the detector finds

   Control: the same detector is also applied to the TRUE ECG and scored
   against the annotations. Spurious detections there are a property of the
   detector (e.g. tall T waves above its 60th-percentile threshold), not of
   the generator, and bound how much of the generated-ECG precision loss is
   a metric artefact.

3. What do the generated beats look like? Waveform panels per subject:
   true ECG, the condition, and the samples at each CFG scale, with detected
   peaks marked as matched (TP) or spurious (FP).

Usage:
    python3 scripts/cw4b_waveform_analysis.py \
        --samples cluster_results/cw4b_oracle_samples/samples_val.npz \
                  cluster_results/cw4b_oracle_samples/samples_test.npz \
                  cluster_results/cw4b_oracle_trainheld_samples/samples_val.npz \
        --labels unseen-val unseen-test heldout-train \
        --splits data/processed_cardio_yhat/split.json data/processed_cardio_yhat/split.json \
                 data/processed_cardio_yhat_trainheld/split.json \
        --figure-subjects P047 P073 P099 P052 \
        --output-dir eda_output/cw4b_waveforms
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation.evaluate_cardio import detect_rpeaks  # noqa: E402

FS = 500
TOL = int(0.025 * FS)                  # +-25 ms, as in the evaluation
ACF_LAGS = (int(0.4 * FS), int(1.5 * FS))
C_TRUE = "#000000"
C_COND = "#999999"
C_TP = "#009E73"
C_FP = "#D55E00"
C_GEN = "#0072B2"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_samples(path):
    """npz from save_samples -> {sid: {"gen": {cfg: (n, L)}, "ecg", "cond", "rpeaks": [arrays]}}."""
    d = np.load(path)
    out = {}
    for key in d.files:
        sid, field = key.split("/", 1)
        out.setdefault(sid, {"gen": {}})
        if field.startswith("gen_"):
            out[sid]["gen"][field[4:]] = d[key]
        else:
            out[sid][field] = d[key]
    for sid, v in out.items():
        bounds = np.cumsum(np.r_[0, v["rpeaks_n"]])
        v["rpeaks_list"] = [v["rpeaks"][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    return out


# --------------------------------------------------------------------------- #
# Peak matching and HR estimates
# --------------------------------------------------------------------------- #

def match(pred, true):
    """Greedy matching as in evaluate_level2. Returns (tp_mask over pred, fp offsets in ms)."""
    tp = np.zeros(len(pred), dtype=bool)
    used = set()
    for i, p in enumerate(pred):
        if len(true) == 0:
            break
        j = int(np.argmin(np.abs(true - p)))
        if abs(true[j] - p) <= TOL and j not in used:
            tp[i] = True
            used.add(j)
    offsets = []
    for p in pred[~tp]:
        prev = true[true < p]
        if len(prev):
            offsets.append((p - prev[-1]) / FS * 1000)
    return tp, offsets


def hr_mean_rr(peaks):
    return 60.0 / np.mean(np.diff(peaks) / FS) if len(peaks) >= 2 else np.nan


def hr_median_rr(peaks):
    return 60.0 / np.median(np.diff(peaks) / FS) if len(peaks) >= 2 else np.nan


def hr_acf(x):
    """Heart rate from the dominant autocorrelation period in [0.4, 1.5] s."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    if acf[0] <= 0:
        return np.nan
    acf /= acf[0]
    lo, hi = ACF_LAGS
    lag = lo + int(np.argmax(acf[lo:hi]))
    return 60.0 * FS / lag


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #

def analyse(samples, tiers, label):
    rows = []
    fp_offsets = {}
    for sid, v in samples.items():
        for cfg, gens in v["gen"].items():
            for w, gen in enumerate(gens):
                true = v["rpeaks_list"][w]
                pred = detect_rpeaks(gen, FS)
                tp, offs = match(pred, true)
                fp_offsets.setdefault(cfg, []).extend(offs)
                if cfg == next(iter(v["gen"])):
                    # Detector control on the true ECG, once per window
                    det_true = detect_rpeaks(v["ecg"][w], FS)
                    tp_t, offs_t = match(det_true, true)
                    rows.append(dict(set=label, sid=sid, tier=tiers.get(sid, "?"), cfg="true-ECG", window=w,
                                     n_true=len(true), n_pred=len(det_true), n_tp=int(tp_t.sum()),
                                     hr_true=hr_median_rr(true),
                                     err_mean_rr=abs(hr_mean_rr(det_true) - hr_median_rr(true)),
                                     err_median_rr=abs(hr_median_rr(det_true) - hr_median_rr(true)),
                                     err_acf=abs(hr_acf(v["ecg"][w]) - hr_median_rr(true)),
                                     err_acf_true_signal=abs(hr_acf(v["ecg"][w]) - hr_median_rr(true))))
                    fp_offsets.setdefault("true-ECG", []).extend(offs_t)
                hr_true = hr_median_rr(true)
                rows.append(dict(set=label, sid=sid, tier=tiers.get(sid, "?"), cfg=cfg, window=w,
                                 n_true=len(true), n_pred=len(pred), n_tp=int(tp.sum()),
                                 hr_true=hr_true,
                                 err_mean_rr=abs(hr_mean_rr(pred) - hr_true),
                                 err_median_rr=abs(hr_median_rr(pred) - hr_true),
                                 err_acf=abs(hr_acf(gen) - hr_true),
                                 err_acf_true_signal=abs(hr_acf(v["ecg"][w]) - hr_true)))
    return rows, fp_offsets


def summarise(rows, group_keys):
    out = {}
    for r in rows:
        key = tuple(r[k] for k in group_keys)
        out.setdefault(key, []).append(r)
    table = {}
    for key, rs in sorted(out.items()):
        n_true = sum(r["n_true"] for r in rs)
        n_pred = sum(r["n_pred"] for r in rs)
        n_tp = sum(r["n_tp"] for r in rs)
        prec = n_tp / n_pred if n_pred else 0.0
        rec = n_tp / n_true if n_true else 0.0
        table["|".join(map(str, key))] = {
            "n_windows": len(rs),
            "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
            "pred_per_true_beat": round(n_pred / n_true, 2) if n_true else None,
            "hr_mae_mean_rr": round(float(np.nanmean([r["err_mean_rr"] for r in rs])), 2),
            "hr_mae_median_rr": round(float(np.nanmean([r["err_median_rr"] for r in rs])), 2),
            "hr_mae_acf": round(float(np.nanmean([r["err_acf"] for r in rs])), 2),
            "hr_mae_acf_median": round(float(np.nanmedian([r["err_acf"] for r in rs])), 2),
            "hr_mae_acf_on_true_ecg": round(float(np.nanmean([r["err_acf_true_signal"] for r in rs])), 2),
        }
    return table


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _style():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.2, "grid.linewidth": 0.5})


def fig_fp_offsets(fp_offsets_by_set, out):
    _style()
    fig, axes = plt.subplots(1, len(fp_offsets_by_set), figsize=(3.8 * len(fp_offsets_by_set), 3),
                             squeeze=False, sharey=True)
    bins = np.arange(0, 1500, 20)
    for ax, (label, by_cfg) in zip(axes[0], fp_offsets_by_set.items()):
        for cfg, c in (("true-ECG", C_TRUE), ("0.0", C_COND), ("1.0", C_GEN)):
            v = by_cfg.get(cfg, [])
            if v:
                ax.hist(v, bins=bins, color=c, alpha=0.7, label=f"cfg {cfg} (n={len(v)})")
        ax.axvspan(200, 350, color=C_FP, alpha=0.08, label="typical T wave")
        ax.set_xlabel("spurious peak − preceding true R (ms)")
        ax.set_title(label, fontsize=9)
        ax.legend(fontsize=6.5, frameon=False)
    axes[0, 0].set_ylabel("spurious detections")
    fig.suptitle("Where do the spurious R-peak detections in generated ECG fall?", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_waveforms(samples, sid, label, out, n_cols=3):
    _style()
    v = samples[sid]
    n_win = len(v["ecg"])
    windows = sorted(set(np.linspace(0, n_win - 1, min(n_cols, n_win)).astype(int).tolist()))
    cfgs = sorted(v["gen"])
    t = np.arange(v["ecg"].shape[1]) / FS
    nrow = 2 + len(cfgs)
    fig, axes = plt.subplots(nrow, len(windows), figsize=(4.2 * len(windows), 1.25 * nrow),
                             sharex=True, squeeze=False)
    for col, w in enumerate(windows):
        true = v["rpeaks_list"][w]
        ax = axes[0, col]
        ax.plot(t, v["ecg"][w], color=C_TRUE, lw=0.7)
        ax.plot(true / FS, v["ecg"][w][true], "v", color=C_TRUE, ms=3)
        ax.set_title(f"{sid} ({label}) — window {w}", fontsize=8)
        axes[1, col].plot(t, v["cond"][w][0], color=C_COND, lw=0.7)
        for row, cfg in enumerate(cfgs, start=2):
            gen = v["gen"][cfg][w]
            pred = detect_rpeaks(gen, FS)
            tp, _ = match(pred, true)
            ax = axes[row, col]
            ax.plot(t, gen, color=C_GEN, lw=0.7)
            for x in true:
                ax.axvline(x / FS, color=C_TRUE, lw=0.4, alpha=0.35)
            ax.plot(pred[tp] / FS, gen[pred[tp]], "o", color=C_TP, ms=3)
            ax.plot(pred[~tp] / FS, gen[pred[~tp]], "x", color=C_FP, ms=4)
    axes[0, 0].set_ylabel("true ECG")
    axes[1, 0].set_ylabel("condition ŷ")
    for row, cfg in enumerate(cfgs, start=2):
        axes[row, 0].set_ylabel(f"generated\ncfg {cfg}")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.text(0.5, -0.01, "grey lines: true R-peaks · green ●: matched detection (±25 ms) · "
             "red ×: spurious detection", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description="CW-4b generated-waveform analysis")
    p.add_argument("--samples", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--splits", nargs="+", required=True, help="split.json per samples file (for tiers)")
    p.add_argument("--figure-subjects", nargs="+", default=[])
    p.add_argument("--output-dir", default="eda_output/cw4b_waveforms")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    all_rows, fp_by_set, loaded = [], {}, {}
    for path, label, split_path in zip(args.samples, args.labels, args.splits):
        samples = load_samples(path)
        loaded[label] = samples
        with open(split_path) as f:
            tiers = json.load(f).get("tier", {})
        rows, fp = analyse(samples, tiers, label)
        all_rows += rows
        fp_by_set[label] = fp

    summary = {
        "by_set_cfg": summarise(all_rows, ["set", "cfg"]),
        "by_set_tier_cfg": summarise(all_rows, ["set", "tier", "cfg"]),
        "by_subject_cfg": summarise(all_rows, ["set", "sid", "cfg"]),
        "fp_offset_ms": {lab: {cfg: {"n": len(v),
                                     "median": round(float(np.median(v)), 1) if v else None,
                                     "frac_in_200_350": round(float(np.mean((np.array(v) >= 200) & (np.array(v) <= 350))), 3) if v else None}
                               for cfg, v in d.items()} for lab, d in fp_by_set.items()},
    }
    with open(os.path.join(args.output_dir, "waveform_analysis.json"), "w") as f:
        json.dump(summary, f, indent=2)

    fig_fp_offsets(fp_by_set, os.path.join(args.output_dir, "fp_offsets.png"))
    for sid in args.figure_subjects:
        for label, samples in loaded.items():
            if sid in samples:
                fig_waveforms(samples, sid, label, os.path.join(args.output_dir, f"waveforms_{sid}_{label}.png"))

    print(f"{'set|cfg':<22}{'prec':>6}{'rec':>6}{'F1':>6}{'det/beat':>9}{'HR mean-RR':>11}{'HR med-RR':>10}{'HR acf':>8}{'acf(true)':>10}")
    for k, v in summary["by_set_cfg"].items():
        print(f"{k:<22}{v['precision']:>6.2f}{v['recall']:>6.2f}{v['f1']:>6.2f}{v['pred_per_true_beat']:>9.2f}"
              f"{v['hr_mae_mean_rr']:>11.1f}{v['hr_mae_median_rr']:>10.1f}{v['hr_mae_acf']:>8.1f}{v['hr_mae_acf_on_true_ecg']:>10.1f}")
    print("\nSpurious-peak offsets (ms after preceding true R):")
    for lab, d in summary["fp_offset_ms"].items():
        print(f"  {lab}: " + "  ".join(f"cfg{c}: n={x['n']} median={x['median']} in[200,350]={x['frac_in_200_350']}" for c, x in d.items()))
    print(f"\nSaved to {args.output_dir}/")


if __name__ == "__main__":
    main()
