"""
Estimate the EEG-ECG synchronisation of each WP2 subject.

Finding (EXPERIMENTS_CARDIOWAVE.md, "EEG-ECG synchronisation offset"): the
QRS-synchronous cardiac field, which reaches the scalp instantaneously, appears
in the EEG ~220 ms before the ECG R-peak in most subjects. The misalignment is a
fixed per-subject offset plus a clock drift common to all subjects.

Model: lat(t) = b + k * t   (ms; time of the QRS field in the EEG minus the ECG
R-peak, for a beat at time t in seconds). The cardiac event that the ECG marks
at time t_R appears in the EEG at t_R + lat(t_R).

Estimation uses ONLY the first `fit_frac` (70 %) of each recording, so the
evaluated last 30 % never contributes:
  1. Drift k: per training subject, QRS-field latency in 60 s segments inside
     the first 70 % (GFP maximum of the R-locked 10-40 Hz EEG average), linear
     fit; k = median slope over training subjects with a clean fit.
  2. Offset b, every subject: R-locked 10-40 Hz average over the first 70 %
     with drift-compensated R times (R + k t), GFP maximum within the search
     window. A window wider than half an RR interval (e.g. +-1000 ms) contains
     the neighbouring beats too; heart-rate variability smears their QRS in the
     R-locked average, so the global maximum identifies the correct beat
     pairing even when |offset| > RR/2.
  3. Reliability: GFP peak / median (snr) and agreement of b estimated
     separately on the two halves of the first 70 % (|b1 - b2| in ms).

Output: JSON {"drift_ms_per_min", "fit_frac", "subjects": {sid: {...}}}.

Usage (cluster, from progetti/):
    python3 -m src.data.estimate_sync --data-dir ../dati/WP2 \
        --split data/split_tiered.json --output data/sync_table.json --workers 5
"""

import argparse
import json
from multiprocessing import Pool

import numpy as np
import scipy.signal as sps

from src.data.preprocess import load_subject, preprocess_subject

FS = 500
BAND = (10.0, 40.0)
HALF_MS = 450.0                  # default search window +-450 ms around R (--half-window-ms)
SEG_S = 60.0


def _load_hf(data_dir, sid, fit_frac):
    """10-40 Hz EEG of the first fit_frac of the recording, R-peaks and length T."""
    eeg, ecg, rp = load_subject(data_dir, sid)
    T = min(eeg.shape[1], ecg.shape[0])
    eeg, _ = preprocess_subject(eeg[:, :T], ecg[:T])
    end = int(fit_frac * T)
    sos = sps.butter(4, BAND, btype="band", fs=FS, output="sos")
    x = sps.sosfiltfilt(sos, eeg[:, :end], axis=1)
    rp = rp[(rp >= 0) & (rp < T)]
    return x, rp, T, end


def field_latency(x, events, half_ms=HALF_MS, return_dominance=False):
    """GFP maximum (ms, relative to the events) of the event-locked average, and snr.

    With return_dominance, also max GFP / largest GFP value farther than 150 ms
    from the maximum (> 1: the chosen beat pairing beats the neighbouring ones).
    """
    half = int(round(half_ms * FS / 1000))
    ev = np.asarray(np.round(events), dtype=int)
    ev = ev[(ev - half >= 0) & (ev + half < x.shape[1])]
    if len(ev) < 20:
        return np.nan, np.nan, len(ev)
    acc = np.zeros((x.shape[0], 2 * half + 1))
    for e in ev:
        acc += x[:, e - half:e + half + 1]
    A = acc / len(ev)
    A -= A.mean(axis=1, keepdims=True)
    g = A.std(axis=0)
    i = int(np.argmax(g))
    out = (float((i - half) / FS * 1000), float(g.max() / np.median(g)), len(ev))
    if return_dominance:
        far = np.abs(np.arange(len(g)) - i) > int(0.15 * FS)
        out = out + (float(g[i] / g[far].max()) if far.any() else np.nan,)
    return out


def segment_slope(job):
    """Per-subject drift (ms/min) from 60 s segments inside the first fit_frac."""
    sid, data_dir, fit_frac, half_ms = job
    x, rp, T, end = _load_hf(data_dir, sid, fit_frac)
    seg = int(SEG_S * FS)
    c, l = [], []
    for s0 in range(0, end - seg + 1, seg):
        lat, snr, n = field_latency(x, rp[(rp >= s0) & (rp < s0 + seg)], half_ms)
        if np.isfinite(lat) and snr >= 3:
            c.append((s0 + seg / 2) / FS)
            l.append(lat)
    if len(c) < 3:
        return sid, None
    c, l = np.array(c), np.array(l)
    fit = np.polyfit(c, l, 1)
    resid = float(np.median(np.abs(l - np.polyval(fit, c))))
    return sid, {"slope_ms_per_min": float(fit[0] * 60), "resid_ms": resid, "n_seg": int(len(c))}


def subject_offset(job):
    """Offset b (ms at t = 0) with drift-compensated R times, plus half-split agreement."""
    sid, data_dir, fit_frac, k_ms_per_s, half_ms = job
    x, rp, T, end = _load_hf(data_dir, sid, fit_frac)
    rp = rp[rp < end]
    # shift each R by the drift accumulated at its time, so all beats share lat = b
    ev = rp + (k_ms_per_s * rp / FS) * FS / 1000
    b, snr, n, dom = field_latency(x, ev, half_ms, return_dominance=True)
    mid = end // 2
    b1, snr1, _ = field_latency(x, ev[rp < mid], half_ms)
    b2, snr2, _ = field_latency(x, ev[rp >= mid], half_ms)
    return sid, {"offset_ms": b, "snr": snr, "dominance": dom, "n_beats": n, "offset_half1_ms": b1, "offset_half2_ms": b2,
                 "half_disagreement_ms": float(abs(b1 - b2)) if np.isfinite(b1) and np.isfinite(b2) else None,
                 "T": int(T), "fit_end": int(end)}


def main():
    p = argparse.ArgumentParser(description="Estimate per-subject EEG-ECG synchronisation")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", required=True, help="split json (drift is estimated on its train subjects)")
    p.add_argument("--output", default="data/sync_table.json")
    p.add_argument("--fit-frac", type=float, default=0.7)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-resid-ms", type=float, default=10.0)
    p.add_argument("--min-snr", type=float, default=4.0)
    p.add_argument("--max-half-disagreement-ms", type=float, default=10.0)
    p.add_argument("--half-window-ms", type=float, default=HALF_MS,
                   help="search window around R (ms); > RR/2 resolves offsets beyond half a beat")
    args = p.parse_args()

    split = json.load(open(args.split))
    sids = split["train"] + split["val"] + split["test"]
    with Pool(args.workers) as pool:
        slopes = dict(pool.map(segment_slope, [(s, args.data_dir, args.fit_frac, args.half_window_ms) for s in split["train"]]))
        clean = [v["slope_ms_per_min"] for v in slopes.values() if v and v["resid_ms"] <= args.max_resid_ms]
        k_min = float(np.median(clean))
        print(f"drift from {len(clean)} training subjects: {k_min:.3f} ms/min "
              f"(IQR {np.percentile(clean, 25):.2f}..{np.percentile(clean, 75):.2f})", flush=True)
        k_s = k_min / 60
        offs = dict(pool.map(subject_offset, [(s, args.data_dir, args.fit_frac, k_s, args.half_window_ms) for s in sids]))

    for sid, v in offs.items():
        v["reliable"] = bool(np.isfinite(v["offset_ms"]) and v["snr"] >= args.min_snr
                             and v["half_disagreement_ms"] is not None
                             and v["half_disagreement_ms"] <= args.max_half_disagreement_ms)
        v["set"] = "train" if sid in split["train"] else ("val" if sid in split["val"] else "test")
    out = {"model": "lat(t) = offset_ms + drift_ms_per_min * t_min; QRS field in EEG minus ECG R",
           "drift_ms_per_min": k_min, "drift_n_train_subjects": len(clean), "fit_frac": args.fit_frac,
           "criteria": {"min_snr": args.min_snr, "max_half_disagreement_ms": args.max_half_disagreement_ms,
                        "half_window_ms": args.half_window_ms},
           "drift_per_train_subject": slopes, "subjects": offs}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    rel = [v for v in offs.values() if v["reliable"]]
    o = np.array([v["offset_ms"] for v in rel])
    print(f"reliable: {len(rel)}/{len(offs)}  offset median {np.median(o):.0f} ms, "
          f"IQR {np.percentile(o, 25):.0f}..{np.percentile(o, 75):.0f}")
    for st in ("train", "val", "test"):
        print(f"  {st}: {sum(v['reliable'] for v in offs.values() if v['set'] == st)}/"
              f"{sum(v['set'] == st for v in offs.values())} reliable")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
