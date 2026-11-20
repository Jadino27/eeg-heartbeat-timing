"""Eyes-closed / eyes-open content of every minimally filtered WP2 recording.

The provider's script (data/WP2/DatiAndrea.m L60-64) crops each recording from the
``eyec`` event to the event two positions after it, so the ``_raw.mat`` file keeps the
``eyeo`` (eyes-open) marker inside it. This scan reads the EEGLAB event table of every
``{sid}_raw.mat``, locates the eyes-open marker, relates it to the 70/30 time split used by
every protocol (first ``int(0.7*T)`` samples to fit, the rest to score) and checks the
condition change physiologically: alpha (8-12 Hz) power at the occipital electrode E75 (Oz
in the GSN-HydroCel-128 net) before vs after the marker, the power spectrum of E75 in each part
(Welch, 2-s Hann segments, 0.5-40 Hz) and the blink rate in each part. Blinks are counted on a
vertical electro-oculogram proxy, mean(E25, E8) - mean(E126, E127) (electrodes above minus below
the eyes), band-passed at 0.5-8 Hz: peaks of the absolute value above 8 robust standard deviations
(1.4826 x MAD over the whole recording), at least 300 ms apart.

Output: eda_output/json/eyes_condition.json
    {"subjects": {sid: {...}}, "sync_reliable": [...], "summary_69": {...}, "summary_93": {...}}

Usage
-----
    python3 scripts/eyes_condition_scan.py --data-dir data/WP2
"""
import argparse
import json
import os

import numpy as np
import scipy.io as sio
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

FS = 500
FIT_FRAC = 0.7
OZ = "E75"
VEOG_UP, VEOG_DOWN = ("E25", "E8"), ("E126", "E127")
F_MAX = 40.0


def _blinks(data, labels, k):
    """Blinks per minute before and after sample k (see module docstring)."""
    up = np.mean([data[labels.index(c)] for c in VEOG_UP], axis=0)
    down = np.mean([data[labels.index(c)] for c in VEOG_DOWN], axis=0)
    v = sosfiltfilt(butter(4, [0.5, 8], "bandpass", fs=FS, output="sos"), (up - down).astype(np.float64))
    rsd = 1.4826 * np.median(np.abs(v - np.median(v)))
    pk, _ = find_peaks(np.abs(v), height=8 * rsd, distance=int(0.3 * FS))
    return float(np.sum(pk < k) / (k / FS / 60)), float(np.sum(pk >= k) / ((len(v) - k) / FS / 60))


def _scan(path):
    """Event table, length, and occipital alpha power before/after the eyes-open marker.

    Parameters
    ----------
    path : str
        Path to ``{sid}_raw.mat`` (EEGLAB struct ``EEG``).

    Returns
    -------
    dict
        events (list of [type, latency in samples, 1-based]), T, eyeo sample, alpha powers.
    """
    eeg = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["EEG"]
    ev = np.atleast_1d(eeg.event)
    events = [[str(e.type), float(e.latency)] for e in ev]
    data = eeg.data
    T = int(data.shape[1])
    labels = [str(c.labels) for c in np.atleast_1d(eeg.chanlocs)]
    eo = [lat for typ, lat in events if typ == "eyeo"]
    out = {"events": events, "T": T, "eyeo_sample": int(round(eo[0])) - 1 if eo else None}
    if eo:
        k = out["eyeo_sample"]
        x = np.asarray(data[labels.index(OZ)], dtype=np.float64)
        p = {}
        for name, seg in (("closed", x[:k]), ("open", x[k:])):
            f, pxx = welch(seg, fs=FS, nperseg=2 * FS)
            band = (f >= 8) & (f <= 12)
            p[name] = float(np.trapz(pxx[band], f[band]))
            keep = (f >= 0.5) & (f <= F_MAX)
            out["psd_freq"] = f[keep].tolist()
            out[f"psd_{name}"] = pxx[keep].tolist()
        out["blinks_closed_per_min"], out["blinks_open_per_min"] = _blinks(data, labels, k)
        out["alpha_closed"] = p["closed"]
        out["alpha_open"] = p["open"]
        out["alpha_ratio_closed_over_open"] = p["closed"] / p["open"]
    return out


def _summary(rows):
    """Median and range of the fields that describe the two conditions."""
    frac = np.array([r["eyeo_frac"] for r in rows])
    ec = np.array([r["eyes_closed_min"] for r in rows])
    eo = np.array([r["eyes_open_min"] for r in rows])
    ratio = np.array([r["alpha_ratio_closed_over_open"] for r in rows])
    scored_open = np.array([r["scored_open_frac"] for r in rows])
    bc = np.array([r["blinks_closed_per_min"] for r in rows])
    bo = np.array([r["blinks_open_per_min"] for r in rows])
    return {
        "n": len(rows),
        "eyeo_frac_median": float(np.median(frac)), "eyeo_frac_min": float(frac.min()),
        "eyeo_frac_max": float(frac.max()),
        "eyes_closed_min_median": float(np.median(ec)), "eyes_closed_min_min": float(ec.min()),
        "eyes_closed_min_max": float(ec.max()),
        "eyes_open_min_median": float(np.median(eo)), "eyes_open_min_min": float(eo.min()),
        "eyes_open_min_max": float(eo.max()),
        "n_scored_all_open": int((scored_open == 1.0).sum()),
        "scored_open_frac_median": float(np.median(scored_open)),
        "fit_open_frac_median": float(np.median([r["fit_open_frac"] for r in rows])),
        "alpha_ratio_median": float(np.median(ratio)), "alpha_ratio_min": float(ratio.min()),
        "alpha_ratio_max": float(ratio.max()), "n_alpha_drop": int((ratio > 1).sum()),
        "blinks_closed_median": float(np.median(bc)), "blinks_open_median": float(np.median(bo)),
        "n_more_blinks_open": int((bo > bc).sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="data/WP2")
    ap.add_argument("--split", default="data/split_sync.json")
    ap.add_argument("--out", default="eda_output/json/eyes_condition.json")
    a = ap.parse_args()

    sids = sorted(f[:-8] for f in os.listdir(a.data_dir) if f.endswith("_raw.mat"))
    split = json.load(open(a.split))
    reliable = sorted(set(split["train"]) | set(split["val"]) | set(split["test"]))

    subj = {}
    for sid in sids:
        r = _scan(os.path.join(a.data_dir, f"{sid}_raw.mat"))
        T, k = r["T"], r["eyeo_sample"]
        if k is not None:
            cut = int(FIT_FRAC * T)
            r["eyeo_frac"] = k / T
            r["eyes_closed_min"] = k / FS / 60
            r["eyes_open_min"] = (T - k) / FS / 60
            r["scored_open_frac"] = (T - max(k, cut)) / (T - cut)   # share of the last 30 % with eyes open
            r["fit_open_frac"] = max(0, cut - k) / cut                # share of the first 70 % with eyes open
        subj[sid] = r
        print(f"{sid}  T={T}  eyeo={k}  " + (f"frac={r['eyeo_frac']:.3f}  "
              f"alpha closed/open={r['alpha_ratio_closed_over_open']:.2f}" if k is not None else "NO eyeo"))

    seqs = sorted({" > ".join(t for t, _ in r["events"]) for r in subj.values()})
    with_eo = [s for s in sids if subj[s]["eyeo_sample"] is not None]
    out = {
        "fit_frac": FIT_FRAC, "channel": OZ, "event_sequences": seqs,
        "n_files": len(sids), "n_with_eyeo": len(with_eo), "sync_reliable": reliable,
        "summary_93": _summary([subj[s] for s in with_eo]),
        "summary_69": _summary([subj[s] for s in reliable if s in with_eo]),
        "subjects": subj,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("event_sequences", "n_files", "n_with_eyeo")}, indent=1))
    print("69:", json.dumps(out["summary_69"], indent=1))
    print("93:", json.dumps(out["summary_93"], indent=1))


if __name__ == "__main__":
    main()
