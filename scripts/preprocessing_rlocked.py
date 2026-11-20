"""Heartbeat-locked EEG activity after each step of the dataset's preprocessing (DatiAndrea.m).

For every subject with a reliable EEG-ECG synchronization, the EEG is averaged around the ECG R-peaks
(moved to EEG time with the fitted synchronization model) and the RMS of that R-locked average is
compared across four stages:
    raw128   _raw.mat, 128 channels (band-pass 1-99 Hz + 50 Hz notch, as saved by DatiAndrea.m L67-73)
    sel90    the same data restricted to the 90 channels kept by DatiAndrea.m L78
    reref90  sel90 re-referenced to the average of the 90 channels
    prepro   _prepro.mat (ASR, ICA with ICLabel rejection, interpolation, average reference)
ASR and ICA component removal cannot be separated: the intermediate data are not saved.
All stages are filtered identically (0.5-40 Hz + 50 Hz notch, bandpass_notch of analyze_128ch.py).
Ratios are amplitude ratios (RMS of the R-locked average) relative to raw128.

Also records, per subject, the per-channel RMS of the raw128 R-locked average (order: channel_labels) and how many of the 10 channels with the largest R-locked RMS in raw128 are
among the 38 channels removed by DatiAndrea.m (base rate 38/128).

Usage: python3 scripts/preprocessing_rlocked.py
Output: eda_output/preprocessing_rlocked/ratios.json
"""

import json
import os
import sys

import numpy as np
import scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from analyze_128ch import bandpass_notch  # noqa: E402

FS = 500
PRE, POST = 150, 300            # -300 ... +600 ms around the R-peak
W = os.path.join(ROOT, "data/WP2")
OUT = os.path.join(ROOT, "eda_output/preprocessing_rlocked")


def rlocked_rms(eeg, r):
    """RMS over channels and time of the R-locked average (per-channel mean over the window removed).

    Parameters
    ----------
    eeg : ndarray, (C, T)
    r : ndarray of int, R-peak samples in EEG time

    Returns
    -------
    rms : float
    per_channel : ndarray, (C,)
    """
    r = r[(r - PRE >= 0) & (r + POST < eeg.shape[1])]
    avg = np.mean([eeg[:, k - PRE:k + POST] for k in r], axis=0)
    avg = avg - avg.mean(axis=1, keepdims=True)
    return float(np.sqrt((avg ** 2).mean())), np.sqrt((avg ** 2).mean(axis=1))


def subject(sid, sync):
    raw = sio.loadmat(os.path.join(W, f"{sid}_raw.mat"), squeeze_me=True, struct_as_record=False)["EEG"]
    pre = sio.loadmat(os.path.join(W, f"{sid}_prepro.mat"), squeeze_me=True,
                      struct_as_record=False)["EEG_prepro"]
    rp = np.asarray(sio.loadmat(os.path.join(W, f"{sid}.mat"))["R_peak"]).ravel().astype(int)
    xr = np.asarray(raw.data, float)
    xp = np.asarray(pre.data, float)
    assert abs(xr.shape[1] - xp.shape[1]) <= 1, (sid, xr.shape, xp.shape)   # P023: one extra sample in prepro
    n = min(xr.shape[1], xp.shape[1])
    xr, xp = xr[:, :n], xp[:, :n]
    rl = [c.labels for c in raw.chanlocs]
    pl = [c.labels for c in pre.chanlocs]
    assert len(rl) == 128 and len(pl) == 90, (sid, len(rl), len(pl))
    idx90 = [rl.index(lab) for lab in pl]

    s = sync["subjects"][sid]
    lat_ms = s["offset_ms"] + sync["drift_ms_per_min"] * rp / FS / 60
    r = np.round(rp + lat_ms * FS / 1000).astype(int)

    f128 = bandpass_notch(xr)
    f90 = f128[idx90]
    stages = {"raw128": f128, "sel90": f90, "reref90": f90 - f90.mean(axis=0, keepdims=True),
              "prepro": bandpass_notch(xp)}
    rms = {k: rlocked_rms(v, r) for k, v in stages.items()}
    top10 = np.argsort(rms["raw128"][1])[::-1][:10]
    kept = set(idx90)
    return {"sid": sid,
            "ratio": {k: rms[k][0] / rms["raw128"][0] for k in ("sel90", "reref90", "prepro")},
            "top10_removed": int(sum(i not in kept for i in top10)),
            "raw128_channel_rms": [float(f"{v:.5g}") for v in rms["raw128"][1]],
            "labels": rl}


def main():
    sync = json.load(open(os.path.join(ROOT, "eda_output/sync/sync_table.json")))
    sids = sorted(k for k, v in sync["subjects"].items() if v["reliable"])
    rows, labels = [], None
    for sid in sids:
        rows.append(subject(sid, sync))
        lab = rows[-1].pop("labels")
        labels = labels or lab
        assert lab == labels, f"{sid}: channel order differs"
        print(sid, {k: round(v, 3) for k, v in rows[-1]["ratio"].items()}, rows[-1]["top10_removed"], flush=True)
    summ = {k: dict(zip(("q25", "median", "q75"),
                        np.percentile([r["ratio"][k] for r in rows], [25, 50, 75]).round(4).tolist()))
            for k in ("sel90", "reref90", "prepro")}
    t = np.array([r["top10_removed"] for r in rows])
    summ["top10_removed"] = {"median": float(np.median(t)), "mean": float(t.mean()),
                             "base_rate": 10 * 38 / 128}
    os.makedirs(OUT, exist_ok=True)
    json.dump({"n": len(rows), "window_ms": [-PRE * 2, POST * 2], "channel_labels": labels, "summary": summ,
               "subjects": rows},
              open(os.path.join(OUT, "ratios.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
