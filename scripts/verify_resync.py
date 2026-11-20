"""Verify a re-synchronised dataset: the QRS field in the EEG must sit on the ECG R-peak.

For every subject of a preprocessed dataset ({sid}_eeg.npy, {sid}_rpeaks.npy),
the R-locked average of the 10-40 Hz EEG is computed separately on the first
70 % (where the sync was estimated) and on the last 30 % (never used), and the
latency of its global-field-power maximum (+-1 s window) is reported. After a
correct re-synchronisation both should be ~0 ms; on the original dataset they
equal the per-subject offset.

Usage (cluster, from progetti/):
    python3 scripts/verify_resync.py --data-dir ../dati/processed_cardio_sync \
        --output eda_output/sync/verify_resync.json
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
from src.data.estimate_sync import field_latency  # noqa: E402

FS = 500


def subject(job):
    data_dir, sid = job
    eeg = np.load(os.path.join(data_dir, f"{sid}_eeg.npy"), mmap_mode="r")
    rp = np.load(os.path.join(data_dir, f"{sid}_rpeaks.npy")).astype(np.int64)
    T = eeg.shape[1]
    cut = int(0.7 * T)
    sos = sps.butter(4, (10, 40), btype="band", fs=FS, output="sos")
    x = sps.sosfiltfilt(sos, np.asarray(eeg, dtype=np.float64), axis=1)
    out = {"T": int(T)}
    for name, lo, hi in (("first70", 0, cut), ("last30", cut, T)):
        r = rp[(rp >= lo) & (rp < hi)]
        lat, snr, n, dom = field_latency(x, r, 1000.0, return_dominance=True)
        out[name] = {"lat_ms": lat, "snr": snr, "dominance": dom, "n_beats": n}
    return sid, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    split = json.load(open(os.path.join(a.data_dir, "split.json")))
    sids = a.subjects or (split["train"] + split["val"] + split["test"])
    with Pool(a.workers) as pool:
        res = dict(pool.map(subject, [(a.data_dir, s) for s in sids]))
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    json.dump({"data_dir": a.data_dir, "subjects": res}, open(a.output, "w"), indent=2)
    for seg in ("first70", "last30"):
        lat = np.array([v[seg]["lat_ms"] for v in res.values()])
        print(f"{seg}: n={len(lat)}  |lat| median {np.median(np.abs(lat)):.1f} ms, "
              f"within 4 ms {np.mean(np.abs(lat) <= 4):.2f}, within 10 ms {np.mean(np.abs(lat) <= 10):.2f}, "
              f"max |lat| {np.abs(lat).max():.0f} ms")
    bad = {s: (v["first70"]["lat_ms"], v["last30"]["lat_ms"]) for s, v in res.items()
           if abs(v["last30"]["lat_ms"]) > 10}
    print("last30 |lat| > 10 ms:", bad)


if __name__ == "__main__":
    main()
