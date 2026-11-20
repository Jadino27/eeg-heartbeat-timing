"""Write a compact copy of an evaluation samples file for local backup.

Drops the multi-channel conditioning arrays ({sid}/cond with C > 1, i.e. the raw
128-channel EEG of CW-1/CW-2), which are large and can be re-read from the data
directory via {sid}/start. Everything needed by cw4b_peak_error.py and
cw4b_waveform_analysis.py (gen_*, ecg, rpeaks, rpeaks_n, start) is kept.

Usage:
    python3 scripts/slim_samples.py IN.npz OUT.npz
"""

import sys

import numpy as np


def main():
    src, dst = sys.argv[1], sys.argv[2]
    d = np.load(src)
    keep = {k: d[k] for k in d.files if not (k.endswith("/cond") and d[k].shape[1] > 1)}
    np.savez_compressed(dst, **keep)
    print(f"{src}: kept {len(keep)}/{len(d.files)} arrays -> {dst}")


if __name__ == "__main__":
    main()
