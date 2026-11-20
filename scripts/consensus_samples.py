"""Multi-sample consensus at inference (CW-7 improvement 3, no training).

For every evaluation window, N ECGs are generated from the same condition with different initial noise
(`main_eval_diffusion.py --noise-seed`, windows fixed by `--seed`). They are combined sample-wise into one
waveform, using only the generated signals (no knowledge of the real R-peaks):

  mean    pointwise mean of the N waveforms (approximates the posterior mean)
  median  pointwise median (robust to one sample placing a beat elsewhere)

The result is written in the `save_samples` npz format, so `cw4b_peak_error.py` scores it unchanged.

Usage
-----
python3 scripts/consensus_samples.py --method mean --cfgs 0.0 3.0 \
    --samples run_seed0/samples_val.npz run_seed1/samples_val.npz ... --output consensus/samples_val.npz
"""

import argparse
import os

import numpy as np

METHODS = ("mean", "median")


def consensus(stack, method):
    """Combine (N, n_windows, L) generated waveforms into (n_windows, L)."""
    if method == "mean":
        return stack.mean(axis=0)
    if method == "median":
        return np.median(stack, axis=0)
    raise ValueError(f"unknown method {method!r}")


def combine(paths, method, cfgs):
    """Consensus npz arrays from several runs on the same windows.

    All runs must share subjects, window starts and true ECG; metadata are copied from the first run.
    """
    runs = [np.load(p) for p in paths]
    ref = runs[0]
    sids = sorted({k.split("/", 1)[0] for k in ref.files})
    out = {}
    for sid in sids:
        for r, p in zip(runs[1:], paths[1:]):
            for field in ("start", "rpeaks", "rpeaks_n", "ecg"):
                if not np.array_equal(r[f"{sid}/{field}"], ref[f"{sid}/{field}"]):
                    raise ValueError(f"{p}: {sid}/{field} differs from {paths[0]} (different windows)")
        for cfg in cfgs:
            out[f"{sid}/gen_{cfg}"] = consensus(np.stack([r[f"{sid}/gen_{cfg}"] for r in runs]),
                                                method).astype(np.float32)
        for field in ("ecg", "cond", "start", "rpeaks", "rpeaks_n"):
            out[f"{sid}/{field}"] = ref[f"{sid}/{field}"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--samples", nargs="+", required=True, help="samples npz of the N runs (same windows)")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--cfgs", nargs="+", required=True, help="CFG keys to combine, e.g. 0.0 3.0")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    arrays = combine(args.samples, args.method, args.cfgs)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"consensus ({args.method}, N={len(args.samples)}) -> {args.output}")


if __name__ == "__main__":
    main()
