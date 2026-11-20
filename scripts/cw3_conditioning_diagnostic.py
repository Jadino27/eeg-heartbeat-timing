"""
Does the trained CW-3-oracle denoiser use its conditioning channel at all?

Direct probe of the network, independent of DDIM sampling: for the exact
evaluation windows (same deterministic positions/seed as main_eval_diffusion),
noise the true ECG to x_t at several timesteps and compare the denoiser's
clean-signal estimate x0_hat under three contexts:

    real   : the window's own virtual channel z_i
    null   : the learned null_cond (unconditional branch)
    shuffled: z from a window of a DIFFERENT subject

Reported per timestep, averaged over windows of each subject:
    rel_change  = ||x0_real - x0_null|| / ||x0_null - x_true||
                  (how much conditioning moves the estimate, relative to its error)
    r_real / r_null / r_shuf = corr(x0_hat, x_true)

If r_real ≈ r_null ≈ r_shuf at every t, the network ignores the context
(generator failure). If r_real > r_null at mid/high noise, the context is
used and the failure is in sampling / evaluation instead.

Usage (cluster):
    python3 scripts/cw3_conditioning_diagnostic.py --data-dir ../dati/processed_cardio_z \
        --checkpoint checkpoints/cw3_oracle/best_diffusion.pth \
        --subjects P047 P014 P099 P073 P031 P121 P068 --output evaluation_output/cw3_oracle/diagnostic.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.dataset import CardioDataset  # noqa: E402
from src.main_eval_diffusion import load_model_with_ema, sample_deterministic_windows  # noqa: E402

DEFAULT_TIMESTEPS = [100, 300, 500, 700, 900, 950, 980, 999]


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def x0_from_v(diff, x_t, t, v):
    ab = diff.alpha_bar.to(x_t.device)[t].view(-1, 1, 1)
    return ab.sqrt() * x_t - (1 - ab).sqrt() * v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--subjects", nargs="+", required=True)
    p.add_argument("--windows", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p.add_argument("--timesteps", nargs="+", type=int, default=DEFAULT_TIMESTEPS)
    p.add_argument("--raw-weights", action="store_true",
                   help="Use the raw (non-EMA) weights: needed mid-training, when the "
                        "EMA (decay 0.9999) still lags the model by ~20 epochs")
    args = p.parse_args()
    TIMESTEPS = args.timesteps
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, info = load_model_with_ema(args.checkpoint, device, use_ema=not args.raw_weights)
    model.eval()
    diff = model.diffusion

    # Collect the evaluation windows of each requested subject. Train subjects are
    # in-sample (their windows were seen in training): probing them separates
    # "mapping not learned" from "mapping learned but not transferable".
    windows = {}
    for split in ("train", "val", "test"):
        ds = CardioDataset(args.data_dir, split, load_eeg=True)
        for idx, sid in enumerate(ds.subjects):
            if sid in args.subjects:
                windows[sid] = sample_deterministic_windows(ds, idx, args.windows, args.seed)
    sids = [s for s in args.subjects if s in windows]
    # A pool of contexts from other subjects for the shuffled control
    pool = [(s, w[0]) for s in sids for w in windows[s]]

    rng = np.random.RandomState(0)
    out = {}
    with torch.no_grad():
        for sid in sids:
            res = {t: {"rel_change": [], "r_real": [], "r_null": [], "r_shuf": []} for t in TIMESTEPS}
            others = [e for s, e in pool if s != sid]
            for w_idx, (eeg, ecg, _, _) in enumerate(windows[sid]):
                x_true = ecg.view(1, 1, -1).to(device)
                eeg_real = eeg.to(device)
                eeg_shuf = others[rng.randint(len(others))].to(device)
                yes = torch.ones(1, dtype=torch.bool, device=device)
                ctx = {"real": (model._encode_context(eeg_real), eeg_real, yes),
                       "null": (model.null_cond.expand(1, -1, -1), eeg_real, ~yes),
                       "shuf": (model._encode_context(eeg_shuf), eeg_shuf, yes)}
                concat = getattr(model, "concat_cond", False)
                for t_val in TIMESTEPS:
                    g = torch.Generator(device=device).manual_seed(args.seed + w_idx * 7 + t_val)
                    noise = torch.randn(x_true.shape, generator=g, device=device)
                    t = torch.full((1,), t_val, device=device, dtype=torch.long)
                    x_t = diff.q_sample(x_true, t, noise)
                    x0 = {k: x0_from_v(diff, x_t, t, model(
                              x_t, t, c, model._cond_channels(e, pres) if concat else None))
                          for k, (c, e, pres) in ctx.items()}
                    err_null = (x0["null"] - x_true).norm()
                    res[t_val]["rel_change"].append(float((x0["real"] - x0["null"]).norm() / (err_null + 1e-12)))
                    for k in ("real", "null", "shuf"):
                        res[t_val][f"r_{k}"].append(corr(x0[k].flatten(), x_true.flatten()))
            out[sid] = {str(t): {k: float(np.mean(v)) for k, v in d.items()} for t, d in res.items()}
            print(f"\n{sid}   (alpha_bar: " + ", ".join(f"t{t}={float(diff.alpha_bar[t]):.4f}" for t in TIMESTEPS[-3:]) + ")")
            print(f"  {'t':>5}{'rel_change':>12}{'r_real':>9}{'r_null':>9}{'r_shuf':>9}{'real-null':>11}")
            for t in TIMESTEPS:
                d = out[sid][str(t)]
                print(f"  {t:>5}{d['rel_change']:>12.4f}{d['r_real']:>9.3f}{d['r_null']:>9.3f}"
                      f"{d['r_shuf']:>9.3f}{d['r_real'] - d['r_null']:>+11.4f}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"checkpoint": args.checkpoint, "timesteps": TIMESTEPS,
                   "alpha_bar": {str(t): float(diff.alpha_bar[t]) for t in TIMESTEPS},
                   "per_subject": out}, f, indent=2)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
