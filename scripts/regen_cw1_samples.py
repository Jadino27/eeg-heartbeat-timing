"""Regenerate CW-1 evaluation samples for the R-peak timing metric.

CW-1's checkpoint only loads with the frozen CW-1 model code
(archive/cw1_legacy). Windows, fixed per-window noise, metrics and the samples
file format are those of src/main_eval_diffusion.py (evaluate_split,
save_samples), so the output is directly comparable with CW-2..CW-4b and can be
scored by scripts/cw4b_peak_error.py.

Usage (on the cluster, from progetti/):
    python3 scripts/regen_cw1_samples.py --data-dir ../dati/processed_cardio \
        --checkpoint checkpoints/cardiowave/best_diffusion.pth \
        --output-dir evaluation_output/cardiowave_samples
"""

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from archive.cw1_legacy.cardio_wave import CardioWave as CardioWaveCW1  # noqa: E402
from src.data.dataset import CardioDataset  # noqa: E402
from src.main_eval_diffusion import evaluate_split, save_samples, print_summary  # noqa: E402
from src.training.diffusion_train import EMA  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="CW-1 sample regeneration")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--cfg-scales", nargs="+", type=float, default=[0.0, 1.0, 2.0])
    p.add_argument("--windows-per-subject", type=int, default=20)
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = CardioWaveCW1(eeg_channels=128).to(device)
    model.load_state_dict(ckpt["model"])
    if "ema" in ckpt:
        ema = EMA(model, decay=ckpt["ema"]["decay"])
        ema.load_state_dict(ckpt["ema"])
        ema.apply(model)
        print("Loaded EMA weights (CW-1 legacy model, epsilon prediction)")
    model.eval()

    all_results = {}
    for split in args.splits:
        dataset = CardioDataset(args.data_dir, split, load_eeg=True)
        store = {}
        all_results[split] = evaluate_split(
            model, dataset, split, cfg_scales=args.cfg_scales, n_windows=args.windows_per_subject,
            ddim_steps=args.ddim_steps, tolerance_ms=25.0, seed=args.seed, device=device,
            sample_store=store)
        save_samples(store, os.path.join(args.output_dir, f"samples_{split}.npz"))
    print_summary(all_results, args.cfg_scales, 25.0)
    with open(os.path.join(args.output_dir, "eval_results.json"), "w") as f:
        json.dump({"checkpoint": args.checkpoint, "model": "archive/cw1_legacy (7c2fb26)",
                   "cfg_scales": args.cfg_scales, "ddim_steps": args.ddim_steps,
                   "windows_per_subject": args.windows_per_subject, "seed": args.seed,
                   "results": all_results}, f, indent=2, default=str)


if __name__ == "__main__":
    main()
