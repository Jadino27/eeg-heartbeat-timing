"""
Entry point for CardioTranslator evaluation.

Loads the trained EEG encoder (Phase 1) and frozen ECG decoder (Phase 0),
runs inference on test subjects, and evaluates at three levels.

Uses non-overlapping 5-second windows with fixed stride for reproducibility.

Usage:
    python -m src.main_evaluate \
        --data-dir data/processed_cardio \
        --phase0-ckpt checkpoints/phase0/best_phase0.pth \
        --phase1-ckpt checkpoints/phase1/best_phase1.pth \
        --output-dir evaluation_output/cardiotranslator
"""

import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm

from .models.ecg_autoencoder import ECGDecoder
from .models.eeg_encoder import EEGEncoder
from .evaluation.evaluate_cardio import evaluate_window, aggregate_results


WINDOW_SAMPLES = 2500   # 5 seconds at 500 Hz
STRIDE_SAMPLES = 2500   # non-overlapping for evaluation


def parse_args():
    parser = argparse.ArgumentParser(description="CardioTranslator Evaluation")

    parser.add_argument("--data-dir", default="data/processed_cardio")
    parser.add_argument("--phase0-ckpt", required=True)
    parser.add_argument("--phase1-ckpt", required=True)
    parser.add_argument("--output-dir", default="evaluation_output/cardiotranslator")
    parser.add_argument("--split", default="test", choices=["val", "test"])

    return parser.parse_args()


def load_models(args):
    """Load the trained EEG encoder and frozen ECG decoder."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ECG decoder from Phase 0
    phase0 = torch.load(args.phase0_ckpt, map_location=device, weights_only=False)
    ecg_decoder = ECGDecoder().to(device)
    dec_state = {k.replace("decoder.", ""): v
                 for k, v in phase0["model"].items() if k.startswith("decoder.")}
    ecg_decoder.load_state_dict(dec_state)
    ecg_decoder.eval()

    # EEG encoder from Phase 1
    phase1 = torch.load(args.phase1_ckpt, map_location=device, weights_only=False)
    eeg_encoder = EEGEncoder(in_channels=128).to(device)
    eeg_encoder.load_state_dict(phase1["eeg_encoder"])
    eeg_encoder.eval()

    return eeg_encoder, ecg_decoder, device


def evaluate_subject(eeg_encoder, ecg_decoder, eeg_full, ecg_full, rpeaks, device):
    """Evaluate on all non-overlapping windows of one subject."""
    T = eeg_full.shape[1]
    results = []

    for start in range(0, T - WINDOW_SAMPLES + 1, STRIDE_SAMPLES):
        end = start + WINDOW_SAMPLES

        eeg_win = torch.from_numpy(eeg_full[:, start:end].copy()).unsqueeze(0)
        ecg_win_true = ecg_full[start:end]

        mask = (rpeaks >= start) & (rpeaks < end)
        win_rpeaks = rpeaks[mask] - start

        with torch.no_grad():
            eeg_win = eeg_win.to(device)
            z_eeg = eeg_encoder(eeg_win)
            ecg_hat = ecg_decoder(z_eeg)
            ecg_win_pred = ecg_hat.squeeze().cpu().numpy()

        result = evaluate_window(ecg_win_pred, ecg_win_true, win_rpeaks)
        results.append(result)

    return results


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    eeg_encoder, ecg_decoder, device = load_models(args)
    print(f"Models loaded. Device: {device}")

    with open(os.path.join(args.data_dir, "split.json")) as f:
        split_info = json.load(f)
    subjects = split_info[args.split]
    print(f"Evaluating {len(subjects)} {args.split} subjects")

    all_results = []
    per_subject = {}

    for sid in tqdm(subjects, desc="Evaluating"):
        eeg = np.load(os.path.join(args.data_dir, f"{sid}_eeg.npy"))
        ecg = np.load(os.path.join(args.data_dir, f"{sid}_ecg.npy"))
        rpeaks = np.load(os.path.join(args.data_dir, f"{sid}_rpeaks.npy"))

        subj_results = evaluate_subject(
            eeg_encoder, ecg_decoder, eeg, ecg, rpeaks, device
        )
        all_results.extend(subj_results)
        per_subject[sid] = aggregate_results(subj_results)

    overall = aggregate_results(all_results)

    print("\n" + "=" * 60)
    print("OVERALL RESULTS")
    print("=" * 60)
    print(f"\nLevel 1 — Heart Rate:")
    print(f"  HR MAE:      {overall['l1']['hr_mae_mean']:.2f} +/- "
          f"{overall['l1']['hr_mae_std']:.2f} bpm")
    print(f"  HR MAPE:     {overall['l1']['hr_mape_mean']:.2f}%")
    print(f"  HR Pearson r: {overall['l1']['hr_pearson_r']:.4f}")
    print(f"  RMSSD pred:   {overall['l1']['rmssd_pred_mean_ms']:.2f} ms")
    print(f"  RMSSD true:   {overall['l1']['rmssd_true_mean_ms']:.2f} ms")
    print(f"\nLevel 2 — R-peak Localization:")
    print(f"  F1:        {overall['l2']['f1']:.4f}")
    print(f"  Precision: {overall['l2']['precision']:.4f}")
    print(f"  Recall:    {overall['l2']['recall']:.4f}")
    print(f"  Timing:    {overall['l2']['timing_mae_ms']:.2f} ms")
    if overall["l2"]["spamming_flag"]:
        print(f"  ⚠ SPAM WARNING: Precision={overall['l2']['precision']:.3f} < 0.3 "
              f"with Recall={overall['l2']['recall']:.3f} > 0.8 — model is peak-spamming!")
    print(f"\nLevel 3 — Morphology:")
    print(f"  Pearson r: {overall['l3']['pearson_r_mean']:.4f} +/- "
          f"{overall['l3']['pearson_r_std']:.4f}")
    print(f"  RMSE:      {overall['l3']['rmse_mean']:.4f}")
    if "dtw_mean" in overall["l3"]:
        print(f"  DTW dist:  {overall['l3']['dtw_mean']:.4f}")

    print("\n--- Per-subject breakdown ---")
    for sid in sorted(per_subject.keys()):
        s = per_subject[sid]
        print(f"  {sid}: L1 MAE={s['l1']['hr_mae_mean']:.1f}bpm  "
              f"L2 F1={s['l2']['f1']:.3f}  "
              f"L3 r={s['l3']['pearson_r_mean']:.3f}")

    output = {
        "overall": overall,
        "per_subject": per_subject,
        "config": {
            "split": args.split,
            "n_subjects": len(subjects),
            "n_windows": len(all_results),
            "window_samples": WINDOW_SAMPLES,
            "stride_samples": STRIDE_SAMPLES,
        },
    }
    output_path = os.path.join(args.output_dir, "results.json")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
