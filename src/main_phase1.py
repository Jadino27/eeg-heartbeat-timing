"""
Entry point for CardioTranslator Phase 1: EEG Encoder Alignment.

Loads the frozen ECG autoencoder from Phase 0, then trains the EEG encoder
to produce aligned, subject-invariant latent representations.

Requires a trained Phase 0 checkpoint (best_phase0.pth).

Usage:
    python -m src.main_phase1 \
        --data-dir data/processed_cardio \
        --phase0-ckpt checkpoints/phase0/best_phase0.pth \
        --logdir runs/phase1 \
        --epochs 200 --patience 30 --lr 5e-4 --batch-size 64
"""

import argparse
import json
import os
import random

import numpy as np
import torch

from .data.dataset import make_phase1_loader
from .models.ecg_autoencoder import ECGEncoder, ECGDecoder
from .models.eeg_encoder import EEGEncoder
from .training.losses import SubjectClassifier
from .training.phase1_train import train_phase1
from .utils.experiment_logger import log_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="CardioTranslator Phase 1")

    parser.add_argument("--data-dir", default="data/processed_cardio")
    parser.add_argument("--phase0-ckpt", required=True,
                        help="Path to Phase 0 checkpoint (best_phase0.pth)")

    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="InfoNCE temperature (0.07 = SimCLR default)")
    parser.add_argument("--batches-per-epoch", type=int, default=450)

    parser.add_argument("--save-dir", default="checkpoints/phase1")
    parser.add_argument("--logdir", default="runs/phase1")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)

    return parser.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {args.device}")

    # --- Load Phase 0 checkpoint ---
    print(f"Loading Phase 0 checkpoint: {args.phase0_ckpt}")
    ckpt = torch.load(args.phase0_ckpt, map_location=args.device,
                      weights_only=False)
    print(f"  Phase 0 — epoch {ckpt['epoch']}, "
          f"val_r={ckpt.get('val_pearson_r', 'N/A')}")

    # Instantiate ECG encoder and decoder, then load Phase 0 weights.
    # The Phase 0 checkpoint stores the full autoencoder under key "model",
    # so we strip the "encoder." / "decoder." prefix to match each sub-module.
    ecg_encoder = ECGEncoder().to(args.device)
    ecg_decoder = ECGDecoder().to(args.device)

    autoencoder_state = ckpt["model"]
    enc_state = {k.replace("encoder.", ""): v
                 for k, v in autoencoder_state.items() if k.startswith("encoder.")}
    dec_state = {k.replace("decoder.", ""): v
                 for k, v in autoencoder_state.items() if k.startswith("decoder.")}
    ecg_encoder.load_state_dict(enc_state)
    ecg_decoder.load_state_dict(dec_state)
    print("  ECG encoder and decoder loaded from Phase 0")

    # --- Create trainable components ---
    # in_channels=128: the 128-channel raw EEG input (pre-ICA channel subset)
    eeg_encoder = EEGEncoder(in_channels=128).to(args.device)

    # Read training subjects from the dataset split file so the classifier
    # output dimension matches the actual number of training subjects exactly
    with open(os.path.join(args.data_dir, "split.json")) as f:
        n_train_subjects = len(json.load(f)["train"])
    subject_classifier = SubjectClassifier(
        n_subjects=n_train_subjects
    ).to(args.device)

    # Print parameter counts for experiment log
    n_eeg = sum(p.numel() for p in eeg_encoder.parameters())
    n_cls = sum(p.numel() for p in subject_classifier.parameters())
    n_ecg = sum(p.numel() for p in ecg_encoder.parameters())
    n_dec = sum(p.numel() for p in ecg_decoder.parameters())
    print(f"\nTrainable: EEG encoder {n_eeg:,} + classifier {n_cls:,} "
          f"= {n_eeg + n_cls:,}")
    print(f"Frozen:    ECG encoder {n_ecg:,} + decoder {n_dec:,} "
          f"= {n_ecg + n_dec:,}")

    # --- Data ---
    train_loader = make_phase1_loader(
        args.data_dir, "train", args.batch_size,
        num_workers=args.num_workers,
        batches_per_epoch=args.batches_per_epoch,
    )
    val_loader = make_phase1_loader(
        args.data_dir, "val", args.batch_size,
        num_workers=args.num_workers,
        batches_per_epoch=100,
    )
    print(f"Train: {len(train_loader)} batches/epoch, "
          f"Val: {len(val_loader)} batches/epoch")

    # --- Log experiment config ---
    log_experiment(args, args.logdir, extra={
        "phase": "Phase 1 — EEG Encoder Alignment",
        "trainable_params": n_eeg + n_cls,
        "frozen_params": n_ecg + n_dec,
        "n_train_subjects": n_train_subjects,
        "phase0_epoch": ckpt["epoch"],
        "phase0_val_r": ckpt.get("val_pearson_r"),
    })

    # --- Train ---
    train_phase1(
        args, eeg_encoder, ecg_encoder, ecg_decoder,
        subject_classifier, train_loader, val_loader, args.save_dir,
    )


if __name__ == "__main__":
    main()
