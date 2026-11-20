"""
Entry point for CardioTranslator Phase 0: ECG Autoencoder training.

Trains the ECG autoencoder to reconstruct ECG signals from their latent
representation. After training, the encoder and decoder are frozen and
reused in Phase 1.

Success criterion: Pearson r > 0.99 on validation set.

Usage:
    python -m src.main_phase0 \
        --data-dir data/processed_cardio \
        --logdir runs/phase0 \
        --epochs 200 --patience 20 --lr 1e-3
"""

import argparse
import random

import numpy as np
import torch

from .data.dataset import make_phase0_loader
from .models.ecg_autoencoder import ECGAutoencoder
from .training.phase0_train import train_phase0
from .utils.experiment_logger import log_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CardioTranslator Phase 0")

    parser.add_argument("--data-dir", default="data/processed_cardio",
                        help="Root directory containing train/val/test splits")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Initial learning rate for AdamW")
    parser.add_argument("--epochs", type=int, default=200,
                        help="Maximum number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=20,
                        help="Early stopping patience (epochs without val_loss improvement)")
    parser.add_argument("--batches-per-epoch", type=int, default=450,
                        help="Number of batches sampled per epoch (controls epoch length)")
    parser.add_argument("--save-dir", default="checkpoints/phase0",
                        help="Directory to save best_phase0.pth checkpoint")
    parser.add_argument("--logdir", default="runs/phase0",
                        help="TensorBoard log directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Reproducibility — fix all random sources before any model or data init
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {args.device}")

    # Data — ECG only. Phase 0 does not touch EEG at all.
    # batches_per_epoch caps how many batches are drawn per epoch, allowing
    # meaningful epoch-level checkpointing on a large dataset.
    train_loader = make_phase0_loader(
        args.data_dir, "train", args.batch_size,
        num_workers=args.num_workers,
        batches_per_epoch=args.batches_per_epoch,
    )
    val_loader = make_phase0_loader(
        args.data_dir, "val", args.batch_size,
        num_workers=args.num_workers,
        batches_per_epoch=100,
    )
    print(f"Train: {len(train_loader)} batches/epoch, "
          f"Val: {len(val_loader)} batches/epoch")

    # Model
    model = ECGAutoencoder().to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} params")

    # Log experiment config before training starts so we have a record
    # even if training crashes partway through
    log_experiment(args, args.logdir, extra={
        "model": "ECGAutoencoder",
        "model_params": n_params,
        "phase": "Phase 0 — ECG Autoencoder",
    })

    # Train
    train_phase0(args, model, train_loader, val_loader, args.save_dir)


if __name__ == "__main__":
    main()
