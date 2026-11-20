"""
Entry point for Beat Counting diagnostic experiment.

The simplest cardiac task: predict R-peak count in 5s EEG windows.
If this fails (MAE >= 2 bpm), cardiac info doesn't generalize across subjects.

Usage:
    python -m src.main_beatcount \
        --data-dir data/processed_cardio \
        --logdir runs/beatcount_v1 \
        --epochs 100 --patience 20 \
        --lr 3e-4 --batch-size 64 \
        --warmup-epochs 5
"""

import argparse
import os

import torch

from .data.dataset import make_beatcount_loader
from .models.beat_counter import BeatCounter
from .training.beatcount_train import train_beatcount


def parse_args():
    parser = argparse.ArgumentParser(description="Beat Counting Diagnostic")

    parser.add_argument("--data-dir", default="data/processed_cardio")
    parser.add_argument("--logdir", default="runs/beatcount")
    parser.add_argument("--checkpoint-dir", default="checkpoints/beatcount")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batches-per-epoch", type=int, default=450)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    print(f"Device: {device}")

    # Data loaders
    print("Loading data...")
    train_loader = make_beatcount_loader(
        args.data_dir, "train", args.batch_size,
        num_workers=args.num_workers,
        batches_per_epoch=args.batches_per_epoch,
    )
    val_loader = make_beatcount_loader(
        args.data_dir, "val", min(args.batch_size, 14),
        num_workers=args.num_workers,
        batches_per_epoch=100,
    )
    print(f"Train: {len(train_loader.dataset)} subjects, "
          f"{len(train_loader)} batches/epoch")
    print(f"Val:   {len(val_loader.dataset)} subjects, "
          f"{len(val_loader)} batches/epoch")

    # Model
    n_train_subjects = len(train_loader.dataset)
    model = BeatCounter(n_subjects=n_train_subjects).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BeatCounter: {n_params:,} params")

    # Quick sanity check: what are the beat counts like?
    for batch in val_loader:
        _eeg, beat_count, _sid = batch
        print(f"Sample beat counts: {beat_count[:8].numpy()}")
        print(f"  mean={beat_count.mean():.2f}, "
              f"std={beat_count.std():.2f}, "
              f"range=[{beat_count.min():.0f}, {beat_count.max():.0f}]")
        break

    # Train
    best_epoch = train_beatcount(
        args, model, train_loader, val_loader,
        save_dir=args.checkpoint_dir,
    )
    print(f"\nDone. Best epoch: {best_epoch}")


if __name__ == "__main__":
    main()
