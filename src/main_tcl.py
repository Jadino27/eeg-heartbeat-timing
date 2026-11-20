"""
Entry point for TemporalCardioNet training.

TCL intra-modal EEG learning with Beat Count supervision.
No ECG enters the model — only used for beat count targets.

Usage:
    python -m src.main_tcl \
        --data-dir data/processed_cardio \
        --logdir runs/tcl_v1 \
        --checkpoint-dir checkpoints/tcl \
        --epochs 200 --patience 30 \
        --lr 5e-4 --batch-size 32 \
        --warmup-epochs 5 \
        --channel-drop 0.3 \
        --neg-distance 60 \
        --beta 1.0 \
        --batches-per-epoch 450

    # Cross-modal alignment (TCL-v2):
    python -m src.main_tcl \
        --phase align \
        --data-dir data/processed_cardio \
        --logdir runs/tcl_v2 \
        --checkpoint-dir checkpoints/tcl_v2 \
        --tcl-checkpoint checkpoints/tcl/best_tcl.pth \
        --ecg-checkpoint checkpoints/cardiotranslator/best_ct_p0.pth \
        --epochs 100 --patience 20 \
        --lr 1e-4 --batch-size 32 \
        --alpha 0.5
"""

import argparse

import torch

from .data.dataset import make_tcl_loader
from .models.temporal_cardio_net import TemporalCardioNet, CrossModalProjector
from .models.ecg_autoencoder import ECGEncoder
from .training.tcl_train import train_tcl, train_align


def parse_args():
    parser = argparse.ArgumentParser(description="TemporalCardioNet TCL Training")

    # Data
    parser.add_argument("--data-dir", default="data/processed_cardio")
    parser.add_argument("--logdir", default="runs/tcl_v1")
    parser.add_argument("--checkpoint-dir", default="checkpoints/tcl")

    # Training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--batches-per-epoch", type=int, default=450)

    # Augmentation
    parser.add_argument("--channel-drop", type=float, default=0.3)
    parser.add_argument("--neg-distance", type=int, default=60,
                        help="Hard negative distance in seconds")

    # Phase selection
    parser.add_argument("--phase", choices=["tcl", "align"], default="tcl",
                        help="tcl = TCL-only (v1), align = cross-modal alignment (v2)")

    # Alignment-specific (only used with --phase align)
    parser.add_argument("--tcl-checkpoint", default=None,
                        help="Path to TCL-v1 checkpoint for alignment phase")
    parser.add_argument("--ecg-checkpoint", default=None,
                        help="Path to ECG autoencoder checkpoint (CT-P0)")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="TCL regularization weight for alignment")

    # System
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
    train_loader = make_tcl_loader(
        args.data_dir, "train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        batches_per_epoch=args.batches_per_epoch,
        channel_drop_prob=args.channel_drop,
        neg_distance_sec=args.neg_distance,
    )
    val_loader = make_tcl_loader(
        args.data_dir, "val",
        batch_size=min(args.batch_size, 14),
        num_workers=args.num_workers,
        batches_per_epoch=100,
        channel_drop_prob=0.0,  # no dropout for validation
        neg_distance_sec=args.neg_distance,
    )
    print(f"Train: {len(train_loader.dataset)} subjects, "
          f"{len(train_loader)} batches/epoch")
    print(f"Val:   {len(val_loader.dataset)} subjects, "
          f"{len(val_loader)} batches/epoch")

    if args.phase == "tcl":
        # Original TCL-v1 training (unchanged)
        model = TemporalCardioNet().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"TemporalCardioNet: {n_params:,} params")

        # Quick sanity check
        for batch in val_loader:
            _, _, _, _, beats_a, beats_b, beats_n, _ = batch
            all_beats = torch.cat([beats_a, beats_b, beats_n])
            print(f"Sample beat counts: {all_beats[:8].numpy()}")
            break

        best_epoch = train_tcl(
            args, model, train_loader, val_loader,
            save_dir=args.checkpoint_dir,
        )

    elif args.phase == "align":
        # TCL-v2: cross-modal alignment
        assert args.tcl_checkpoint, "--tcl-checkpoint required for --phase align"
        assert args.ecg_checkpoint, "--ecg-checkpoint required for --phase align"

        # Load TCL-pretrained EEG encoder
        model = TemporalCardioNet().to(device)
        ckpt = torch.load(args.tcl_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded TCL checkpoint from {args.tcl_checkpoint} "
              f"(epoch {ckpt['epoch']})")

        # Create projector
        projector = CrossModalProjector().to(device)
        n_proj = sum(p.numel() for p in projector.parameters())
        print(f"CrossModalProjector: {n_proj:,} params")

        # Load frozen ECG encoder
        ecg_encoder = ECGEncoder().to(device)
        ecg_ckpt = torch.load(args.ecg_checkpoint, map_location=device,
                              weights_only=False)
        # CT-P0 checkpoint has full autoencoder state_dict; extract encoder keys
        ecg_state = {}
        for k, v in ecg_ckpt["model"].items():
            if k.startswith("encoder."):
                ecg_state[k.replace("encoder.", "")] = v
        ecg_encoder.load_state_dict(ecg_state)
        print(f"Loaded ECG encoder from {args.ecg_checkpoint}")

        best_epoch = train_align(
            args, model, projector, ecg_encoder,
            train_loader, val_loader,
            save_dir=args.checkpoint_dir,
        )

    print(f"\nDone. Best epoch: {best_epoch}")


if __name__ == "__main__":
    main()
