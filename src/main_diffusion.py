"""Entry point for CardioWave diffusion training.

Usage:
    python -m src.main_diffusion \
        --data-dir ../dati/processed_cardio \
        --logdir runs/cardiowave \
        --checkpoint-dir checkpoints/cardiowave \
        --epochs 200 --patience 30 --batch-size 32
"""
import argparse
import torch


def parse_args():
    p = argparse.ArgumentParser(description="CardioWave: diffusion ECG from EEG")

    # Data
    p.add_argument("--data-dir", default="data/processed_cardio")
    p.add_argument("--eeg-channels", type=int, default=128,
                   help="Number of conditioning channels in {sid}_eeg.npy "
                        "(128 raw EEG, or 1 for a per-subject virtual channel)")
    p.add_argument("--concat-cond", action="store_true",
                   help="Also feed the conditioning signal to the U-Net input by "
                        "channel concatenation [x_t, cond*m, m] (aligned conditioning)")
    p.add_argument("--t-high-frac", type=float, default=0.0,
                   help="Fraction of each batch with t drawn from [t_high_min, T)")
    p.add_argument("--t-high-min", type=int, default=900)
    p.add_argument("--logdir", default="runs/cardiowave")
    p.add_argument("--checkpoint-dir", default="checkpoints/cardiowave")

    # Training
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--batches-per-epoch", type=int, default=450)

    # Diffusion
    p.add_argument("--diffusion-T", type=int, default=1000)
    p.add_argument("--cfg-drop-prob", type=float, default=0.3)
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--cfg-scale", type=float, default=1.0,
                   help="CFG scale for validation sampling")
    p.add_argument("--prediction-type", default="v",
                   choices=["epsilon", "v"],
                   help="Prediction target: epsilon (noise) or v (Salimans & Ho 2022)")
    p.add_argument("--clamp-range", type=float, default=10.0,
                   help="Clamp x0_pred to [-val, val] during DDIM sampling")

    # EMA
    p.add_argument("--ema-decay", type=float, default=0.9999)

    # Validation
    p.add_argument("--val-samples", type=int, default=32,
                   help="Number of samples to generate for validation metrics")

    # System
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default=None)

    return p.parse_args()


def main():
    args = parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Data loaders -- reuse CardioDataset + make_phase1_loader (returns eeg, ecg, sid)
    from src.data.dataset import make_phase1_loader

    train_loader = make_phase1_loader(
        args.data_dir, "train", batch_size=args.batch_size,
        num_workers=args.num_workers, batches_per_epoch=args.batches_per_epoch,
    )
    val_loader = make_phase1_loader(
        args.data_dir, "val", batch_size=min(args.batch_size, 14),
        num_workers=args.num_workers, batches_per_epoch=100,
    )

    print(f"Train: {len(train_loader.dataset)} subjects, "
          f"{args.batches_per_epoch} batches/epoch")
    print(f"Val:   {len(val_loader.dataset)} subjects")

    # Model
    from src.models.cardio_wave import CardioWave

    model = CardioWave(
        eeg_channels=args.eeg_channels,
        concat_cond=args.concat_cond,
        t_high_frac=args.t_high_frac,
        t_high_min=args.t_high_min,
        T=args.diffusion_T,
        cfg_drop_prob=args.cfg_drop_prob,
        prediction_type=args.prediction_type,
        clamp_range=args.clamp_range,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"CardioWave params: {n_params:,}")
    print(f"Prediction type: {args.prediction_type}")
    print(f"CFG dropout: {args.cfg_drop_prob}")

    # Train
    from src.training.diffusion_train import train_diffusion

    best_epoch = train_diffusion(
        args, model, train_loader, val_loader,
        args.checkpoint_dir, device=device,
    )
    print(f"Done. Best epoch: {best_epoch}")


if __name__ == "__main__":
    main()
