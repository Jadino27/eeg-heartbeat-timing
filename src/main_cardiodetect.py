"""Entry point for CardioDetect R-peak detection training.

Usage:
    python -m src.main_cardiodetect \
        --data-dir ../dati/processed_cardio \
        --logdir runs/cardiodetect \
        --checkpoint-dir checkpoints/cardiodetect \
        --epochs 150 --patience 20 --lr 3e-4 --batch-size 64
"""
import argparse
import torch


def parse_args():
    p = argparse.ArgumentParser(description="CardioDetect R-peak detection")

    # Data
    p.add_argument("--data-dir", default="data/processed_cardio")
    p.add_argument("--logdir", default="runs/cardiodetect")
    p.add_argument("--checkpoint-dir", default="checkpoints/cardiodetect")

    # Training
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--batches-per-epoch", type=int, default=450)

    # Loss weights
    p.add_argument("--loss-weight-alpha", type=float, default=5.0,
                   help="WeightedMSE alpha (peak/background ratio)")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Contrastive loss weight")
    p.add_argument("--lambda-max", type=float, default=0.1,
                   help="Max DANN loss weight")
    p.add_argument("--lambda-warmup", type=int, default=10,
                   help="DANN warmup epochs (0 to lambda_max)")

    # Augmentation
    p.add_argument("--channel-drop-p", type=float, default=0.15)
    p.add_argument("--sigma", type=int, default=10,
                   help="Gaussian heatmap sigma in samples")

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

    # Data loaders
    from src.data.dataset import make_cardiodetect_loader

    train_loader = make_cardiodetect_loader(
        args.data_dir, "train", batch_size=args.batch_size,
        num_workers=args.num_workers, batches_per_epoch=args.batches_per_epoch,
        sigma=args.sigma, channel_drop_p=args.channel_drop_p,
    )
    val_loader = make_cardiodetect_loader(
        args.data_dir, "val", batch_size=min(args.batch_size, 14),
        num_workers=args.num_workers, sigma=args.sigma,
    )

    print(f"Train: {len(train_loader.dataset)} subjects, "
          f"{args.batches_per_epoch} batches/epoch")
    print(f"Val:   {len(val_loader.dataset)} subjects")

    # Model
    from src.models.cardio_detect import CardioDetect
    from src.models.dann import BinaryDANN

    model = CardioDetect().to(device)
    dann = BinaryDANN(embed_dim=128, hidden_dim=64).to(device)

    n_params_model = sum(p.numel() for p in model.parameters())
    n_params_dann = sum(p.numel() for p in dann.parameters())
    print(f"CardioDetect params: {n_params_model:,}")
    print(f"BinaryDANN params:   {n_params_dann:,}")

    # Train
    from src.training.cardiodetect_train import train_cardiodetect

    best_epoch = train_cardiodetect(
        args, model, dann, train_loader, val_loader, args.checkpoint_dir,
    )
    print(f"Done. Best epoch: {best_epoch}")


if __name__ == "__main__":
    main()
