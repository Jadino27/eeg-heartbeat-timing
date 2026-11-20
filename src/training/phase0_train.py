"""
Training loop for CardioTranslator Phase 0: ECG Autoencoder.

The simplest phase — just train an autoencoder to reconstruct ECG signals.
If this fails (Pearson r < 0.99), the latent space is not good enough
and Phase 1 will not work.

Logs to TensorBoard: train loss, val loss, val Pearson r, learning rate.
Saves best checkpoint based on val loss.
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


def pearson_r_batch(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute mean Pearson correlation for a batch of signals.

    Pearson r measures linear similarity: 1.0 = perfect reconstruction,
    0.0 = uncorrelated, -1.0 = inverted. We need > 0.99 to proceed.

    Args:
        pred: (B, 1, T) — predicted signals
        target: (B, 1, T) — target signals

    Returns:
        mean_r: float — average Pearson r across the batch
    """
    pred = pred.squeeze(1)      # (B, T)
    target = target.squeeze(1)  # (B, T)

    pred_c = pred - pred.mean(dim=1, keepdim=True)
    target_c = target - target.mean(dim=1, keepdim=True)

    num = (pred_c * target_c).sum(dim=1)
    den = torch.sqrt((pred_c ** 2).sum(dim=1) * (target_c ** 2).sum(dim=1))
    r = num / (den + 1e-8)

    return r.mean().item()


def train_phase0(args, model, train_loader, val_loader, save_dir: str) -> int:
    """Train the ECG autoencoder (Phase 0).

    Args:
        args: namespace with lr, epochs, patience, device, logdir
        model: ECGAutoencoder instance (on device)
        train_loader: DataLoader yielding (ecg, subject_idx) batches
        val_loader: DataLoader for validation
        save_dir: directory to save checkpoints

    Returns:
        best_epoch: epoch with best validation loss
    """
    os.makedirs(save_dir, exist_ok=True)
    writer = SummaryWriter(args.logdir) if args.logdir else None

    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    # Halve the learning rate if val_loss doesn't improve for 10 epochs.
    # patience=10 gives the model time to converge before reducing LR.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    for epoch in range(args.epochs):
        t0 = time.time()

        # --- Training ---
        model.train()
        train_losses = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                          leave=False):
            ecg, _sid = batch
            ecg = ecg.to(args.device)

            ecg_hat, _z = model(ecg)
            loss = criterion(ecg_hat, ecg)

            # set_to_none=True is faster than zero_grad() — avoids a memset
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        train_loss = np.mean(train_losses)

        # --- Validation ---
        model.eval()
        val_losses = []
        val_rs = []

        with torch.no_grad():
            for batch in val_loader:
                ecg, _sid = batch
                ecg = ecg.to(args.device)

                ecg_hat, _z = model(ecg)
                val_losses.append(criterion(ecg_hat, ecg).item())
                val_rs.append(pearson_r_batch(ecg_hat, ecg))

        val_loss = np.mean(val_losses)
        val_r = np.mean(val_rs)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        elapsed = time.time() - t0
        print(f"Epoch {epoch+1:3d} | "
              f"train_loss={train_loss:.6f} | "
              f"val_loss={val_loss:.6f} | "
              f"val_r={val_r:.4f} | "
              f"lr={current_lr:.2e} | "
              f"{elapsed:.1f}s")

        if writer:
            writer.add_scalar("phase0/train_loss", train_loss, epoch)
            writer.add_scalar("phase0/val_loss", val_loss, epoch)
            writer.add_scalar("phase0/val_pearson_r", val_r, epoch)
            writer.add_scalar("phase0/lr", current_lr, epoch)

        # --- Checkpoint on improvement ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "val_pearson_r": val_r,
            }, os.path.join(save_dir, "best_phase0.pth"))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch+1} "
                      f"(best: epoch {best_epoch}, val_loss={best_val_loss:.6f}, "
                      f"val_r={val_r:.4f})")
                break

        # Log success threshold — if we hit 0.99 we can already proceed to Phase 1
        if val_r > 0.99:
            print(f"\nSuccess! Pearson r = {val_r:.4f} > 0.99 at epoch {epoch+1}")

    if writer:
        writer.close()

    print(f"\nPhase 0 complete. Best epoch: {best_epoch}, "
          f"val_loss: {best_val_loss:.6f}")
    return best_epoch
