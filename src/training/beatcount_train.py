"""
Training loop for Beat Counting diagnostic experiment.

The simplest cardiac task: predict the number of R-peaks in a 5-second
EEG window. Uses HuberLoss (robust to outlier beat counts) + GRL for
subject invariance.

Success criterion: val MAE < 2.0 bpm (i.e., within ~1 beat per 5s window).
If this fails, cardiac information does not generalize across subjects.

Logs to TensorBoard: task loss, GRL loss, total loss, val MAE, DANN lambda.
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .losses import dann_lambda


def train_beatcount(args, model, train_loader, val_loader, save_dir: str) -> int:
    """Train the BeatCounter model.

    Args:
        args: namespace with lr, epochs, patience, device, logdir,
              warmup_epochs, total_epochs (for DANN schedule)
        model: BeatCounter instance (on device)
        train_loader: DataLoader yielding (eeg, beat_count, subject_idx) batches
        val_loader: DataLoader for validation
        save_dir: directory to save checkpoints

    Returns:
        best_epoch: epoch with best validation MAE
    """
    os.makedirs(save_dir, exist_ok=True)
    writer = SummaryWriter(args.logdir) if args.logdir else None

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    task_criterion = nn.HuberLoss(delta=1.0)
    subj_criterion = nn.CrossEntropyLoss()

    best_val_mae = float("inf")
    best_epoch = 0
    patience_counter = 0

    for epoch in range(args.epochs):
        t0 = time.time()
        lam = dann_lambda(epoch, args.epochs, warmup_epochs=args.warmup_epochs)

        # --- Training ---
        model.train()
        train_task_losses = []
        train_grl_losses = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                          leave=False):
            eeg, beat_count, subj_idx = batch
            eeg = eeg.to(args.device)
            beat_count = beat_count.float().to(args.device)
            subj_idx = subj_idx.to(args.device)

            pred_beats, subj_logits, _z = model(eeg, lam=lam)

            loss_task = task_criterion(pred_beats, beat_count)
            loss_grl = subj_criterion(subj_logits, subj_idx)
            loss = loss_task + lam * loss_grl

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Gradient clipping — prevents exploding gradients from GRL
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_task_losses.append(loss_task.item())
            train_grl_losses.append(loss_grl.item())

        train_task_loss = np.mean(train_task_losses)
        train_grl_loss = np.mean(train_grl_losses)

        # --- Validation ---
        model.eval()
        val_maes = []
        val_task_losses = []

        with torch.no_grad():
            for batch in val_loader:
                eeg, beat_count, subj_idx = batch
                eeg = eeg.to(args.device)
                beat_count = beat_count.float().to(args.device)

                pred_beats, _logits, _z = model(eeg, lam=0.0)

                val_task_losses.append(task_criterion(pred_beats, beat_count).item())
                mae = torch.abs(pred_beats - beat_count).mean().item()
                val_maes.append(mae)

        val_task_loss = np.mean(val_task_losses)
        val_mae = np.mean(val_maes)

        # Convert MAE in beats/5s to MAE in bpm: beats/5s * 12 = bpm
        val_mae_bpm = val_mae * 12.0

        scheduler.step(val_mae)
        current_lr = optimizer.param_groups[0]["lr"]

        elapsed = time.time() - t0
        print(f"Epoch {epoch+1:3d} | "
              f"task={train_task_loss:.4f} | "
              f"grl={train_grl_loss:.4f} | "
              f"val_task={val_task_loss:.4f} | "
              f"val_MAE={val_mae:.3f} beats ({val_mae_bpm:.1f} bpm) | "
              f"lam={lam:.3f} | "
              f"lr={current_lr:.2e} | "
              f"{elapsed:.1f}s")

        if writer:
            writer.add_scalar("beatcount/train_task_loss", train_task_loss, epoch)
            writer.add_scalar("beatcount/train_grl_loss", train_grl_loss, epoch)
            writer.add_scalar("beatcount/val_task_loss", val_task_loss, epoch)
            writer.add_scalar("beatcount/val_mae_beats", val_mae, epoch)
            writer.add_scalar("beatcount/val_mae_bpm", val_mae_bpm, epoch)
            writer.add_scalar("beatcount/dann_lambda", lam, epoch)
            writer.add_scalar("beatcount/lr", current_lr, epoch)

        # --- Checkpoint on improvement ---
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "val_mae_beats": val_mae,
                "val_mae_bpm": val_mae_bpm,
                "val_task_loss": val_task_loss,
            }, os.path.join(save_dir, "best_beatcount.pth"))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch+1} "
                      f"(best: epoch {best_epoch}, "
                      f"val_MAE={best_val_mae:.3f} beats "
                      f"({best_val_mae * 12:.1f} bpm))")
                break

        # Log success threshold
        if val_mae_bpm < 2.0:
            print(f"\nSuccess! val MAE = {val_mae_bpm:.1f} bpm < 2.0 bpm "
                  f"at epoch {epoch+1}")

    if writer:
        writer.close()

    best_mae_bpm = best_val_mae * 12.0
    print(f"\nBeat counting complete. Best epoch: {best_epoch}, "
          f"val_MAE: {best_val_mae:.3f} beats ({best_mae_bpm:.1f} bpm)")

    if best_mae_bpm >= 2.0:
        print("\n*** DIAGNOSTIC CONCLUSION: MAE >= 2 bpm ***")
        print("Cardiac information does not survive on the scalp in a "
              "generalizable (subject-invariant) way.")
    else:
        print("\n*** DIAGNOSTIC CONCLUSION: MAE < 2 bpm ***")
        print("Cardiac information IS present and generalizable! "
              "Proceed to full ECG reconstruction.")

    return best_epoch
