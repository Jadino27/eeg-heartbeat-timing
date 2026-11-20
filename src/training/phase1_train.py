"""
Training loop for CardioTranslator Phase 1: EEG Encoder Alignment.

Trains the EEG encoder to produce latent representations that:
  1. Are ALIGNED with ECG latents (InfoNCE loss)
  2. Are SUBJECT-INVARIANT (GRL + Subject Classifier)
  3. Can RECONSTRUCT ECG (MSE through frozen decoder)

The ECG encoder and decoder are frozen (weights from Phase 0).
Only the EEG encoder and Subject Classifier are trainable.

Three losses combined with curriculum weighting:
  L = L_nce + lambda(epoch) * L_grl + beta * L_mse

Lambda ramps from 0 to 1 (DANN schedule) — the adversary starts weak
and gradually increases pressure. Beta is calibrated on the first epoch
to balance loss magnitudes.

Uses mixed precision (fp16) to save VRAM for batch_size=64.
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .losses import InfoNCELoss, SubjectClassifier, dann_lambda, calibrate_beta


def train_phase1(args, eeg_encoder, ecg_encoder, ecg_decoder,
                 subject_classifier, train_loader, val_loader, save_dir):
    """Train the EEG encoder (Phase 1).

    Args:
        args: namespace with lr, epochs, patience, device, logdir,
              warmup_epochs, temperature
        eeg_encoder: EEGEncoder (trainable)
        ecg_encoder: ECGEncoder (frozen, from Phase 0)
        ecg_decoder: ECGDecoder (frozen, from Phase 0)
        subject_classifier: SubjectClassifier (trainable, has GRL built-in)
        train_loader: DataLoader yielding (eeg, ecg, subject_idx) batches
        val_loader: DataLoader for validation
        save_dir: directory for checkpoints

    Returns:
        best_epoch: epoch with best validation loss
    """
    os.makedirs(save_dir, exist_ok=True)
    writer = SummaryWriter(args.logdir) if args.logdir else None

    # Freeze Phase 0 components — weights must not move during Phase 1
    ecg_encoder.eval()
    ecg_decoder.eval()
    for p in ecg_encoder.parameters():
        p.requires_grad = False
    for p in ecg_decoder.parameters():
        p.requires_grad = False

    # Trainable: EEG encoder + subject classifier
    trainable_params = (
        list(eeg_encoder.parameters()) +
        list(subject_classifier.parameters())
    )

    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    # LR schedule: linear warmup (1e-6 → lr) then cosine decay.
    # Warmup prevents large gradient updates before the EEG encoder has
    # seen any ECG-aligned signal — critical when starting from random init.
    warmup = LinearLR(optimizer, start_factor=1e-6 / args.lr,
                      total_iters=args.warmup_epochs)
    cosine = CosineAnnealingLR(optimizer,
                                T_max=args.epochs - args.warmup_epochs)
    scheduler = SequentialLR(optimizer, [warmup, cosine],
                             milestones=[args.warmup_epochs])

    # Loss functions
    infonce = InfoNCELoss(temperature=args.temperature)
    mse_criterion = nn.MSELoss()
    ce_criterion = nn.CrossEntropyLoss()

    # Mixed precision (PyTorch 2.0+ API) — halves VRAM usage on T4
    use_amp = args.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    beta = None  # calibrated after seeing first few batches

    for epoch in range(args.epochs):
        t0 = time.time()
        lam = dann_lambda(epoch, args.epochs, args.warmup_epochs)

        # --- Training ---
        eeg_encoder.train()
        subject_classifier.train()

        train_nce_losses = []
        train_mse_losses = []
        train_grl_losses = []
        train_total_losses = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                          leave=False):
            eeg, ecg, sid = batch
            eeg = eeg.to(args.device)
            ecg = ecg.to(args.device)
            sid = sid.to(args.device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                # Forward: EEG encoder is trainable; ECG encoder+decoder frozen
                z_eeg = eeg_encoder(eeg)       # (B, 128, 125) trainable
                z_ecg = ecg_encoder(ecg)       # (B, 128, 125) frozen
                ecg_hat = ecg_decoder(z_eeg)   # (B, 1, 2500)  frozen decoder

                # Loss 1: InfoNCE — pull EEG and ECG latents together
                loss_nce = infonce(z_eeg, z_ecg)

                # Loss 2: MSE — reconstruction anchor prevents representation
                # collapse; keeps EEG latents semantically grounded in ECG space
                loss_mse = mse_criterion(ecg_hat, ecg)

                # Loss 3: Subject invariance via GRL — SubjectClassifier has
                # the gradient reversal layer built-in, so we just pass lam
                subj_logits = subject_classifier(z_eeg, lam=lam)
                loss_grl = ce_criterion(subj_logits, sid)

                # Calibrate beta after seeing a few batches so that
                # beta * L_mse ≈ L_nce at the start of training
                if beta is None and len(train_nce_losses) >= 5:
                    beta = calibrate_beta(
                        np.mean(train_nce_losses[-5:]),
                        np.mean(train_mse_losses[-5:]),
                    )
                    print(f"\n  Beta calibrated: {beta:.1f}")

                current_beta = beta if beta is not None else 10.0
                loss_total = loss_nce + lam * loss_grl + current_beta * loss_mse

            # Backward with mixed precision
            if scaler is not None:
                scaler.scale(loss_total).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()

            train_nce_losses.append(loss_nce.item())
            train_mse_losses.append(loss_mse.item())
            train_grl_losses.append(loss_grl.item())
            train_total_losses.append(loss_total.item())

        scheduler.step()

        avg_nce = np.mean(train_nce_losses)
        avg_mse = np.mean(train_mse_losses)
        avg_grl = np.mean(train_grl_losses)
        avg_total = np.mean(train_total_losses)

        # --- Validation (no gradient, no GRL) ---
        eeg_encoder.eval()
        val_nce_losses = []
        val_mse_losses = []

        with torch.no_grad():
            for batch in val_loader:
                eeg, ecg, sid = batch
                eeg = eeg.to(args.device)
                ecg = ecg.to(args.device)

                z_eeg = eeg_encoder(eeg)
                z_ecg = ecg_encoder(ecg)
                ecg_hat = ecg_decoder(z_eeg)

                val_nce_losses.append(infonce(z_eeg, z_ecg).item())
                val_mse_losses.append(mse_criterion(ecg_hat, ecg).item())

        val_nce = np.mean(val_nce_losses)
        val_mse = np.mean(val_mse_losses)
        # Val total mirrors train total (without GRL — adversary is training-only)
        val_total = val_nce + (beta or 10.0) * val_mse

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(f"Epoch {epoch+1:3d} | "
              f"nce={avg_nce:.4f} mse={avg_mse:.6f} grl={avg_grl:.4f} | "
              f"val_nce={val_nce:.4f} val_mse={val_mse:.6f} | "
              f"lam={lam:.3f} beta={beta or 10.0:.1f} lr={current_lr:.2e} | "
              f"{elapsed:.1f}s")

        if writer:
            writer.add_scalar("phase1/train_nce", avg_nce, epoch)
            writer.add_scalar("phase1/train_mse", avg_mse, epoch)
            writer.add_scalar("phase1/train_grl", avg_grl, epoch)
            writer.add_scalar("phase1/train_total", avg_total, epoch)
            writer.add_scalar("phase1/val_nce", val_nce, epoch)
            writer.add_scalar("phase1/val_mse", val_mse, epoch)
            writer.add_scalar("phase1/val_total", val_total, epoch)
            writer.add_scalar("phase1/lambda", lam, epoch)
            writer.add_scalar("phase1/beta", beta or 10.0, epoch)
            writer.add_scalar("phase1/lr", current_lr, epoch)

        # --- Early stopping on val_total ---
        if val_total < best_val_loss:
            best_val_loss = val_total
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save({
                "eeg_encoder": eeg_encoder.state_dict(),
                "subject_classifier": subject_classifier.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "val_nce": val_nce,
                "val_mse": val_mse,
                "val_total": val_total,
                "beta": beta,
                "lambda": lam,
            }, os.path.join(save_dir, "best_phase1.pth"))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch+1} "
                      f"(best: epoch {best_epoch})")
                break

    if writer:
        writer.close()

    print(f"\nPhase 1 complete. Best epoch: {best_epoch}, "
          f"val_total: {best_val_loss:.6f}")
    return best_epoch
