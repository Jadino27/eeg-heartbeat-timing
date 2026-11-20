"""
Training loop for TemporalCardioNet.

Single-phase training with two losses:
  - TemporalInfoNCELoss: contrastive alignment of adjacent EEG windows
  - HuberLoss: beat count regression on all 96 windows per batch

Early stopping on val_beat_MAE (bpm). Logs to TensorBoard.
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .losses import TemporalInfoNCELoss, cross_modal_info_nce


def train_tcl(args, model, train_loader, val_loader, save_dir):
    """Train TemporalCardioNet with TCL + Beat Count.

    Args:
        args: namespace with lr, epochs, patience, device, logdir,
              warmup_epochs, beta, batch_size
        model: TemporalCardioNet on device
        train_loader: DataLoader yielding (anchor, pos, hard_neg,
                      beats_a, beats_b, beats_n, subj_idx)
        val_loader: DataLoader (same format, no channel dropout)
        save_dir: checkpoint directory

    Returns:
        best_epoch: int
    """
    os.makedirs(save_dir, exist_ok=True)
    writer = SummaryWriter(args.logdir) if args.logdir else None

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # CosineAnnealing: decays from lr to 1e-6 over all epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    tcl_criterion = TemporalInfoNCELoss(temperature=0.07)
    beat_criterion = nn.HuberLoss(delta=1.0)

    best_val_mae = float("inf")
    best_epoch = 0
    patience_counter = 0

    for epoch in range(args.epochs):
        t0 = time.time()

        # -- LR Warmup (linear, first warmup_epochs) --
        if epoch < args.warmup_epochs:
            warmup_lr = 1e-5 + (args.lr - 1e-5) * (epoch / args.warmup_epochs)
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        current_lr = optimizer.param_groups[0]["lr"]

        # === Training ===
        model.train()
        train_tcl_losses = []
        train_beat_losses = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                          leave=False):
            anchor, positive, hard_neg, ecg_anchor, beats_a, beats_b, beats_n, _ = batch
            anchor = anchor.to(args.device)
            positive = positive.to(args.device)
            hard_neg = hard_neg.to(args.device)

            # Stack all beat targets: (3*B,)
            all_beats = torch.cat([beats_a, beats_b, beats_n]).float().to(args.device)

            # Forward all three windows through the model
            # Stack into single tensor for efficient batched forward
            all_eeg = torch.cat([anchor, positive, hard_neg], dim=0)  # (3*B, 128, 2500)
            all_z, all_beat_pred, _ = model(all_eeg)  # (3*B, 128), (3*B,), _

            B = anchor.size(0)
            z_a = all_z[:B]          # anchors
            z_b = all_z[B:2*B]      # positives
            z_n = all_z[2*B:]       # hard negatives

            # TCL loss (only on anchors vs positives vs hard_negs)
            loss_tcl = tcl_criterion(z_a, z_b, z_n)

            # Beat count loss (on ALL 96 windows)
            loss_beat = beat_criterion(all_beat_pred, all_beats)

            loss = loss_tcl + args.beta * loss_beat

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_tcl_losses.append(loss_tcl.item())
            train_beat_losses.append(loss_beat.item())

        # Step scheduler (after warmup)
        if epoch >= args.warmup_epochs:
            scheduler.step()

        train_tcl = np.mean(train_tcl_losses)
        train_beat = np.mean(train_beat_losses)

        # === Validation ===
        model.eval()
        val_tcl_losses = []
        val_beat_maes = []

        with torch.no_grad():
            for batch in val_loader:
                anchor, positive, hard_neg, ecg_anchor, beats_a, beats_b, beats_n, _ = batch
                anchor = anchor.to(args.device)
                positive = positive.to(args.device)
                hard_neg = hard_neg.to(args.device)

                all_beats = torch.cat([beats_a, beats_b, beats_n]).float().to(args.device)
                all_eeg = torch.cat([anchor, positive, hard_neg], dim=0)
                all_z, all_beat_pred, _ = model(all_eeg)

                B = anchor.size(0)
                z_a, z_b, z_n = all_z[:B], all_z[B:2*B], all_z[2*B:]

                val_tcl_losses.append(tcl_criterion(z_a, z_b, z_n).item())

                # MAE in beats per 5s window -> convert to bpm (* 12)
                mae_beats = torch.abs(all_beat_pred - all_beats).mean().item()
                val_beat_maes.append(mae_beats)

        val_tcl = np.mean(val_tcl_losses)
        val_beat_mae = np.mean(val_beat_maes)
        val_beat_mae_bpm = val_beat_mae * 12.0

        elapsed = time.time() - t0

        print(f"Epoch {epoch+1:3d} | "
              f"tcl={train_tcl:.4f} beat={train_beat:.4f} | "
              f"val_tcl={val_tcl:.4f} val_MAE={val_beat_mae:.3f}b "
              f"({val_beat_mae_bpm:.1f}bpm) | "
              f"lr={current_lr:.2e} | {elapsed:.1f}s")

        if writer:
            writer.add_scalar("tcl/train_tcl_loss", train_tcl, epoch)
            writer.add_scalar("tcl/train_beat_loss", train_beat, epoch)
            writer.add_scalar("tcl/train_total_loss", train_tcl + args.beta * train_beat, epoch)
            writer.add_scalar("tcl/val_tcl_loss", val_tcl, epoch)
            writer.add_scalar("tcl/val_beat_mae_beats", val_beat_mae, epoch)
            writer.add_scalar("tcl/val_beat_mae_bpm", val_beat_mae_bpm, epoch)
            writer.add_scalar("tcl/lr", current_lr, epoch)

            # Log spatial mixer weights histogram every 10 epochs
            if epoch % 10 == 0:
                writer.add_histogram("tcl/spatial_mixer_weights",
                                     model.spatial_mixer.weight.data.cpu(), epoch)

        # === Checkpoint ===
        if val_beat_mae < best_val_mae:
            best_val_mae = val_beat_mae
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "val_beat_mae_beats": val_beat_mae,
                "val_beat_mae_bpm": val_beat_mae_bpm,
                "val_tcl_loss": val_tcl,
            }, os.path.join(save_dir, "best_tcl.pth"))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch+1} "
                      f"(best: epoch {best_epoch}, "
                      f"val_MAE={best_val_mae:.3f}b "
                      f"({best_val_mae * 12:.1f}bpm))")
                break

        if val_beat_mae_bpm < 2.0:
            print(f"\nTarget reached! val MAE = {val_beat_mae_bpm:.1f} bpm "
                  f"< 2.0 bpm at epoch {epoch+1}")

    if writer:
        writer.close()

    best_mae_bpm = best_val_mae * 12.0
    print(f"\nTCL training complete. Best epoch: {best_epoch}, "
          f"val_MAE: {best_val_mae:.3f}b ({best_mae_bpm:.1f}bpm)")

    if best_mae_bpm >= 5.0:
        print("\n*** RESULT: val MAE >= 5.0 bpm — no improvement over baseline ***")
    elif best_mae_bpm >= 2.0:
        print("\n*** RESULT: val MAE < 5.0 bpm — improvement, but below target ***")
    else:
        print("\n*** RESULT: val MAE < 2.0 bpm — cardiac info extractable! ***")

    return best_epoch


def train_align(args, model, projector, ecg_encoder, train_loader, val_loader,
                save_dir):
    """Train cross-modal alignment: EEG encoder + projector vs frozen ECG encoder.

    Args:
        args: namespace with lr, epochs, patience, device, logdir,
              warmup_epochs, alpha (TCL reg weight), batch_size
        model: TemporalCardioNet (loaded from TCL-v1 checkpoint)
        projector: CrossModalProjector (random init)
        ecg_encoder: ECGEncoder (frozen, from CT-P0)
        train_loader: DataLoader yielding (anchor, pos, hard_neg,
                      ecg_anchor, beats_a, beats_b, beats_n, subj_idx)
        val_loader: same format
        save_dir: checkpoint directory

    Returns:
        best_epoch: int
    """
    os.makedirs(save_dir, exist_ok=True)
    writer = SummaryWriter(args.logdir) if args.logdir else None

    # Freeze ECG encoder
    ecg_encoder.eval()
    for p in ecg_encoder.parameters():
        p.requires_grad = False

    # Dual learning rates: slow for backbone, normal for projector + TCL head
    backbone_params = list(model.spatial_mixer.parameters()) + \
                      list(model.patch_embed.parameters()) + \
                      list(model.transformer.parameters()) + \
                      list(model.bottleneck.parameters()) + \
                      [model.pos_encoding]
    head_params = list(projector.parameters()) + \
                  list(model.tcl_projector.parameters())

    lr_backbone = args.lr / 10
    lr_heads = args.lr

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_heads},
    ], weight_decay=1e-4)

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    tcl_criterion = TemporalInfoNCELoss(temperature=0.07)
    pool = nn.AdaptiveAvgPool1d(1)

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    for epoch in range(args.epochs):
        t0 = time.time()

        # LR Warmup (linear, first warmup_epochs)
        if epoch < args.warmup_epochs:
            frac = (epoch + 1) / args.warmup_epochs
            for i, pg in enumerate(optimizer.param_groups):
                base = lr_backbone if i == 0 else lr_heads
                pg["lr"] = 1e-6 + (base - 1e-6) * frac

        cur_lr_bb = optimizer.param_groups[0]["lr"]
        cur_lr_hd = optimizer.param_groups[1]["lr"]

        # === Training ===
        model.train()
        projector.train()
        train_cm_losses = []
        train_tcl_losses = []
        train_cm_accs = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                          leave=False):
            anchor, positive, hard_neg, ecg_anchor, beats_a, beats_b, beats_n, _ = batch
            anchor = anchor.to(args.device)
            positive = positive.to(args.device)
            hard_neg = hard_neg.to(args.device)
            ecg_anchor = ecg_anchor.to(args.device)

            # 1. EEG backbone: encode all 3 windows (stacked for efficiency)
            all_eeg = torch.cat([anchor, positive, hard_neg], dim=0)
            all_seq = model.encode_sequence(all_eeg)  # (3B, 256, 125)
            B = anchor.size(0)
            seq_a = all_seq[:B]       # anchor sequence
            seq_b = all_seq[B:2*B]    # positive sequence
            seq_n = all_seq[2*B:]     # hard neg sequence

            # 2. Cross-modal alignment on anchor
            eeg_proj = projector(seq_a)              # (B, 128, 125)
            eeg_vec = pool(eeg_proj).squeeze(-1)     # (B, 128)

            with torch.no_grad():
                ecg_seq = ecg_encoder(ecg_anchor)    # (B, 128, 125)
                ecg_vec = pool(ecg_seq).squeeze(-1)  # (B, 128)

            loss_cm, acc_cm = cross_modal_info_nce(eeg_vec, ecg_vec)

            # 3. TCL regularization (on all 3 windows)
            all_h = pool(all_seq).squeeze(-1)        # (3B, 256)
            all_z = model.tcl_projector(all_h)       # (3B, 128)
            all_z = F.normalize(all_z, dim=1)
            z_a, z_b, z_n = all_z[:B], all_z[B:2*B], all_z[2*B:]
            loss_tcl = tcl_criterion(z_a, z_b, z_n)

            # 4. Total loss
            loss = loss_cm + args.alpha * loss_tcl

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(projector.parameters()),
                max_norm=1.0
            )
            optimizer.step()

            train_cm_losses.append(loss_cm.item())
            train_tcl_losses.append(loss_tcl.item())
            train_cm_accs.append(acc_cm)

        if epoch >= args.warmup_epochs:
            scheduler.step()

        train_cm = np.mean(train_cm_losses)
        train_tcl = np.mean(train_tcl_losses)
        train_acc = np.mean(train_cm_accs)

        # === Validation ===
        model.eval()
        projector.eval()
        val_cm_losses = []
        val_tcl_losses = []
        val_cm_accs = []

        with torch.no_grad():
            for batch in val_loader:
                anchor, positive, hard_neg, ecg_anchor, beats_a, beats_b, beats_n, _ = batch
                anchor = anchor.to(args.device)
                positive = positive.to(args.device)
                hard_neg = hard_neg.to(args.device)
                ecg_anchor = ecg_anchor.to(args.device)

                all_eeg = torch.cat([anchor, positive, hard_neg], dim=0)
                all_seq = model.encode_sequence(all_eeg)
                B = anchor.size(0)
                seq_a, seq_b, seq_n = all_seq[:B], all_seq[B:2*B], all_seq[2*B:]

                eeg_proj = projector(seq_a)
                eeg_vec = pool(eeg_proj).squeeze(-1)
                ecg_seq = ecg_encoder(ecg_anchor)
                ecg_vec = pool(ecg_seq).squeeze(-1)

                loss_cm, acc_cm = cross_modal_info_nce(eeg_vec, ecg_vec)

                all_h = pool(all_seq).squeeze(-1)
                all_z = F.normalize(model.tcl_projector(all_h), dim=1)
                z_a, z_b, z_n = all_z[:B], all_z[B:2*B], all_z[2*B:]
                loss_tcl = tcl_criterion(z_a, z_b, z_n)

                val_cm_losses.append(loss_cm.item())
                val_tcl_losses.append(loss_tcl.item())
                val_cm_accs.append(acc_cm)

        val_cm = np.mean(val_cm_losses)
        val_tcl = np.mean(val_tcl_losses)
        val_acc = np.mean(val_cm_accs)
        elapsed = time.time() - t0

        print(f"Epoch {epoch+1:3d} | "
              f"cm={train_cm:.4f} tcl={train_tcl:.4f} acc={train_acc:.1f}% | "
              f"val_cm={val_cm:.4f} val_tcl={val_tcl:.4f} val_acc={val_acc:.1f}% | "
              f"lr_bb={cur_lr_bb:.2e} lr_hd={cur_lr_hd:.2e} | {elapsed:.1f}s")

        if writer:
            writer.add_scalar("align/train_cm_loss", train_cm, epoch)
            writer.add_scalar("align/train_tcl_loss", train_tcl, epoch)
            writer.add_scalar("align/train_cm_acc", train_acc, epoch)
            writer.add_scalar("align/val_cm_loss", val_cm, epoch)
            writer.add_scalar("align/val_tcl_loss", val_tcl, epoch)
            writer.add_scalar("align/val_cm_acc", val_acc, epoch)
            writer.add_scalar("align/lr_backbone", cur_lr_bb, epoch)
            writer.add_scalar("align/lr_heads", cur_lr_hd, epoch)

        # === Checkpoint on val cross-modal loss ===
        if val_cm < best_val_loss:
            best_val_loss = val_cm
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save({
                "model": model.state_dict(),
                "projector": projector.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "val_cm_loss": val_cm,
                "val_cm_acc": val_acc,
                "val_tcl_loss": val_tcl,
            }, os.path.join(save_dir, "best_align.pth"))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch+1} "
                      f"(best: epoch {best_epoch}, "
                      f"val_cm={best_val_loss:.4f}, val_acc={val_acc:.1f}%)")
                break

        # === Fail-fast: if still at chance after epoch 20, stop ===
        if epoch + 1 >= 20 and val_acc <= 5.0:
            print(f"\nFail-fast: val_acc={val_acc:.1f}% <= 5% after epoch {epoch+1}. "
                  f"No cross-modal correlation found. Stopping.")
            break

    if writer:
        writer.close()

    chance = 100.0 / args.batch_size
    print(f"\nAlignment training complete. Best epoch: {best_epoch}")
    print(f"Best val cross-modal loss: {best_val_loss:.4f}")
    print(f"Chance level: {chance:.1f}%")

    if val_acc > 10.0:
        print("\n*** RESULT: val accuracy > 10% -- cross-modal correlation found! ***")
    elif val_acc > 5.0:
        print("\n*** RESULT: val accuracy > 5% -- marginal signal, inconclusive ***")
    else:
        print("\n*** RESULT: val accuracy <= 5% -- no cross-modal correlation ***")

    return best_epoch
