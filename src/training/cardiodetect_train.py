"""Training loop for CardioDetect R-peak detection.

End-to-end training with composite loss:
    L_total = L_detect + alpha * L_contrastive + lambda(t) * L_dann

Logs per-epoch metrics to TensorBoard and stdout.
"""
import time
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import find_peaks
from torch.utils.tensorboard import SummaryWriter


# ── Loss ────────────────────────────────────────────────────────────────────

class WeightedMSELoss(nn.Module):
    """MSE with higher weight near R-peaks.

    weight_i = 1 + alpha * target_i
    With alpha=5: background=1, R-peak center=6 (6:1 ratio).
    """

    def __init__(self, alpha=5.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, pred, target):
        weight = 1.0 + self.alpha * target
        return (weight * (pred - target) ** 2).mean()


# ── Peak extraction & F1 ───────────────────────────────────────────────────

def extract_peaks(heatmap, threshold=0.3, min_distance=200):
    """Extract R-peak positions from predicted heatmap.

    Args:
        heatmap: 1D numpy array (2500,)
        threshold: minimum peak height
        min_distance: minimum samples between peaks (200 = 400ms = max 150 bpm)

    Returns:
        peaks: 1D array of peak sample indices
    """
    peaks, _ = find_peaks(heatmap, height=threshold, distance=min_distance)
    return peaks


def rpeak_f1(pred_peaks, true_peaks, tolerance=13):
    """Compute R-peak detection F1 with tolerance matching.

    Args:
        pred_peaks: array of predicted peak positions
        true_peaks: array of ground truth peak positions
        tolerance: max distance in samples for a match (13 ≈ ±25ms @ 500Hz)

    Returns:
        dict with f1, precision, recall, timing_mae_ms, n_tp, n_fp, n_fn
    """
    pred_peaks = np.array(pred_peaks)
    true_peaks = np.array(true_peaks)

    if len(pred_peaks) == 0 and len(true_peaks) == 0:
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0,
                "timing_mae_ms": 0.0, "n_tp": 0, "n_fp": 0, "n_fn": 0}
    if len(pred_peaks) == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0,
                "timing_mae_ms": 0.0, "n_tp": 0, "n_fp": 0, "n_fn": len(true_peaks)}
    if len(true_peaks) == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0,
                "timing_mae_ms": 0.0, "n_tp": 0, "n_fp": len(pred_peaks), "n_fn": 0}

    matched_true = set()
    tp = 0
    timing_errors = []

    for pp in pred_peaks:
        dists = np.abs(true_peaks - pp)
        nearest_idx = np.argmin(dists)
        if dists[nearest_idx] <= tolerance and nearest_idx not in matched_true:
            tp += 1
            matched_true.add(nearest_idx)
            timing_errors.append(dists[nearest_idx] * 2.0)  # samples → ms @ 500Hz

    fp = len(pred_peaks) - tp
    fn = len(true_peaks) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mae = float(np.mean(timing_errors)) if timing_errors else 0.0

    return {"f1": f1, "precision": precision, "recall": recall,
            "timing_mae_ms": mae, "n_tp": tp, "n_fp": fp, "n_fn": fn}


def make_rpeak_heatmap(rpeaks, length, sigma=10):
    """Standalone heatmap generation (for testing/eval outside dataset)."""
    heatmap = np.zeros(length, dtype=np.float32)
    positions = np.arange(length, dtype=np.float32)
    for rp in rpeaks:
        heatmap += np.exp(-0.5 * ((positions - rp) / sigma) ** 2)
    np.clip(heatmap, 0.0, 1.0, out=heatmap)
    return heatmap


def augment_eeg(eeg, amp_scale=(0.8, 1.2), jitter_samples=2, channel_drop_p=0.15):
    """Apply augmentation to EEG tensor (standalone function for testing).

    Args:
        eeg: (B, C, T) or (C, T) tensor
        amp_scale: (low, high) or None
        jitter_samples: max shift per channel, 0 to disable
        channel_drop_p: probability per channel, 0 to disable

    Returns:
        augmented tensor (same shape)
    """
    if eeg.dim() == 2:
        eeg = eeg.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False

    B, C, T = eeg.shape
    eeg = eeg.clone()

    if amp_scale is not None:
        low, high = amp_scale
        scales = torch.empty(B, C, 1, device=eeg.device).uniform_(low, high)
        eeg = eeg * scales

    if jitter_samples > 0:
        for b in range(B):
            for ch in range(C):
                shift = torch.randint(-jitter_samples, jitter_samples + 1, (1,)).item()
                if shift != 0:
                    eeg[b, ch] = torch.roll(eeg[b, ch], shift)

    if channel_drop_p > 0:
        drop_mask = torch.bernoulli(
            torch.full((B, C, 1), 1.0 - channel_drop_p, device=eeg.device)
        )
        eeg = eeg * drop_mask

    return eeg.squeeze(0) if squeeze else eeg


# ── Training loop ───────────────────────────────────────────────────────────

def train_cardiodetect(args, model, dann, train_loader, val_loader, save_dir):
    """End-to-end training with detection + contrastive + DANN losses.

    Args:
        args: namespace with lr, epochs, patience, alpha, lambda_max,
              lambda_warmup, warmup_epochs, logdir, loss_weight_alpha
        model: CardioDetect instance
        dann: BinaryDANN instance
        train_loader: DataLoader yielding (eeg, heatmap, subject_idx)
        val_loader: DataLoader yielding (eeg, heatmap, subject_idx)
        save_dir: directory for checkpoints

    Returns:
        best_epoch: int
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    device = next(model.parameters()).device
    detect_loss_fn = WeightedMSELoss(alpha=args.loss_weight_alpha)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(dann.parameters()),
        lr=args.lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6,
    )

    writer = SummaryWriter(args.logdir) if args.logdir else None

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Warmup LR
        if epoch <= args.warmup_epochs:
            warmup_lr = args.lr * epoch / args.warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        # DANN lambda schedule
        dann_lam = args.lambda_max * min(1.0, epoch / args.lambda_warmup)

        # Train
        model.train()
        dann.train()
        train_metrics = _run_epoch(
            model, dann, train_loader, detect_loss_fn,
            optimizer, device, dann_lam, args.alpha, is_train=True,
        )

        # LR step (after warmup)
        if epoch > args.warmup_epochs:
            scheduler.step()

        # Validate
        model.eval()
        dann.eval()
        with torch.no_grad():
            val_metrics = _run_epoch(
                model, dann, val_loader, detect_loss_fn,
                None, device, dann_lam, args.alpha, is_train=False,
            )

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        # Log
        log_line = (
            f"Epoch {epoch}/{args.epochs} — "
            f"train_det={train_metrics['detect_loss']:.4f} "
            f"train_dann={train_metrics['dann_loss']:.4f} | "
            f"val_det={val_metrics['detect_loss']:.4f} "
            f"val_f1={val_metrics['f1']:.3f} "
            f"val_mae={val_metrics['timing_mae_ms']:.1f}ms | "
            f"lr={lr:.2e} | {elapsed:.1f}s"
        )
        print(log_line, flush=True)

        if writer:
            for prefix, m in [("train", train_metrics), ("val", val_metrics)]:
                writer.add_scalar(f"detect/{prefix}_loss", m["detect_loss"], epoch)
                writer.add_scalar(f"detect/{prefix}_f1", m["f1"], epoch)
                writer.add_scalar(f"dann/{prefix}_loss", m["dann_loss"], epoch)
                writer.add_scalar(f"detect/{prefix}_timing_mae_ms", m["timing_mae_ms"], epoch)
            writer.add_scalar("meta/lr", lr, epoch)
            writer.add_scalar("meta/dann_lambda", dann_lam, epoch)

        # Checkpoint (best val F1)
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            patience_counter = 0
            ckpt = {
                "model": model.state_dict(),
                "dann": dann.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "val_f1": best_val_f1,
                "val_detect_loss": val_metrics["detect_loss"],
                "val_timing_mae_ms": val_metrics["timing_mae_ms"],
            }
            torch.save(ckpt, os.path.join(save_dir, "best_cardiodetect.pth"))
            print(f"  ✓ New best F1={best_val_f1:.3f} (saved)", flush=True)
        else:
            patience_counter += 1

        # Fail-fast
        if epoch == 30 and best_val_f1 < 0.30:
            print(f"FAIL-FAST: best F1={best_val_f1:.3f} < 0.30 at epoch 30. Stopping.")
            break

        # Early stopping
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch} (patience {args.patience}). "
                  f"Best: epoch {best_epoch}, F1={best_val_f1:.3f}")
            break

    if writer:
        writer.close()
    print(f"Training complete. Best epoch: {best_epoch}, F1: {best_val_f1:.3f}")
    return best_epoch


def _run_epoch(model, dann, loader, detect_loss_fn,
               optimizer, device, dann_lam, alpha, is_train):
    """Run one epoch of training or validation.

    Returns:
        dict with detect_loss, dann_loss, f1, timing_mae_ms
    """
    from tqdm import tqdm

    total_detect = 0.0
    total_dann = 0.0
    total_tp, total_fp, total_fn = 0, 0, 0
    timing_errors = []
    n_batches = 0

    pbar = tqdm(loader, desc="Train" if is_train else "Val", leave=False)
    for eeg, heatmap_target, subject_idx in pbar:
        eeg = eeg.to(device)
        heatmap_target = heatmap_target.to(device)
        subject_idx = subject_idx.to(device)

        # Forward
        heatmap_pred, embedding, _ = model(eeg)

        # Detection loss
        loss_detect = detect_loss_fn(heatmap_pred, heatmap_target)

        # DANN loss
        loss_dann = _compute_dann_loss(dann, embedding, subject_idx, dann_lam)

        # Total loss (contrastive deferred — set to 0)
        loss = loss_detect + dann_lam * loss_dann

        if is_train and optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(dann.parameters()), max_norm=1.0
            )
            optimizer.step()

        # Metrics
        total_detect += loss_detect.item()
        total_dann += loss_dann.item()

        # R-peak F1
        with torch.no_grad():
            hp = heatmap_pred.squeeze(1).cpu().numpy()
            ht = heatmap_target.squeeze(1).cpu().numpy()
            for i in range(hp.shape[0]):
                pred_peaks = extract_peaks(hp[i], threshold=0.3, min_distance=200)
                true_peaks = extract_peaks(ht[i], threshold=0.5, min_distance=200)
                result = rpeak_f1(pred_peaks, true_peaks, tolerance=13)
                total_tp += result["n_tp"]
                total_fp += result["n_fp"]
                total_fn += result["n_fn"]
                if result["timing_mae_ms"] > 0:
                    timing_errors.append(result["timing_mae_ms"])

        n_batches += 1

    # Aggregate
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mae = float(np.mean(timing_errors)) if timing_errors else 0.0

    return {
        "detect_loss": total_detect / max(n_batches, 1),
        "dann_loss": total_dann / max(n_batches, 1),
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "timing_mae_ms": mae,
    }


def _compute_dann_loss(dann, embedding, subject_idx, dann_lam):
    """Compute binary DANN loss on same/different subject pairs.

    Creates B same-subject pairs (identity) and B different-subject pairs
    (random permutation). With unique subjects per batch, all permuted
    pairs are different-subject.
    """
    B = embedding.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=embedding.device)

    device = embedding.device

    # Different-subject pairs
    perm = torch.randperm(B, device=device)
    # Ensure no self-pairing
    while (perm == torch.arange(B, device=device)).any():
        perm = torch.randperm(B, device=device)

    diff_a = embedding
    diff_b = embedding[perm]
    diff_labels = (subject_idx == subject_idx[perm]).float().unsqueeze(1)

    # Same-subject pairs (self-pairing as proxy)
    same_a = embedding
    same_b = embedding
    same_labels = torch.ones(B, 1, device=device)

    # Combine
    all_a = torch.cat([same_a, diff_a], dim=0)
    all_b = torch.cat([same_b, diff_b], dim=0)
    all_labels = torch.cat([same_labels, diff_labels], dim=0)

    # DANN prediction
    pred = dann(all_a, all_b, lam=dann_lam)
    loss = nn.functional.binary_cross_entropy(pred, all_labels)

    return loss
