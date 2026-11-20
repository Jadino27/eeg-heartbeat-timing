"""Training loop for CardioWave diffusion model.

Features:
    - EMA (Exponential Moving Average) on model weights
    - TensorBoard logging (loss, validation metrics, sample waveforms)
    - Early stopping on validation loss
    - Periodic DDIM sampling for qualitative validation
    - Gradient clipping
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter


# -- EMA -----------------------------------------------------------------------

class EMA:
    """Exponential Moving Average of model parameters.

    Maintains shadow copies of all parameters, updated after each training step.
    Use apply()/restore() to temporarily swap model weights for validation.

    Args:
        model: the model to track
        decay: EMA decay rate (0.9999 = slow tracking, smoother)
    """

    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {
            name: param.data.clone()
            for name, param in model.named_parameters()
        }
        self._backup = {}

    def update(self, model):
        """Update shadow weights from current model weights.

        Args:
            model: the model whose parameters to track
        """
        for name, param in model.named_parameters():
            self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def apply(self, model):
        """Replace model weights with EMA weights. Call before validation.

        Args:
            model: the model to apply EMA weights to
        """
        self._backup = {
            name: param.data.clone()
            for name, param in model.named_parameters()
        }
        for name, param in model.named_parameters():
            param.data.copy_(self.shadow[name])

    def restore(self, model):
        """Restore original model weights. Call after validation.

        Args:
            model: the model to restore weights to
        """
        for name, param in model.named_parameters():
            param.data.copy_(self._backup[name])
        self._backup = {}

    def state_dict(self):
        """Return serialisable state dict.

        Returns:
            dict with shadow weights and decay
        """
        return {"shadow": self.shadow, "decay": self.decay}

    def load_state_dict(self, state_dict):
        """Load state from dict.

        Args:
            state_dict: dict from state_dict()
        """
        self.shadow = state_dict["shadow"]
        self.decay = state_dict["decay"]


# -- Validation metrics --------------------------------------------------------

def compute_reconstruction_metrics(generated, real):
    """Compute Pearson r and RMSE between generated and real ECG.

    Args:
        generated: (B, 1, 2500) generated ECG
        real: (B, 1, 2500) real ECG

    Returns:
        dict with mean_r (float), mean_rmse (float)
    """
    gen = generated.squeeze(1).cpu().numpy()  # (B, 2500)
    ref = real.squeeze(1).cpu().numpy()

    rs, rmses = [], []
    for i in range(gen.shape[0]):
        g, r = gen[i], ref[i]
        # Pearson r
        corr = np.corrcoef(g, r)[0, 1]
        if np.isnan(corr):
            corr = 0.0
        rs.append(corr)
        # RMSE
        rmses.append(np.sqrt(np.mean((g - r) ** 2)))

    return {"mean_r": float(np.mean(rs)), "mean_rmse": float(np.mean(rmses))}


# -- Training loop -------------------------------------------------------------

def train_diffusion(args, model, train_loader, val_loader, save_dir,
                    device=None):
    """Main training loop for CardioWave.

    Args:
        args: namespace with lr, weight_decay, epochs, patience, warmup_steps,
              ema_decay, logdir, ddim_steps, cfg_scale, val_samples
        model: CardioWave instance (already on device)
        train_loader: DataLoader yielding (eeg, ecg, subject_idx)
        val_loader: DataLoader yielding (eeg, ecg, subject_idx)
        save_dir: directory for checkpoints
        device: torch device (auto-detect if None)

    Returns:
        best_epoch: int
    """
    os.makedirs(save_dir, exist_ok=True)

    if device is None:
        device = next(model.parameters()).device

    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )

    # Cosine annealing with linear warmup
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_steps

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ema = EMA(model, decay=args.ema_decay)
    writer = SummaryWriter(args.logdir) if args.logdir else None

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # -- Train --
        model.train()
        train_losses = []

        for batch in train_loader:
            eeg, ecg = batch[0].to(device), batch[1].to(device)

            loss = model.training_step(eeg, ecg)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            train_losses.append(loss.item())
            global_step += 1

        avg_train_loss = float(np.mean(train_losses))

        # -- Validate (using EMA weights) --
        ema.apply(model)
        model.eval()

        val_losses = []
        val_rs = []
        with torch.no_grad():
            samples_collected = 0
            for batch in val_loader:
                eeg, ecg = batch[0].to(device), batch[1].to(device)

                # Validation loss (noise prediction MSE)
                val_loss = model.training_step(eeg, ecg)
                val_losses.append(val_loss.item())

                # Generate samples for reconstruction metrics (limited count)
                if samples_collected < args.val_samples:
                    n = min(eeg.shape[0], args.val_samples - samples_collected)
                    generated = model.sample(
                        eeg[:n], num_steps=args.ddim_steps, cfg_scale=args.cfg_scale,
                    )
                    metrics = compute_reconstruction_metrics(generated, ecg[:n])
                    val_rs.append(metrics["mean_r"])
                    samples_collected += n

        avg_val_loss = float(np.mean(val_losses))
        avg_val_r = float(np.mean(val_rs)) if val_rs else 0.0

        ema.restore(model)

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        # -- Log --
        log_line = (
            f"Epoch {epoch}/{args.epochs} -- "
            f"train_loss={avg_train_loss:.6f} "
            f"val_loss={avg_val_loss:.6f} "
            f"val_r={avg_val_r:.4f} | "
            f"lr={lr:.2e} | {elapsed:.1f}s"
        )
        print(log_line, flush=True)

        if writer:
            writer.add_scalar("loss/train", avg_train_loss, epoch)
            writer.add_scalar("loss/val", avg_val_loss, epoch)
            writer.add_scalar("metrics/val_pearson_r", avg_val_r, epoch)
            writer.add_scalar("meta/lr", lr, epoch)

        # -- Checkpoint (best val loss) --
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "ema": ema.state_dict(),
                "epoch": epoch,
                "val_loss": best_val_loss,
                "val_r": avg_val_r,
                "global_step": global_step,
                "config": {
                    "prediction_type": getattr(model, "prediction_type", "epsilon"),
                    "clamp_range": getattr(model, "clamp_range", None),
                    "cfg_drop_prob": getattr(model, "cfg_drop_prob", 0.1),
                    "eeg_channels": model.eeg_encoder.net[0].in_channels,
                    "concat_cond": getattr(model, "concat_cond", False),
                    "t_high_frac": getattr(model, "t_high_frac", 0.0),
                    "t_high_min": getattr(model, "t_high_min", 900),
                },
            }
            torch.save(ckpt, os.path.join(save_dir, "best_diffusion.pth"))
            print(f"  New best val_loss={best_val_loss:.6f} (saved)", flush=True)
        else:
            patience_counter += 1

        # -- Early stopping --
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch} (patience {args.patience}). "
                  f"Best: epoch {best_epoch}, val_loss={best_val_loss:.6f}")
            break

    if writer:
        writer.close()
    print(f"Training complete. Best epoch: {best_epoch}, val_loss: {best_val_loss:.6f}")
    return best_epoch
