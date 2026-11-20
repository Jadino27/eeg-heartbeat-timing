"""
Post-experiment analysis for Exp C1 (beat count regression).

Loads training logs and best checkpoint, produces:
1. Training curves (train/val loss, val MAE vs baseline)
2. Per-subject MAE analysis (correlation with BCG strength)
3. Spatial attention weight visualization
4. Beat count scatter plot (predicted vs true)

Usage:
    python scripts/analyze_exp_c1.py \
        --results-dir cluster_results/exp_c1 \
        --data-dir data/processed_curriculum \
        --output-dir figures/exp_c1
"""

import argparse
import json
import os

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader


def load_tensorboard_scalars(logdir):
    """Load scalar data from TensorBoard event files."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError:
        print("tensorboard not installed, skipping TB parsing")
        return {}

    ea = EventAccumulator(logdir)
    ea.Reload()

    scalars = {}
    for tag in ea.Tags().get("scalars", []):
        events = ea.Scalars(tag)
        scalars[tag] = {
            "steps": [e.step for e in events],
            "values": [e.value for e in events],
        }
    return scalars


def plot_training_curves(scalars, constant_baseline, output_dir):
    """Plot train/val loss and val MAE vs constant baseline."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    if "loss/huber/train" in scalars and "loss/huber/val" in scalars:
        ax = axes[0]
        ax.plot(scalars["loss/huber/train"]["steps"],
                scalars["loss/huber/train"]["values"], label="Train")
        ax.plot(scalars["loss/huber/val"]["steps"],
                scalars["loss/huber/val"]["values"], label="Val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Huber Loss")
        ax.set_title("Training and Validation Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # MAE vs baseline
    if "metric/val_mae" in scalars:
        ax = axes[1]
        steps = scalars["metric/val_mae"]["steps"]
        values = scalars["metric/val_mae"]["values"]
        ax.plot(steps, values, "b-", label="Model Val MAE")
        ax.axhline(y=constant_baseline, color="r", linestyle="--",
                    label=f"Constant baseline ({constant_baseline:.3f})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MAE (beats)")
        ax.set_title("Validation MAE vs Constant Baseline")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def analyze_attention_weights(checkpoint_path, output_dir):
    """Extract and visualize spatial attention weights from best checkpoint."""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)

    # Find attention weight keys
    attn_keys = [k for k in state_dict.keys() if "spatial_attention" in k.lower()
                 or "excitation" in k.lower()]
    print(f"Attention-related keys: {attn_keys}")

    # The excitation FC layers encode channel importance
    # For SE block: excitation is FC(C//r, C) — the output weights
    # We can get effective attention by running a dummy forward pass,
    # but a simpler proxy is the last FC layer's weight norm per output channel
    for key in attn_keys:
        if "weight" in key and state_dict[key].dim() == 2:
            w = state_dict[key]  # (C, C//r) or (C//r, C)
            if w.shape[0] > w.shape[1]:
                # This is the (C, C//r) expansion layer
                # Channel importance ~ L2 norm of each row
                importance = w.norm(dim=1).numpy()
                fig, ax = plt.subplots(figsize=(16, 4))
                ax.bar(range(len(importance)), importance)
                ax.set_xlabel("Channel Index")
                ax.set_ylabel("Attention Weight (L2 norm)")
                ax.set_title("Spatial Attention — Learned Channel Importance")
                ax.grid(True, alpha=0.3)

                # Highlight known cardiac channels if we can map indices
                # E74=index 73 (0-indexed in 128ch), etc.
                for idx in [73, 67, 72, 80, 43]:  # E74, E68, E73, E81, E44
                    if idx < len(importance):
                        ax.bar(idx, importance[idx], color="red", alpha=0.7)

                plt.tight_layout()
                path = os.path.join(output_dir, "attention_weights.png")
                plt.savefig(path, dpi=300, bbox_inches="tight")
                plt.close()
                print(f"Saved: {path}")
                break


def evaluate_per_subject(checkpoint_path, data_dir, output_dir,
                         constant_baseline, in_channels=256):
    """Per-subject MAE breakdown on validation set."""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return

    # Import model
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.models.cardiac_encoder import BeatCountModel
    from src.data.dataset import CurriculumDataset

    model = BeatCountModel(in_channels=in_channels)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    val_dataset = CurriculumDataset(data_dir, split="val")
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    # Collect per-subject predictions
    per_subject = {}
    with torch.no_grad():
        for eeg, beat_count, sid in val_loader:
            pred, _ = model(eeg)
            pred = pred.squeeze(-1).numpy()
            true = beat_count.numpy()
            sid_np = sid.numpy()

            for i in range(len(pred)):
                s = int(sid_np[i])
                if s not in per_subject:
                    per_subject[s] = {"pred": [], "true": []}
                per_subject[s]["pred"].append(pred[i])
                per_subject[s]["true"].append(true[i])

    # Compute per-subject MAE
    subject_maes = {}
    for s, data in per_subject.items():
        pred = np.array(data["pred"])
        true = np.array(data["true"])
        mae = np.abs(pred - true).mean()
        subject_maes[s] = {
            "mae": float(mae),
            "n_windows": len(pred),
            "mean_true": float(true.mean()),
            "mean_pred": float(pred.mean()),
        }

    # Plot per-subject MAE
    sids = sorted(subject_maes.keys())
    maes = [subject_maes[s]["mae"] for s in sids]

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["green" if m < constant_baseline else "red" for m in maes]
    ax.bar(range(len(sids)), maes, color=colors, alpha=0.7)
    ax.axhline(y=constant_baseline, color="black", linestyle="--",
               label=f"Constant baseline ({constant_baseline:.3f})")
    ax.set_xlabel("Subject Index")
    ax.set_ylabel("MAE (beats)")
    ax.set_title("Per-Subject Validation MAE (green = beats baseline)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "per_subject_mae.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

    # Save JSON
    json_path = os.path.join(output_dir, "per_subject_results.json")
    with open(json_path, "w") as f:
        json.dump(subject_maes, f, indent=2)
    print(f"Saved: {json_path}")

    # Print table
    print("\n--- Per-Subject MAE ---")
    print(f"{'Subject':>10} {'MAE':>8} {'Windows':>8} {'Mean True':>10} {'vs Baseline':>12}")
    for s in sids:
        d = subject_maes[s]
        vs = "BETTER" if d["mae"] < constant_baseline else "WORSE"
        print(f"{'subj_' + str(s):>10} {d['mae']:>8.3f} {d['n_windows']:>8} "
              f"{d['mean_true']:>10.2f} {vs:>12}")

    return subject_maes


def main():
    parser = argparse.ArgumentParser(description="Analyze Exp C1 results")
    parser.add_argument("--results-dir", default="cluster_results/exp_c1")
    parser.add_argument("--data-dir", default="data/processed_curriculum")
    parser.add_argument("--output-dir", default="figures/exp_c1")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to best checkpoint (default: auto-detect)")
    parser.add_argument("--constant-baseline", type=float, default=None,
                        help="Constant baseline MAE (computed if not provided)")
    parser.add_argument("--in-channels", type=int, default=256)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Auto-detect checkpoint
    if args.checkpoint is None:
        candidates = [
            os.path.join(args.results_dir, "checkpoints", "best_curriculum.pth"),
            os.path.join("checkpoints", "curriculum", "best_curriculum.pth"),
        ]
        for c in candidates:
            if os.path.exists(c):
                args.checkpoint = c
                break

    # Compute constant baseline if not provided
    if args.constant_baseline is None and os.path.exists(args.data_dir):
        train_dir = os.path.join(args.data_dir, "train")
        val_dir = os.path.join(args.data_dir, "val")
        if os.path.exists(train_dir) and os.path.exists(val_dir):
            m_train = np.load(os.path.join(train_dir, "manifest.npz"))
            train_bc = []
            for sid in m_train["subjects"]:
                bc = np.load(os.path.join(train_dir, f"{sid}_beat_count.npy"))
                train_bc.extend(bc)
            train_mean = np.mean(train_bc)

            m_val = np.load(os.path.join(val_dir, "manifest.npz"))
            val_bc = []
            for sid in m_val["subjects"]:
                bc = np.load(os.path.join(val_dir, f"{sid}_beat_count.npy"))
                val_bc.extend(bc)
            args.constant_baseline = float(np.abs(np.array(val_bc) - train_mean).mean())
            print(f"Computed constant baseline MAE: {args.constant_baseline:.4f}")

    if args.constant_baseline is None:
        print("Warning: constant baseline not available, using placeholder 1.0")
        args.constant_baseline = 1.0

    # 1. Training curves from TensorBoard
    logdir = os.path.join(args.results_dir, "runs")
    if os.path.exists(logdir):
        scalars = load_tensorboard_scalars(logdir)
        if scalars:
            plot_training_curves(scalars, args.constant_baseline, args.output_dir)
        else:
            print("No TensorBoard scalars found")
    else:
        print(f"Logdir not found: {logdir}")

    # 2. Attention weights
    if args.checkpoint:
        analyze_attention_weights(args.checkpoint, args.output_dir)

    # 3. Per-subject analysis
    if args.checkpoint and os.path.exists(args.data_dir):
        evaluate_per_subject(
            args.checkpoint, args.data_dir, args.output_dir,
            args.constant_baseline, args.in_channels,
        )

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
