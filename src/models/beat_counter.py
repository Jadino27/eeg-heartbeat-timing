"""
BeatCounter: diagnostic model to test if cardiac information survives on the scalp.

The simplest possible cardiac task: count R-peaks in a 5-second EEG window.
Uses the same EEG Encoder as CardioTranslator Phase 1, followed by:
  - AdaptiveAvgPool1d(1) to collapse temporal dimension
  - Linear regression head (128 -> 64 -> 1) to predict beat count
  - GRL + SubjectClassifier (128 -> 65) for subject invariance

If this model can't get MAE < 2 bpm (i.e., within 1 beat per 5s window),
then generalizable cardiac information does not survive on the scalp,
and the full ECG reconstruction task is fundamentally impossible.

Architecture:
  Input:  (B, 128, 2500) -- 128-ch raw EEG, 5 seconds @ 500 Hz
  Encoder: EEGEncoder -> (B, 128, 125)
  Pool:    AdaptiveAvgPool1d(1) -> (B, 128)
  Head:    Linear(128, 64) + ReLU + Linear(64, 1) -> (B, 1) beat count
  GRL:     SubjectClassifier(128 -> 65) for adversarial training

Total params: ~1.24M (encoder) + ~8.3K (head) + ~12.4K (subject clf)
"""

import torch
import torch.nn as nn

from .eeg_encoder import EEGEncoder
from ..training.losses import SubjectClassifier


class BeatCountHead(nn.Module):
    """Regression head that predicts beat count from pooled EEG embedding.

    Two-layer MLP: 128 -> 64 -> 1. Simple and small because this is a
    diagnostic experiment -- if the encoder learns good cardiac features,
    even a tiny head should work.
    """

    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, 128, 125) -- latent representation from EEG encoder
        Returns:
            pred: (B,) -- predicted beat count (scalar per sample)
        """
        z_pooled = self.pool(z).squeeze(-1)  # (B, 128)
        return self.head(z_pooled).squeeze(-1)  # (B,)


class BeatCounter(nn.Module):
    """Full model: EEG Encoder + Beat Count Head + Subject Classifier.

    The EEG encoder is shared between the task head and the GRL branch.
    During training, gradients from both heads flow into the encoder:
      - Task head: learn to extract cardiac timing from EEG
      - GRL + Subject classifier: forget subject-specific patterns

    Args:
        n_subjects: number of training subjects (65 for our dataset)
    """

    def __init__(self, n_subjects: int = 65) -> None:
        super().__init__()
        self.encoder = EEGEncoder(in_channels=128)
        self.task_head = BeatCountHead()
        self.subject_clf = SubjectClassifier(n_subjects=n_subjects)

    def forward(self, eeg: torch.Tensor, lam: float = 0.0):
        """
        Args:
            eeg: (B, 128, 2500) -- raw EEG input
            lam: float -- GRL strength (0 during warmup, ramps to 1)
        Returns:
            pred_beats: (B,) -- predicted beat count
            subj_logits: (B, n_subjects) -- subject classification logits
            z: (B, 128, 125) -- latent representation (for logging)
        """
        z = self.encoder(eeg)                       # (B, 128, 125)
        pred_beats = self.task_head(z)               # (B,)
        subj_logits = self.subject_clf(z, lam=lam)   # (B, n_subjects)
        return pred_beats, subj_logits, z


if __name__ == "__main__":
    """Forward pass verification."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BeatCounter(n_subjects=65).to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_encoder = sum(p.numel() for p in model.encoder.parameters())
    n_head = sum(p.numel() for p in model.task_head.parameters())
    n_clf = sum(p.numel() for p in model.subject_clf.parameters())
    print(f"Encoder:    {n_encoder:,} params")
    print(f"Task head:  {n_head:,} params")
    print(f"Subject clf:{n_clf:,} params")
    print(f"Total:      {n_total:,} params")

    x = torch.randn(8, 128, 2500, device=device)
    pred_beats, subj_logits, z = model(x, lam=0.5)
    print(f"\nInput:       {x.shape}")
    print(f"pred_beats:  {pred_beats.shape}  values: {pred_beats.detach().cpu().numpy()[:4]}")
    print(f"subj_logits: {subj_logits.shape}")
    print(f"z:           {z.shape}")

    assert pred_beats.shape == (8,), f"Bad pred shape: {pred_beats.shape}"
    assert subj_logits.shape == (8, 65), f"Bad logits shape: {subj_logits.shape}"
    assert z.shape == (8, 128, 125), f"Bad z shape: {z.shape}"
    print("\nAll shapes OK!")
