"""
EEG Encoder for CardioTranslator Phase 1.

Transforms raw multi-channel EEG into a latent representation that matches
the ECG encoder's latent space. The Transformer's self-attention acts as a
learnable spatial filter -- it discovers which EEG channels carry cardiac
information (BCG artifacts) and how to optimally combine them.

Architecture:
  Patch Embedding:
    Conv1d(128 -> 128, k=15, s=4, pad=7) + BN + GELU  -> (B, 128, 625)
    Collapses 4 raw samples into 1 patch. Kernel of 15 (30ms) captures
    the fast transients in BCG signals across all 128 channels.

  Positional Encoding:
    Learnable embeddings (625 positions).
    Tells the Transformer WHERE each patch sits in time.

  Transformer Encoder x4:
    8 heads, d_model=128, dim_feedforward=512, Pre-LN, GELU, Dropout(0.1).
    Self-attention across 625 time positions lets the model learn
    long-range temporal dependencies (e.g., inter-beat intervals ~1s).

  Bottleneck:
    Conv1d(128 -> 128, k=7, s=5, pad=3) + BN + GELU  -> (B, 128, 125)
    Compresses 625 -> 125 timesteps to match z_ecg shape exactly.

Shape flow:
  Input:  (B, 128, 2500) -- 128 EEG channels, 5 seconds @ 500 Hz
  Patch:  (B, 128, 625)  -- 625 patches, 1 every 8ms
  Trans:  (B, 128, 625)  -- same shape, richer representations
  Output: (B, 128, 125)  -- matches z_ecg from ECG encoder

Total parameters: ~1.23M (1,234,304 verified with forward pass below).
"""

import torch
import torch.nn as nn


class EEGEncoder(nn.Module):
    """Transforms 128-channel raw EEG into a latent representation aligned with ECG.

    The key insight: BCG (ballistocardiogram) artifacts in EEG contain cardiac
    timing information, but they are weak and spatially distributed. A Transformer
    over time patches can learn to attend to the right temporal positions across
    all channels simultaneously, acting as an adaptive spatial-temporal filter.

    The output z_eeg has the same shape as z_ecg from the ECG encoder, enabling
    direct comparison via InfoNCE loss during Phase 1 training.
    """

    def __init__(self, in_channels: int = 128, d_model: int = 128,
                 n_heads: int = 8, n_layers: int = 4, dim_ff: int = 512,
                 dropout: float = 0.1) -> None:
        super().__init__()

        # -- Patch Embedding --
        # (B, 128, 2500) -> (B, 128, 625)
        # Large kernel (15 samples = 30ms) captures fast BCG transients.
        # Stride 4 provides 4x temporal compression while preserving overlap.
        self.patch_embed = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        # -- Positional Encoding --
        # Learnable (not sinusoidal) because the temporal patterns we care about
        # (heartbeat intervals, BCG timing) are specific to this domain.
        # Shape: (1, 625, 128) -- added to (B, 625, 128) after transpose.
        self.pos_encoding = nn.Parameter(torch.randn(1, 625, d_model) * 0.02)

        # -- Transformer Encoder --
        # Pre-LN (norm_first=True) is more stable for training than Post-LN,
        # especially important when loss landscape is complex (multi-loss Phase 1).
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,       # expects (B, T, D) not (T, B, D)
            norm_first=True,        # Pre-LN: more stable gradients
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

        # -- Bottleneck --
        # (B, 128, 625) -> (B, 128, 125)
        # Compresses temporal resolution to match ECG encoder's latent space.
        # 125 steps over 5 seconds = 1 step every 40ms (enough for heartbeat localization).
        self.bottleneck = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=7, stride=5, padding=3),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        # Initialize conv and norm weights; Transformer uses PyTorch defaults
        # (Xavier uniform), which are appropriate for attention layers.
        self._init_conv_weights()

    def _init_conv_weights(self) -> None:
        """Kaiming init for Conv layers, standard init for BatchNorm.

        Only applies to patch_embed and bottleneck. Transformer layers keep
        their PyTorch default init (Xavier uniform for attention weights),
        which is well-tested for Transformers.
        """
        for module in list(self.patch_embed.modules()) + list(self.bottleneck.modules()):
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 128, 2500) -- raw EEG, 128 channels, 5 seconds at 500Hz
        Returns:
            z: (B, 128, 125) -- latent representation, same shape as z_ecg
        """
        # Patch embedding: (B, 128, 2500) -> (B, 128, 625)
        x = self.patch_embed(x)

        # Transformer expects (B, T, D), but Conv1d outputs (B, D, T)
        x = x.transpose(1, 2)              # (B, 128, 625) -> (B, 625, 128)

        # Add learnable positional encoding
        x = x + self.pos_encoding          # (B, 625, 128)

        # Transformer self-attention across 625 time positions
        x = self.transformer(x)            # (B, 625, 128)

        # Back to Conv1d format: (B, T, D) -> (B, D, T)
        x = x.transpose(1, 2)              # (B, 625, 128) -> (B, 128, 625)

        # Bottleneck: (B, 128, 625) -> (B, 128, 125)
        z = self.bottleneck(x)

        return z


if __name__ == "__main__":
    """Forward pass verification -- check that all shapes are correct."""
    # Device-agnostic setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EEGEncoder().to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    n_patch = sum(p.numel() for p in model.patch_embed.parameters())
    n_pos = model.pos_encoding.numel()
    n_transformer = sum(p.numel() for p in model.transformer.parameters())
    n_bottleneck = sum(p.numel() for p in model.bottleneck.parameters())
    print(f"Patch embed:  {n_patch:,} params")
    print(f"Pos encoding: {n_pos:,} params")
    print(f"Transformer:  {n_transformer:,} params")
    print(f"Bottleneck:   {n_bottleneck:,} params")
    print(f"Total:        {n_params:,} params")
    print(f"Device:       {device}")

    # Forward pass with dummy data
    x = torch.randn(4, 128, 2500, device=device)
    z = model(x)
    print(f"\nInput:  {x.shape}")       # (4, 128, 2500)
    print(f"Output: {z.shape}")         # (4, 128, 125)
    assert z.shape == (4, 128, 125), f"Output shape wrong: {z.shape}"
    print("\nAll shapes OK!")
