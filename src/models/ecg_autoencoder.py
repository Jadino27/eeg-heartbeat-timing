"""
ECG Autoencoder for CardioTranslator Phase 0.

Compresses a 5-second ECG signal into a compact latent representation,
then reconstructs it. The goal is to learn a latent space where ECG
signals can be faithfully represented.

After training, the encoder and decoder are frozen and reused:
  - ECG Encoder: produces z_ecg (target for EEG encoder alignment)
  - ECG Decoder: reconstructs ECG from latent space (used at inference)

Architecture:
  Encoder: 3 Conv1d layers (1 -> 32 -> 64 -> 128), progressive downsampling
    (B, 1, 2500) -> (B, 128, 125)  -- compression ratio ~14:1

  Decoder: 3 ConvTranspose1d layers (128 -> 64 -> 32 -> 1), mirror of encoder
    (B, 128, 125) -> (B, 1, 2500)  -- exact reconstruction

Latent space: (B, 128, 125) = 128 features at 125 time steps.
  125 steps over 5 seconds = 1 step every 40ms.
  At 70 bpm, one heartbeat = ~21 latent steps (enough for localization).

Total parameters: ~112K (56K encoder + 56K decoder).
"""

import torch
import torch.nn as nn


class ECGEncoder(nn.Module):
    """Compresses ECG signal into a compact latent representation.

    Three convolutional layers progressively reduce the time dimension:
      2500 -> 625 -> 125 -> 125 (last layer keeps time, increases features)

    Each layer: Conv1d + BatchNorm + GELU activation.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            # Layer 1: (B, 1, 2500) -> (B, 32, 625)
            # Large kernel (15) captures the wide PQRST complex (~200ms)
            nn.Conv1d(1, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),

            # Layer 2: (B, 32, 625) -> (B, 64, 125)
            nn.Conv1d(32, 64, kernel_size=7, stride=5, padding=3),
            nn.BatchNorm1d(64),
            nn.GELU(),

            # Layer 3: (B, 64, 125) -> (B, 128, 125)
            # stride=1: no further downsampling, just increase features
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )

        # Initialize weights following best practices for conv layers
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Kaiming init for Conv layers, standard init for BatchNorm."""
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
            x: (B, 1, 2500) -- ECG signal, 1 channel, 5 seconds at 500Hz
        Returns:
            z: (B, 128, 125) -- latent representation
        """
        return self.layers(x)


class ECGDecoder(nn.Module):
    """Reconstructs ECG signal from the latent representation.

    Mirror of the encoder: three transposed convolution layers that
    progressively upsample back to the original signal length.

    The final layer has NO activation -- linear output. This is critical
    because our ECG targets are robust-scaled and can be negative (typical
    range [-3, +3]). Sigmoid or tanh would crush the signal.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            # Layer 1: (B, 128, 125) -> (B, 64, 125)
            nn.ConvTranspose1d(128, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),

            # Layer 2: (B, 64, 125) -> (B, 32, 625)
            nn.ConvTranspose1d(64, 32, kernel_size=7, stride=5, padding=1),
            nn.BatchNorm1d(32),
            nn.GELU(),

            # Layer 3: (B, 32, 625) -> (B, 1, 2500)
            # output_padding=3 is needed to hit exactly 2500 samples.
            # Without it we'd get 2497 -- a dimension mismatch.
            # (Formula: (625-1)*4 - 14 + 15 + 3 = 2500)
            nn.ConvTranspose1d(32, 1, kernel_size=15, stride=4, padding=7,
                               output_padding=3),
            # NO activation -- linear output for robust-scaled targets
        )

        # Initialize weights following best practices for conv layers
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Kaiming init for ConvTranspose layers, standard init for BatchNorm."""
        if isinstance(module, nn.ConvTranspose1d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, 128, 125) -- latent representation
        Returns:
            x_hat: (B, 1, 2500) -- reconstructed ECG signal
        """
        return self.layers(z)


class ECGAutoencoder(nn.Module):
    """Complete ECG autoencoder: encoder + decoder.

    Used in Phase 0 to learn the ECG latent space.
    After training, encoder and decoder are separated and frozen for Phase 1.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = ECGEncoder()
        self.decoder = ECGDecoder()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 1, 2500) -- ECG signal
        Returns:
            x_hat: (B, 1, 2500) -- reconstructed ECG
            z: (B, 128, 125) -- latent representation (for monitoring)
        """
        z = self.encoder(x)       # (B, 1, 2500) -> (B, 128, 125)
        x_hat = self.decoder(z)   # (B, 128, 125) -> (B, 1, 2500)
        return x_hat, z


if __name__ == "__main__":
    """Forward pass verification -- check that all shapes are correct."""
    # Device-agnostic setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGAutoencoder().to(device)

    # Count parameters
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_dec = sum(p.numel() for p in model.decoder.parameters())
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Encoder: {n_enc:,} params")
    print(f"Decoder: {n_dec:,} params")
    print(f"Total:   {n_total:,} params")
    print(f"Device:  {device}")

    # Forward pass with dummy data
    x = torch.randn(4, 1, 2500, device=device)
    x_hat, z = model(x)
    print(f"\nInput:   {x.shape}")        # (4, 1, 2500)
    print(f"Latent:  {z.shape}")           # (4, 128, 125)
    print(f"Output:  {x_hat.shape}")       # (4, 1, 2500)
    assert x_hat.shape == x.shape, f"Shape mismatch: {x_hat.shape} vs {x.shape}"
    assert z.shape == (4, 128, 125), f"Latent shape wrong: {z.shape}"
    print("\nAll shapes OK!")
