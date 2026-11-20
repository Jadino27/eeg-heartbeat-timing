"""
TemporalCardioNet: TCL intra-modal EEG encoder with Beat Count head.

Architecture:
  SpatialMixer: Conv1d(128->128, k=1, bias=False) -- learnable beamformer
  PatchEmbed:   Conv1d(128->256, k=15, s=4, pad=7) + BN + GELU -> (B, 256, 625)
  PosEncoding:  Learnable (1, 625, 256)
  Transformer:  4 layers, 8 heads, d=256, ff=1024, Pre-LN, GELU
  Bottleneck:   Conv1d(256->256, k=7, s=5, pad=3) + BN + GELU -> (B, 256, 125)
  Pool:         AdaptiveAvgPool1d(1) -> (B, 256)
  TCL Head:     Linear(256->256) + BN + GELU + Linear(256->128) -> z (B, 128)
  Beat Head:    Linear(256->1) -> scalar (B,)

Shape flow:
  (B, 128, 2500) -> SpatMixer -> (B, 128, 2500) -> PatchEmbed -> (B, 256, 625)
  -> Transformer x4 -> (B, 256, 625) -> Bottleneck -> (B, 256, 125)
  -> Pool -> (B, 256) -> TCL head -> (B, 128) L2-norm
                      -> Beat head -> (B,)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalProjector(nn.Module):
    """Pointwise projector mapping bottleneck sequence to cross-modal space.

    Maps (B, 256, 125) -> (B, 128, 125) using a pointwise Conv1d so each
    time position is projected independently.  Used to align EEG bottleneck
    features with ECG latent representations during cross-modal TCL training.

    Args:
        in_dim: input channel dimension (256, matches TemporalCardioNet bottleneck)
        out_dim: output channel dimension (128, matches TCL projection dimension)
    """

    def __init__(self, in_dim=256, out_dim=128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(in_dim, out_dim, kernel_size=1),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.proj.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """Project bottleneck sequence to cross-modal space.

        Args:
            x: (B, 256, 125) -- bottleneck output from encode_sequence()
        Returns:
            (B, 128, 125) -- projected sequence
        """
        return self.proj(x)


class TemporalCardioNet(nn.Module):
    """CvT encoder with TCL projector and Beat Count head.

    Args:
        in_channels: number of EEG channels (128)
        d_model: Transformer hidden dimension (256)
        n_heads: number of attention heads (8)
        n_layers: number of Transformer layers (4)
        dim_ff: feedforward dimension (1024)
        dropout: Transformer dropout (0.1)
        proj_dim: TCL projection output dimension (128)
    """

    def __init__(self, in_channels=128, d_model=256, n_heads=8,
                 n_layers=4, dim_ff=1024, dropout=0.1, proj_dim=128):
        super().__init__()

        # -- Spatial Mixer: learnable channel beamformer --
        # Conv1d(k=1) = pointwise linear mixing across channels.
        # No bias: signal is zero-centered from robust scaling.
        # No activation: linear beamformer, weights are interpretable.
        self.spatial_mixer = nn.Conv1d(in_channels, in_channels,
                                       kernel_size=1, bias=False)

        # -- Patch Embedding --
        # (B, 128, 2500) -> (B, 256, 625). Stride 4 = 8ms resolution.
        self.patch_embed = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        # -- Positional Encoding (learnable) --
        self.pos_encoding = nn.Parameter(torch.randn(1, 625, d_model) * 0.02)

        # -- Transformer Encoder --
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # -- Bottleneck: (B, 256, 625) -> (B, 256, 125) --
        self.bottleneck = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=7, stride=5, padding=3),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        # -- Global Average Pooling: (B, 256, 125) -> (B, 256) --
        self.pool = nn.AdaptiveAvgPool1d(1)

        # -- Head 1: TCL Projector --
        # BN in projector prevents collapse (SimCLR-style).
        self.tcl_projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )

        # -- Head 2: Beat Count --
        self.beat_head = nn.Linear(d_model, 1)

        self._init_weights()

    def _init_weights(self):
        """Kaiming init for Conv layers, standard init for BN.
        Transformer keeps PyTorch defaults (Xavier uniform).
        """
        # Spatial mixer: orthogonal init (starts near identity)
        nn.init.orthogonal_(self.spatial_mixer.weight)

        for module_list in [self.patch_embed, self.bottleneck]:
            for m in module_list.modules():
                if isinstance(m, nn.Conv1d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                           nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm1d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def encode_sequence(self, x):
        """Encode EEG to bottleneck sequence BEFORE global pooling.

        Args:
            x: (B, 128, 2500)
        Returns:
            seq: (B, 256, 125) -- bottleneck sequence (temporal resolution preserved)
        """
        x = self.spatial_mixer(x)       # (B, 128, 2500)
        x = self.patch_embed(x)         # (B, 256, 625)
        x = x.transpose(1, 2)          # (B, 625, 256)
        x = x + self.pos_encoding      # (B, 625, 256)
        x = self.transformer(x)        # (B, 625, 256)
        x = x.transpose(1, 2)          # (B, 256, 625)
        seq = self.bottleneck(x)       # (B, 256, 125)
        return seq

    def encode(self, x):
        """Encode EEG to global representation H.

        Args:
            x: (B, 128, 2500)
        Returns:
            h: (B, 256) -- global representation
        """
        seq = self.encode_sequence(x)   # (B, 256, 125)
        h = self.pool(seq).squeeze(-1)  # (B, 256)
        return h

    def forward(self, x):
        """Full forward: encode + both heads.

        Args:
            x: (B, 128, 2500)
        Returns:
            z_tcl: (B, 128) -- L2-normalized TCL projection
            beat_pred: (B,) -- predicted beat count
            h: (B, 256) -- global representation (for logging)
        """
        h = self.encode(x)                          # (B, 256)
        z_tcl = self.tcl_projector(h)                # (B, 128)
        z_tcl = F.normalize(z_tcl, dim=1)            # L2-normalize
        beat_pred = self.beat_head(h).squeeze(-1)    # (B,)
        return z_tcl, beat_pred, h


if __name__ == "__main__":
    """Forward pass verification."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalCardioNet().to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {n_params:,}")
    print(f"Device: {device}")

    x = torch.randn(4, 128, 2500, device=device)
    z_tcl, beat_pred, h = model(x)
    print(f"\nInput:     {x.shape}")
    print(f"z_tcl:     {z_tcl.shape}  norm={z_tcl.norm(dim=1)[:2].tolist()}")
    print(f"beat_pred: {beat_pred.shape}  values={beat_pred.detach().cpu().numpy()}")
    print(f"h:         {h.shape}")

    assert z_tcl.shape == (4, 128), f"Bad z_tcl: {z_tcl.shape}"
    assert beat_pred.shape == (4,), f"Bad beat_pred: {beat_pred.shape}"
    assert h.shape == (4, 256), f"Bad h: {h.shape}"
    # Check L2 normalization
    norms = z_tcl.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), "z_tcl not normalized"

    # Check spatial mixer is (128, 128, 1)
    print(f"\nSpatial mixer weight: {model.spatial_mixer.weight.shape}")
    assert model.spatial_mixer.weight.shape == (128, 128, 1)

    print("\nAll shapes OK!")
