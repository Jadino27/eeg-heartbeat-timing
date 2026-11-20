"""CardioDetect — CNN-Transformer for R-peak detection from raw EEG.

Architecture:
    Raw EEG (B, 128, 2500)
        → Temporal Conv1d(128, 64, k=25, pad=12) + BN + GELU
        → Depthwise Refinement Conv1d(64, 64, k=9, pad=4, groups=64) + BN + GELU
        → Pointwise Conv1d(64, d_model, k=1) + Dropout
        → Patch Embed Conv1d(d_model, d_model, k=5, s=5) + BN  [2500→500]
        → Sinusoidal Positional Encoding
        → Transformer Encoder × n_layers
        → Upsample ConvTranspose1d  [500→2500]
        → Detection Head: Conv1d → Sigmoid → (B, 1, 2500)
        → Contrastive Head: AvgPool → Linear → L2-norm → (B, proj_dim)

Note on spatial mixing: Conv1d with in_channels=128 inherently learns
spatial filters across all EEG channels. Each of the 64 output features
is a learned linear combination of all 128 channels weighted over a 25-sample
(50ms) temporal window.
"""
import math
import torch
import torch.nn as nn


class CardioDetect(nn.Module):
    """R-peak detector with contrastive and DANN heads.

    Args:
        in_channels: number of EEG channels (default 128)
        d_model: Transformer embedding dimension (default 256)
        n_heads: number of attention heads (default 8)
        n_layers: number of Transformer encoder layers (default 4)
        dim_ff: feed-forward dimension (default 1024)
        dropout: dropout rate (default 0.1)
        proj_dim: contrastive projection dimension (default 128)
    """

    def __init__(self, in_channels=128, d_model=256, n_heads=8,
                 n_layers=4, dim_ff=1024, dropout=0.1, proj_dim=128):
        super().__init__()
        self.d_model = d_model
        mid_ch = 64

        # --- CNN Front-End ---
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_ch, kernel_size=25, padding=12),
            nn.BatchNorm1d(mid_ch),
            nn.GELU(),
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv1d(mid_ch, mid_ch, kernel_size=9, padding=4, groups=mid_ch),
            nn.BatchNorm1d(mid_ch),
            nn.GELU(),
        )
        self.pointwise = nn.Sequential(
            nn.Conv1d(mid_ch, d_model, kernel_size=1),
            nn.Dropout(dropout),
        )

        # --- Patch Embedding (5x temporal downsampling) ---
        self.patch_embed = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=5),
            nn.BatchNorm1d(d_model),
        )

        # --- Positional Encoding (sinusoidal, fixed) ---
        self.register_buffer("pos_encoding", self._sinusoidal_pe(500, d_model))

        # --- Transformer Encoder ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # --- Upsample (restore original resolution) ---
        self.upsample = nn.Sequential(
            nn.ConvTranspose1d(d_model, d_model // 2, kernel_size=5, stride=5),
            nn.GELU(),
        )

        # --- Detection Head ---
        self.detection_head = nn.Sequential(
            nn.Conv1d(d_model // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # --- Contrastive Head ---
        self.contrastive_pool = nn.AdaptiveAvgPool1d(1)
        self.contrastive_proj = nn.Linear(d_model, proj_dim)

        self._init_weights()

    def _sinusoidal_pe(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, max_len, d_model)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """Forward pass.

        Args:
            x: (B, in_channels, 2500) raw EEG

        Returns:
            heatmap: (B, 1, 2500) R-peak probability heatmap
            embedding: (B, proj_dim) L2-normalized contrastive embedding
            transformer_out: (B, d_model, 500) for analysis/visualization
        """
        # CNN front-end
        h = self.temporal_conv(x)       # (B, 64, 2500)
        h = self.spatial_conv(h)        # (B, 64, 2500)
        h = self.pointwise(h)           # (B, 256, 2500)

        # Patch embedding
        h = self.patch_embed(h)         # (B, 256, 500)

        # Positional encoding + Transformer
        seq_len = h.shape[2]
        h = h.permute(0, 2, 1)                         # (B, 500, 256)
        h = h + self.pos_encoding[:, :seq_len, :]
        h = self.transformer(h)                         # (B, 500, 256)
        transformer_out = h.permute(0, 2, 1)            # (B, 256, 500)

        # Contrastive head
        pooled = self.contrastive_pool(transformer_out).squeeze(-1)  # (B, 256)
        embedding = self.contrastive_proj(pooled)                     # (B, proj_dim)
        embedding = nn.functional.normalize(embedding, dim=1)

        # Upsample + detection
        h_up = self.upsample(transformer_out)   # (B, 128, 2500)
        heatmap = self.detection_head(h_up)     # (B, 1, 2500)

        return heatmap, embedding, transformer_out


if __name__ == "__main__":
    model = CardioDetect()
    x = torch.randn(2, 128, 2500)
    heatmap, emb, t_out = model(x)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Heatmap: {heatmap.shape}, Embedding: {emb.shape}, Transformer: {t_out.shape}")
