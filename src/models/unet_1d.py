"""1D U-Net denoiser for diffusion-based ECG generation.

Architecture:
    Noisy ECG (B, 1, 2500) + timestep t + optional EEG context (B, 125, 256)
        -> 4-level U-Net with skip connections
        -> Predicted noise/v (B, 1, 2500)

Cross-attention at levels 1 (seq=1250) and 2 (seq=625) injects EEG conditioning,
plus always at the bottleneck (seq=312).
Self-attention at the bottleneck captures global ECG structure.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional encoding for diffusion timestep.

    Args:
        dim: embedding dimension
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        Args:
            t: (B,) integer timesteps

        Returns:
            (B, dim) embedding
        """
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device) / half
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    """Residual block with time embedding injection.

    GroupNorm -> SiLU -> Conv1d -> time_emb add -> GroupNorm -> SiLU -> Dropout -> Conv1d -> residual

    Args:
        channels: input channels
        out_channels: output channels (if None, same as channels)
        time_emb_dim: dimension of the time embedding vector
        dropout: dropout rate
    """

    def __init__(self, channels, out_channels=None, time_emb_dim=512,
                 dropout=0.1):
        super().__init__()
        out_channels = out_channels or channels

        self.norm1 = nn.GroupNorm(32, channels)
        self.conv1 = nn.Conv1d(channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels),
        )
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)

        self.skip = (nn.Conv1d(channels, out_channels, 1)
                     if channels != out_channels else nn.Identity())

    def forward(self, x, time_emb):
        """
        Args:
            x: (B, C, L)
            time_emb: (B, time_emb_dim)

        Returns:
            (B, C_out, L)
        """
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Inject time info
        t = self.time_proj(time_emb).unsqueeze(-1)  # (B, C_out, 1)
        h = h + t

        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.skip(x)


class CrossAttention(nn.Module):
    """Multi-head cross-attention. Q from denoising path, K/V from EEG context.

    Args:
        query_dim: dimension of query features
        context_dim: dimension of context (K/V) features
        heads: number of attention heads
    """

    def __init__(self, query_dim, context_dim, heads=8):
        super().__init__()
        self.heads = heads
        self.head_dim = query_dim // heads
        self.scale = self.head_dim ** -0.5

        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(context_dim, query_dim, bias=False)
        self.to_v = nn.Linear(context_dim, query_dim, bias=False)
        self.to_out = nn.Linear(query_dim, query_dim)
        self.norm = nn.LayerNorm(query_dim)

    def forward(self, x, context):
        """
        Args:
            x: (B, L_q, D) query features (from U-Net)
            context: (B, L_kv, D_ctx) context features (from EEG encoder)

        Returns:
            (B, L_q, D) attended features
        """
        residual = x
        x = self.norm(x)

        B, L_q, _ = x.shape
        H = self.heads

        q = self.to_q(x).view(B, L_q, H, self.head_dim).transpose(1, 2)
        k = self.to_k(context).view(B, -1, H, self.head_dim).transpose(1, 2)
        v = self.to_v(context).view(B, -1, H, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L_q, -1)
        out = self.to_out(out)

        return residual + out


class SelfAttention(nn.Module):
    """Multi-head self-attention with pre-norm residual.

    Args:
        dim: feature dimension
        heads: number of attention heads
    """

    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x):
        """
        Args:
            x: (B, L, D)

        Returns:
            (B, L, D)
        """
        residual = x
        x = self.norm(x)

        B, L, _ = x.shape
        H = self.heads

        qkv = self.to_qkv(x).view(B, L, 3, H, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        out = self.to_out(out)

        return residual + out


class Downsample1D(nn.Module):
    """Learned 2x downsampling via strided convolution."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample1D(nn.Module):
    """Learned 2x upsampling via transposed convolution."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, channels, kernel_size=4, stride=2,
                                       padding=1)

    def forward(self, x):
        return self.conv(x)


class UNet1D(nn.Module):
    """1D U-Net denoiser with time conditioning and optional cross-attention.

    Args:
        in_channels: input signal channels (1 for ECG)
        out_channels: output channels (1 for predicted noise)
        channels: list of channel counts per level, e.g. [128, 128, 256, 512]
        time_emb_dim: time embedding dimension
        context_dim: EEG context dimension (for cross-attention K/V)
        attn_levels: which levels (0-indexed) get cross-attention
        num_heads: number of attention heads
        dropout: dropout rate in ResBlocks
    """

    def __init__(self, in_channels=1, out_channels=1,
                 channels=(128, 128, 256, 512),
                 time_emb_dim=512, context_dim=256,
                 attn_levels=(1, 2), num_heads=8, dropout=0.1):
        super().__init__()
        self.channels = list(channels)
        self.attn_levels = set(attn_levels)

        # Time embedding MLP
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim // 2),
            nn.Linear(time_emb_dim // 2, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Input projection
        self.in_conv = nn.Conv1d(in_channels, channels[0], kernel_size=1)

        # Encoder
        # Use plain lists (not nn.ModuleList) because they may contain None entries
        # for levels without attention. Register actual modules explicitly.
        self._encoder_blocks = nn.ModuleList()
        self._encoder_attns = nn.ModuleList()
        self._downsamplers = nn.ModuleList()
        # Parallel Python lists track None slots for attention
        self._enc_attn_present = []

        for i in range(len(channels) - 1):
            ch_in = channels[i]
            ch_out = channels[i + 1]
            block = ResBlock(ch_in, ch_out, time_emb_dim, dropout)
            self._encoder_blocks.append(block)
            self._downsamplers.append(Downsample1D(ch_out))
            if i in self.attn_levels:
                self._encoder_attns.append(CrossAttention(ch_out, context_dim, num_heads))
                self._enc_attn_present.append(True)
            else:
                self._enc_attn_present.append(False)

        # Bottleneck
        bot_ch = channels[-1]
        self.bottleneck_res1 = ResBlock(bot_ch, bot_ch, time_emb_dim, dropout)
        self.bottleneck_self_attn = SelfAttention(bot_ch, num_heads)
        self.bottleneck_cross_attn = CrossAttention(bot_ch, context_dim, num_heads)
        self.bottleneck_res2 = ResBlock(bot_ch, bot_ch, time_emb_dim, dropout)

        # Decoder (mirror of encoder, reversed)
        self._upsamplers = nn.ModuleList()
        self._decoder_blocks = nn.ModuleList()
        self._decoder_attns = nn.ModuleList()
        self._dec_attn_present = []

        for i in range(len(channels) - 2, -1, -1):
            ch_out = channels[i]
            # Skip connection doubles the channels coming into the decoder block
            ch_in = channels[i + 1] + channels[i + 1]
            self._upsamplers.append(Upsample1D(channels[i + 1]))
            self._decoder_blocks.append(ResBlock(ch_in, ch_out, time_emb_dim, dropout))
            if i in self.attn_levels:
                self._decoder_attns.append(CrossAttention(ch_out, context_dim, num_heads))
                self._dec_attn_present.append(True)
            else:
                self._dec_attn_present.append(False)

        # Output projection
        self.out_norm = nn.GroupNorm(32, channels[0])
        self.out_conv = nn.Conv1d(channels[0], out_channels, kernel_size=1)

    def forward(self, x, t, context=None):
        """
        Args:
            x: (B, in_channels, L) noisy signal
            t: (B,) integer diffusion timesteps
            context: (B, L_ctx, context_dim) optional EEG conditioning.
                     If None, cross-attention layers are skipped
                     (residual connection passthrough).

        Returns:
            (B, out_channels, L) predicted noise
        """
        t_emb = self.time_emb(t)  # (B, time_emb_dim)

        h = self.in_conv(x)  # (B, channels[0], L)

        # Encoder — store pre-downsampled features as skip connections
        skips = [h]
        enc_attn_idx = 0
        for i, (block, down) in enumerate(zip(self._encoder_blocks, self._downsamplers)):
            h = block(h, t_emb)
            if self._enc_attn_present[i] and context is not None:
                attn = self._encoder_attns[enc_attn_idx]
                h = h.permute(0, 2, 1)          # (B, L, C)
                h = attn(h, context)
                h = h.permute(0, 2, 1)          # (B, C, L)
            if self._enc_attn_present[i]:
                enc_attn_idx += 1
            skips.append(h)
            h = down(h)

        # Bottleneck
        h = self.bottleneck_res1(h, t_emb)
        h = h.permute(0, 2, 1)
        h = self.bottleneck_self_attn(h)
        if context is not None:
            h = self.bottleneck_cross_attn(h, context)
        h = h.permute(0, 2, 1)
        h = self.bottleneck_res2(h, t_emb)

        # Decoder
        dec_attn_idx = 0
        for i, (up, block) in enumerate(zip(self._upsamplers, self._decoder_blocks)):
            h = up(h)
            skip = skips.pop()
            # Handle length mismatch from non-power-of-2 signal lengths
            if h.shape[-1] != skip.shape[-1]:
                diff = skip.shape[-1] - h.shape[-1]
                h = F.pad(h, (0, diff))
            h = torch.cat([h, skip], dim=1)
            h = block(h, t_emb)
            if self._dec_attn_present[i] and context is not None:
                attn = self._decoder_attns[dec_attn_idx]
                h = h.permute(0, 2, 1)
                h = attn(h, context)
                h = h.permute(0, 2, 1)
            if self._dec_attn_present[i]:
                dec_attn_idx += 1

        # Output
        h = self.out_norm(h)
        h = F.silu(h)
        h = self.out_conv(h)

        return h
