"""
CW-5 SubjectEncoder: predict, from raw EEG only, the per-subject spatial filter s
and temporal kernel k that CW-4b-oracle obtains with ECG, and build the
generator condition

    z(t) = s^T x(t),    yhat(t) = sum_j k[j] * z(t + lag_j),   lag_j in {-50, -48, ..., 50} samples

with exactly the oracle's convention (src/data/make_virtual_channel.py:
apply_kernel) and two-step scaling: z is robust-scaled and clipped to +-10,
then the kernel output is robust-scaled and clipped to +-10. The oracle uses
whole-recording statistics; at use time we only have a context, so
apply_condition takes the statistics from the context (or explicit ones).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 500
MARGIN = 50                                 # samples = 100 ms, kernel half-width
KERNEL_LAGS = np.arange(-MARGIN, MARGIN + 1, 2)
N_TAPS = len(KERNEL_LAGS)                   # 51
WIN = 2500
CLIP = 10.0


# --------------------------------------------------------------------------- #
# Condition operations
# --------------------------------------------------------------------------- #

def dense_kernel(k):
    """(B, 51) taps on the 2-sample lag grid -> (B, 101) dense correlation kernel."""
    dense = k.new_zeros(k.shape[0], 2 * MARGIN + 1)
    dense[:, KERNEL_LAGS + MARGIN] = k
    return dense


def apply_kernel_torch(z, k, pad_edges=False):
    """yhat(t) = sum_j k[j] z(t + lag_j) for every t with full kernel support.

    Args:
        z: (B, L) signal.
        k: (B, 51) kernel per batch element.
        pad_edges: if True, return length L with zeros at the first/last
            MARGIN samples (identical to make_virtual_channel.apply_kernel);
            otherwise return the valid part, length L - 2*MARGIN.
    """
    B, L = z.shape
    weight = dense_kernel(k).unsqueeze(1)                    # (B, 1, 101)
    out = F.conv1d(z.reshape(1, B, L), weight, groups=B)     # cross-correlation, (1, B, L-100)
    out = out.reshape(B, L - 2 * MARGIN)
    if pad_edges:
        out = F.pad(out, (MARGIN, MARGIN))
    return out


def robust_stats(x):
    """Median and IQR along the last dim, IQR floored at 1e-8 (as preprocess.robust_scale)."""
    q = torch.quantile(x, torch.tensor([0.25, 0.5, 0.75], dtype=x.dtype, device=x.device), dim=-1)
    return q[1], torch.clamp(q[2] - q[0], min=1e-8)


def raw_condition(s, k, x_win):
    """Unscaled condition for the training loss.

    Args:
        s: (B, C); k: (B, 51); x_win: (B, W, C, WIN + 2*MARGIN) windows with margins.

    Notes:
        Training windows are always interior (full kernel support inside the
        recording, guaranteed by the data sampler), so no validity mask is applied.

    Returns:
        (B, W, WIN)
    """
    B, W, C, L = x_win.shape
    z = torch.einsum("bc,bwcl->bwl", s, x_win).reshape(B * W, L)
    k_rep = k.repeat_interleave(W, dim=0)
    return apply_kernel_torch(z, k_rep).reshape(B, W, L - 2 * MARGIN)


def apply_condition(s, k, x_win, x_ctx, valid=None, stats=None, ctx_is_recording=False):
    """Scaled condition, identical to the oracle files when x_ctx is the whole recording.

    Args:
        s: (B, C) spatial filter.
        k: (B, 51) kernel.
        x_win: (B, W, C, WIN + 2*MARGIN) windows with +-MARGIN samples of EEG.
        x_ctx: (B, C, Lc) context EEG used for the robust statistics (ignored if stats given).
        valid: optional (B, W, WIN) bool; False where the oracle kernel had no
            full support in the recording (output 0 before the second scaling).
        stats: optional (z_med, z_iqr, y_med, y_iqr), each (B,), instead of context statistics.
        ctx_is_recording: only used when computing context statistics. If False
            (default), the kernel-output statistics use only the context samples
            with full kernel support (valid part, the context edges are not true
            recording edges). If True, the context is the whole recording, whose
            edges are true recording edges with zero kernel output, so the output
            is zero-padded (pad_edges=True), reproducing the oracle exactly.

    Notes:
        s, k, x_win and x_ctx must share dtype and device (evaluation casts
        network outputs to float64).

    Returns:
        (B, W, WIN) yhat.
    """
    B, W, C, L = x_win.shape
    if stats is None:
        z_ctx = torch.einsum("bc,bcl->bl", s, x_ctx)
        z_med, z_iqr = robust_stats(z_ctx)
        z_ctx_s = torch.clamp((z_ctx - z_med[:, None]) / z_iqr[:, None], -CLIP, CLIP)
        y_ctx = apply_kernel_torch(z_ctx_s, k, pad_edges=ctx_is_recording)
        y_med, y_iqr = robust_stats(y_ctx)
    else:
        z_med, z_iqr, y_med, y_iqr = stats
    z_win = torch.einsum("bc,bwcl->bwl", s, x_win)
    z_win = torch.clamp((z_win - z_med[:, None, None]) / z_iqr[:, None, None], -CLIP, CLIP)
    k_rep = k.repeat_interleave(W, dim=0)
    y = apply_kernel_torch(z_win.reshape(B * W, L), k_rep).reshape(B, W, L - 2 * MARGIN)
    if valid is not None:
        y = torch.where(valid, y, torch.zeros_like(y))
    return torch.clamp((y - y_med[:, None, None]) / y_iqr[:, None, None], -CLIP, CLIP)


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #

def _conv_stack(chans, kernel, stride):
    """Stack of Conv1d(kernel, stride, same-style padding) + GELU between consecutive channel sizes."""
    layers = []
    for a, b in zip(chans[:-1], chans[1:]):
        layers += [nn.Conv1d(a, b, kernel, stride=stride, padding=kernel // 2), nn.GELU()]
    return nn.Sequential(*layers)


class SpatialHead(nn.Module):
    """Context EEG (B, C, L) @ 500 Hz -> unit spatial filter s (B, C).

    Decimate to 100 Hz (signal is already low-passed < 40 Hz), shared per-channel
    CNN (stride 16 -> one frame every 160 ms), then in every frame two
    self-attention blocks across channels (no positional/electrode embedding),
    mean over frames, one linear weight per channel. Permutation-equivariant
    in the channels by construction.
    """

    def __init__(self, d=64, n_layers=2, n_heads=4, decim=5):
        super().__init__()
        self.decim = decim
        self.cnn = _conv_stack([1, 32, 64, 64, d], kernel=9, stride=2)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=2 * d,
                                           dropout=0.1, batch_first=True, norm_first=True)
        self.attn = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        B, C, L = x.shape
        x = F.avg_pool1d(x, self.decim)                          # (B, C, L/5) @ 100 Hz
        h = self.cnn(x.reshape(B * C, 1, -1))                    # (B*C, d, F)
        d, Fr = h.shape[1], h.shape[2]
        h = h.reshape(B, C, d, Fr).permute(0, 3, 1, 2).reshape(B * Fr, C, d)
        h = self.attn(h)                                         # attention across channels, per frame
        h = h.reshape(B, Fr, C, d).mean(dim=1)                   # (B, C, d)
        v = self.out(self.norm(h)).squeeze(-1)                   # (B, C)
        return v / v.norm(dim=1, keepdim=True).clamp_min(1e-8)


class TemporalHead(nn.Module):
    """Cardiac channel of the context z (B, L) @ 500 Hz -> kernel k (B, 51)."""

    def __init__(self, hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, 15, stride=2, padding=7), nn.GELU(),
            nn.Conv1d(32, 64, 9, stride=2, padding=4), nn.GELU(),
            nn.Conv1d(64, 64, 9, stride=2, padding=4), nn.GELU(),
            nn.Conv1d(64, 128, 9, stride=2, padding=4), nn.GELU(),
        )
        self.mlp = nn.Sequential(nn.Linear(256, hidden), nn.GELU(), nn.Linear(hidden, N_TAPS))

    def forward(self, z):
        med, iqr = robust_stats(z)
        z = torch.clamp((z - med[:, None]) / iqr[:, None], -CLIP, CLIP)
        h = self.cnn(z.unsqueeze(1))                              # (B, 128, L/16)
        h = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)    # (B, 256)
        return self.mlp(h)


class SubjectEncoder(nn.Module):
    """60 s of raw EEG -> (s, k). Context length is free (global pooling)."""

    def __init__(self):
        super().__init__()
        self.spatial = SpatialHead()
        self.temporal = TemporalHead()

    def forward(self, x_ctx):
        s = self.spatial(x_ctx)
        z_ctx = torch.einsum("bc,bcl->bl", s, x_ctx)
        k = self.temporal(z_ctx)
        return s, k
