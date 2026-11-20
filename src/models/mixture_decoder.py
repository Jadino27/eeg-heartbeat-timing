"""
CW-7 mixture shared decoder: one subject-invariant, non-linear EEG -> ECG condition.

y(t) = sum_k g_k(t) z_k(t),  z_k(t) = sum_c sum_l W_k[c, l] x_c(t + LAGS[l]),
g(t) = softmax over K of a small convolutional selector that reads the raw EEG.

Input windows carry MARGIN = 50 samples of EEG on each side (the lag support).
With K = 1 the model is exactly the pooled linear decoder of scripts/pooled_decoder.py.
Spec: docs/superpowers/specs/2026-10-17-cw7-mixture-shared-decoder-design.md
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 500
MARGIN = 50
LAGS = np.arange(-50, 51, 2)               # +-100 ms at 4 ms, as the pooled decoder
POOL = 25                                  # selector frame = 50 ms
SPEC_BAND = (0.6, 3.0)                     # heart-rate band (Hz) of the spectral term
DILATION = int(LAGS[1] - LAGS[0])          # conv1d dilation reproducing the lag spacing
assert MARGIN == -LAGS[0] == LAGS[-1], "MARGIN must equal the lag support"


class MixtureDecoder(nn.Module):
    """K lagged linear filters mixed by a learned, context-dependent selector.

    Parameters
    ----------
    K : int
        Number of filters.
    n_channels : int
        EEG channels.
    hidden : int
        Selector width.

    Attributes
    ----------
    filters : torch.nn.Parameter
        Filter bank, shape (K, n_channels, len(LAGS)).
    filters_init : torch.Tensor
        Buffer with the filters at initialisation (L2-SP anchor), same shape.
    """

    def __init__(self, K, n_channels=128, hidden=16):
        super().__init__()
        self.K = K
        self.filters = nn.Parameter(torch.zeros(K, n_channels, len(LAGS)))
        self.register_buffer("filters_init", torch.zeros(K, n_channels, len(LAGS)))
        self.sel_in = nn.Conv1d(n_channels, hidden, 1)
        self.sel_local = nn.Conv1d(hidden, hidden, POOL, padding=POOL // 2, groups=hidden)
        self.sel_ctx1 = nn.Conv1d(hidden, hidden, 9, padding=4)
        self.sel_ctx2 = nn.Conv1d(hidden, hidden, 9, padding=4)
        self.sel_out = nn.Conv1d(hidden, K, 1)

    def filter_outputs(self, x):
        """Apply the K lagged filters.

        Parameters
        ----------
        x : torch.Tensor, shape (B, C, L + 2*MARGIN)

        Returns
        -------
        torch.Tensor, shape (B, K, L)
            Dilation 2 over 51 taps = lags -50..50 step 2.
        """
        return F.conv1d(x, self.filters, dilation=DILATION)

    def selector(self, x, L):
        """Softmax mixture weights from the raw EEG.

        Parameters
        ----------
        x : torch.Tensor, shape (B, C, L + 2*MARGIN)
        L : int
            Output length.

        Returns
        -------
        torch.Tensor, shape (B, K, L)
            Weights, softmax over K. Frame j is centred at sample 25*j + 12 of x.
        """
        h = self.sel_in(x)
        h = F.gelu(self.sel_local(h))      # odd kernel with 'same' padding keeps the length
        h = F.avg_pool1d(h, POOL, ceil_mode=True)
        h = F.gelu(self.sel_ctx1(h))
        h = F.gelu(self.sel_ctx2(h))
        logits = F.interpolate(self.sel_out(h), scale_factor=POOL, mode="linear",
                               align_corners=False)[..., :x.shape[-1]]
        return torch.softmax(logits[..., MARGIN:MARGIN + L], dim=1)

    def forward(self, x):
        """Decode an EEG window.

        The selector receptive field is <= +-420 samples (bound; about 200 measured): chunked inference must
        overlap chunks by >= 500 samples and start chunks at multiples of POOL. For K > 1 the first ~200 samples of a recording see the
        selector's zero padding (inside the 60-s scaling reference, about 0.3 %, negligible).

        Parameters
        ----------
        x : torch.Tensor, shape (B, C, L + 2*MARGIN)

        Returns
        -------
        yhat : torch.Tensor, shape (B, L)
        g : torch.Tensor, shape (B, K, L)
            Mixture weights.
        """
        z = self.filter_outputs(x)
        g = self.selector(x, z.shape[-1])
        return (g * z).sum(1), g

    @torch.no_grad()
    def init_from(self, pooled_w, pcs):
        """Filter 1 = pooled decoder; filters 2..K = given directions rescaled to its norm.

        The selector output layer is zeroed with bias 5 on filter 1, so g_1 =
        e^5 / (e^5 + K - 1) for any input (about 0.98 for K=4, 0.955 for K=8): close
        to, not exactly, the pooled decoder for K > 1 (exact for K = 1).

        Parameters
        ----------
        pooled_w : ndarray, shape (C, 51)
        pcs : ndarray, shape (>= K-1, C, 51)
        """
        shape = tuple(self.filters.shape[1:])
        kw = dict(dtype=self.filters.dtype, device=self.filters.device)
        assert tuple(np.shape(pooled_w)) == shape, f"pooled_w shape {np.shape(pooled_w)} != {shape}"
        assert len(pcs) >= self.K - 1, f"need {self.K - 1} directions, got {len(pcs)}"
        w0 = torch.as_tensor(np.asarray(pooled_w), **kw)
        self.filters[0] = w0
        for k in range(1, self.K):
            pc = torch.as_tensor(np.asarray(pcs[k - 1]), **kw)
            self.filters[k] = pc * (w0.norm() / pc.norm().clamp_min(1e-12))
        self.filters_init.copy_(self.filters)
        self.sel_out.weight.zero_()
        self.sel_out.bias.zero_()
        if self.K > 1:
            self.sel_out.bias[0] = 5.0

    def l2sp(self):
        """L2-SP penalty sum_k ||W_k - W_k^0||^2 / ||W_1^0||^2.

        Returns
        -------
        torch.Tensor, scalar

        Raises
        ------
        RuntimeError
            If called before init_from (anchor still all zeros).
        """
        denom = (self.filters_init[0] ** 2).sum()
        if float(denom) == 0.0:
            raise RuntimeError("l2sp called before init_from")
        return ((self.filters - self.filters_init) ** 2).sum() / denom


def masked_corr(y, target, valid):
    """Pearson correlation per row over the valid samples (NaN/inf outside are ignored).

    Parameters
    ----------
    y, target : torch.Tensor, shape (B, L)
    valid : torch.Tensor, shape (B, L), bool

    Returns
    -------
    torch.Tensor, shape (B,)
        0 for rows without valid samples.
    """
    zero = torch.zeros((), dtype=y.dtype, device=y.device)
    y = torch.where(valid, y, zero)
    target = torch.where(valid, target.to(y.dtype), zero)
    v = valid.to(y.dtype)
    n = v.sum(-1).clamp_min(1.0)
    ym = (y * v).sum(-1, keepdim=True) / n[:, None]
    tm = (target * v).sum(-1, keepdim=True) / n[:, None]
    yc, tc = (y - ym) * v, (target - tm) * v
    return (yc * tc).sum(-1) / (yc.norm(dim=-1) * tc.norm(dim=-1)).clamp_min(1e-8)


def spectral_loss(y, target, fs=FS, band=SPEC_BAND):
    """Squared distance between normalised power spectra in the heart-rate band, mean over the batch.

    Amplitude-invariant (spectra normalised to unit sum in the band); phase-blind by
    construction. Assumes fully valid windows (training windows always are; masks are
    ignored). A 5-s window has 0.2 Hz resolution, i.e. only ~13 bins in the band.

    Parameters
    ----------
    y, target : torch.Tensor, shape (B, L)
    fs : float
        Sampling rate (Hz).
    band : tuple of float
        (low, high) in Hz.

    Returns
    -------
    torch.Tensor, scalar
    """
    y, target = y.float(), target.float()
    win = torch.hann_window(y.shape[-1], dtype=y.dtype, device=y.device)
    freqs = torch.fft.rfftfreq(y.shape[-1], 1.0 / fs, device=y.device, dtype=y.dtype)
    sel = (freqs >= band[0]) & (freqs <= band[1])

    def psd(s):
        p = torch.fft.rfft((s - s.mean(-1, keepdim=True)) * win).abs() ** 2
        p = p[..., sel]
        return p / p.sum(-1, keepdim=True).clamp_min(1e-12)

    return ((psd(y) - psd(target)) ** 2).sum(-1).mean()


def deviation_pcs(fits_dir, subjects, n):
    """Leading principal directions of the subjects' own decoders minus their mean.

    Each decoder (fits_dir/{sid}.npz:ridge_w, (C, 51)) is unit-normalised first. Each
    returned PC is sign-flipped so its largest-|value| entry is positive (deterministic).

    Parameters
    ----------
    fits_dir : str
    subjects : list of str
        Training (fold) subjects ONLY: using held-out subjects leaks test information.
    n : int
        Number of directions, 0 <= n <= len(subjects) - 1.

    Returns
    -------
    ndarray, shape (n, C, 51)
    """
    assert n <= len(subjects) - 1, f"n={n} exceeds rank {len(subjects) - 1} of centred decoders"
    W = np.stack([np.load(os.path.join(fits_dir, f"{s}.npz"))["ridge_w"].astype(np.float64) for s in subjects])
    U = W.reshape(len(W), -1)
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    D = U - U.mean(0)
    _, _, Vt = np.linalg.svd(D, full_matrices=False)
    pcs = Vt[:n].copy()
    if n:
        signs = np.sign(pcs[np.arange(n), np.abs(pcs).argmax(1)])
        pcs *= np.where(signs == 0, 1.0, signs)[:, None]
    return pcs.reshape(n, *W.shape[1:])
