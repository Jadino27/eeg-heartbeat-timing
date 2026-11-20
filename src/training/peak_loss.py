"""
R-peak localisation loss and ŷ peak score (CW-7 improvement 1).

The supervisor's metric takes, for every interior beat of a window, the argmax of the signal inside the
interval bounded by the midpoints to the neighbouring R-peaks (``scripts/cw4b_peak_error.py``). The loss is
its differentiable counterpart: inside the same interval, softmax(z(ŷ)/τ) is matched to a narrow Gaussian
centred on the true R-peak (KL divergence), with z the per-window standardisation of ŷ and τ learnable.
"""

import math

import numpy as np
import torch
import torch.nn as nn

FS = 500
JMAX = 24          # max interior beats per 5-s window (24 beats = 288 bpm, never reached)
SIGMA = 5          # target Gaussian width in samples (10 ms)
TOL_MS = 50.0


def beat_table(rpeaks_local, jmax=JMAX):
    """Interior beats of a window as (lo, hi, r) rows, padded with -1.

    Parameters
    ----------
    rpeaks_local : array-like of int
        Sorted R-peak positions relative to the window start, all inside the window.
    jmax : int
        Number of rows of the table.

    Returns
    -------
    numpy.ndarray, shape (jmax, 3), int64
        Row j-1 for beat j = 1 … n-2: lo = (r[j-1]+r[j])//2, hi = (r[j]+r[j+1])//2, r = r[j].
        Same intervals as ``cw4b_peak_error.beat_errors``.
    """
    r = np.asarray(rpeaks_local, dtype=np.int64)
    out = np.full((jmax, 3), -1, dtype=np.int64)
    n = max(len(r) - 2, 0)
    if n > jmax:
        raise ValueError(f"{n} interior beats > jmax={jmax}")
    for j in range(1, len(r) - 1):
        out[j - 1] = ((r[j - 1] + r[j]) // 2, (r[j] + r[j + 1]) // 2, r[j])
    return out


class PeakLocalisationLoss(nn.Module):
    """Mean over beats of KL(q || p), p = interval softmax of z(ŷ)/τ, q = Gaussian at the true R-peak.

    Parameters
    ----------
    sigma : float
        Width of the target Gaussian in samples.
    tau_init : float
        Initial temperature; τ = exp(log_tau) is learnable.
    """

    def __init__(self, sigma=SIGMA, tau_init=0.3):
        super().__init__()
        self.sigma = float(sigma)
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))

    @property
    def tau(self):
        return self.log_tau.exp()

    def tau_value(self):
        """Current temperature as a Python float (no graph)."""
        return float(self.log_tau.detach().exp())

    def forward(self, yhat, beats, valid=None):
        """
        Parameters
        ----------
        yhat : torch.Tensor, shape (B, L)
        beats : torch.Tensor, shape (B, J, 3), int
            ``beat_table`` rows; rows with lo < 0 are padding.
        valid : torch.Tensor, shape (B, L), bool, optional
            Beats whose interval contains an invalid sample are ignored.

        Returns
        -------
        torch.Tensor, scalar
            0 if the batch has no usable beat (keeps the graph).
        """
        B, L = yhat.shape
        y = yhat.float()
        z = (y - y.mean(-1, keepdim=True)) / y.std(-1, keepdim=True).clamp_min(1e-6)
        lo, hi, r = beats[..., 0, None], beats[..., 1, None], beats[..., 2, None]     # (B, J, 1)
        t = torch.arange(L, device=y.device)[None, None, :]                              # (1, 1, L)
        inside = (t >= lo) & (t < hi) & (lo >= 0)                                        # (B, J, L)
        use = inside.any(-1)
        if valid is not None:
            use = use & ~(inside & ~valid[:, None, :]).any(-1)
        if not use.any():
            return yhat.sum() * 0.0
        inside, r = inside[use], r[use].float()                                          # (N, L), (N, 1)
        logits = (z[:, None, :] / self.tau).expand(B, beats.shape[1], L)[use]
        logp = torch.log_softmax(logits.masked_fill(~inside, float("-inf")), dim=-1)
        logq_un = -0.5 * ((t[0].float() - r) / self.sigma) ** 2
        logq = torch.log_softmax(logq_un.masked_fill(~inside, float("-inf")), dim=-1)
        q = logq.exp()
        kl = torch.where(inside, q * (logq - logp), torch.zeros_like(logp)).sum(-1)
        return kl.mean()


def beat_errors_ms(signal, rpeaks_local, valid=None):
    """Signed error (ms) of argmax(signal) in each interior beat interval (as cw4b_peak_error.beat_errors).

    Beats whose interval contains an invalid sample are skipped when ``valid`` is given.
    """
    errs = []
    for lo, hi, r in beat_table(rpeaks_local, jmax=max(len(rpeaks_local), 1)):
        if lo < 0 or (valid is not None and not np.all(valid[lo:hi])):
            continue
        errs.append((lo + int(np.argmax(signal[lo:hi])) - r) / FS * 1000.0)
    return errs


def peak_score(signals, rpeaks_list, valids=None, tol_ms=TOL_MS):
    """Fraction of interior beats with |argmax error| <= tol_ms over a subject's windows (nan if no beat)."""
    errs = []
    for w, (s, rp) in enumerate(zip(signals, rpeaks_list)):
        errs += beat_errors_ms(np.asarray(s), rp, None if valids is None else np.asarray(valids[w]))
    return float(np.mean(np.abs(errs) <= tol_ms)) if errs else float("nan")
