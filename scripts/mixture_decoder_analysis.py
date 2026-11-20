"""
CW-7 analysis (POST HOC ONLY; nothing here feeds the model):
  1. scalp maps of the K filters at each filter's peak lag: decoder weights (top row, one shared symmetric
     colour scale) and activation patterns (bottom row, Haufe et al. 2014: A_k = C_x w_k, with C_x the spatial
     covariance of the validation subjects' EEG over their evaluated segments; EEG only);
  2. per validation subject, on the whole evaluated segment (last 30 % of the recording): does the selector
     move away from filter 1 when posterior alpha (8-13 Hz) power rises? Spearman correlation at 50-ms
     frames, at 5-s block level, and against a circular-shift null (``selector_vs_alpha.json`` and
     ``selettore_vs_alfa.png``). With K = 1 the selector is constant, so this part is skipped.

Alpha is measured on a FIXED posterior channel set defined from the electrode layout only (lowest quartile of
the y coordinate, nose up), with no data-driven channel selection. Expected sign: rho(1 - g1, alpha) > 0 means
that the selector leaves filter 1 when alpha rises.

Usage (cluster, from progetti/):
    python3 scripts/mixture_decoder_analysis.py --checkpoint checkpoints/cw7/final/best_mixture_decoder.pth \
        --output-dir eda_output/cw7/analysis
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.signal as sps
import torch
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from bcg_function_atlas import load_chanlocs, topoplot  # noqa: E402
from src.data.subject_context_dataset import load_recording  # noqa: E402
from src.evaluation.eval_mixture_decoder import load_model  # noqa: E402
from src.models.mixture_decoder import FS, LAGS, MARGIN, POOL  # noqa: E402

DROP_LEFT = 8                   # frames dropped at the segment start (filter/selector edge effects)
DROP_RIGHT = 17                 # frames dropped at the recording end (selector sees zero padding; RF bound +-420 samples)
BLOCK_FRAMES = 100              # 5 s blocks of 50-ms frames
N_SHIFTS = 200
MIN_SHIFT_FRAMES = 10 * FS // POOL   # circular shifts of at least 10 s
CTX = 2 * FS                    # real context per chunk side, as in make_encoder_condition.mixture_condition


def segment_weights(model, eeg, start, device, chunk=50000):
    """Selector weights over eeg[:, start:T] with chunked inference.

    Follows ``make_encoder_condition.mixture_condition``: the recording is padded with MARGIN zeros per
    side, chunks start at multiples of POOL and carry CTX = 1000 samples of real context per side
    (the selector receptive field is <= +-420 samples); only chunk centres are kept, so the result
    equals whole-recording inference.

    Parameters
    ----------
    model : MixtureDecoder
        In eval mode.
    eeg : numpy.ndarray, shape (C, T)
        Full recording.
    start : int
        First sample of the returned segment.
    device : torch.device
    chunk : int
        Chunk length, a multiple of POOL.

    Returns
    -------
    numpy.ndarray, shape (K, T - start)
        Mixture weights g_k(t) for t = start..T-1.
    """
    assert chunk % POOL == 0 and CTX % POOL == 0 and CTX >= 500, (chunk, CTX)
    C, T = eeg.shape
    pad = np.zeros((C, T + 2 * MARGIN), dtype=np.float32)
    pad[:, MARGIN:MARGIN + T] = eeg
    a0 = (start // POOL) * POOL
    g_all = np.zeros((model.K, T - a0))
    with torch.no_grad():
        for a in range(a0, T, chunk):
            b = min(T, a + chunk)
            lo, hi = max(0, a - CTX), min(T, b + CTX)
            x = torch.as_tensor(pad[:, lo:hi + 2 * MARGIN], device=device)[None]
            _, g = model(x)
            g_all[:, a - a0:b - a0] = g[0, :, a - lo:a - lo + (b - a)].double().cpu().numpy()
    return g_all[:, start - a0:]


def frame_series(x, start, pool=POOL, drop_left=DROP_LEFT, drop_right=DROP_RIGHT):
    """Mean over selector-aligned frames.

    Frame boundaries are at multiples of ``pool`` in absolute sample index (the selector frames are
    anchored at the padded recording start); a partial first/last frame is discarded, then ``drop_left``
    frames are removed at the segment start and ``drop_right`` at the recording end (where the selector sees
    zero padding, receptive-field bound +-420 samples = 17 frames).

    Parameters
    ----------
    x : numpy.ndarray, shape (..., n)
        Series whose sample 0 is absolute sample ``start``.
    start : int
        Absolute index of x[..., 0].
    pool : int
        Frame length.
    drop_left, drop_right : int
        Frames removed at the start / at the end.

    Returns
    -------
    numpy.ndarray, shape (..., n_frames)
    """
    x = np.asarray(x)
    f0 = -(-start // pool) * pool                # first multiple of pool >= start
    off = f0 - start
    n = (x.shape[-1] - off) // pool
    fr = x[..., off:off + n * pool].reshape(*x.shape[:-1], n, pool).mean(-1)
    return fr[..., drop_left:fr.shape[-1] - drop_right]


def block_means(x, block=BLOCK_FRAMES):
    """Means over consecutive blocks of ``block`` frames (remainder dropped).

    Parameters
    ----------
    x : numpy.ndarray, shape (n,)
    block : int

    Returns
    -------
    numpy.ndarray, shape (n // block,)
    """
    n = len(x) // block
    return np.asarray(x[:n * block]).reshape(n, block).mean(1)


def spearman_safe(a, b, min_n=10):
    """Spearman correlation, or None when undefined (too few points, constant series, non-finite).

    Parameters
    ----------
    a, b : numpy.ndarray, shape (n,)
    min_n : int

    Returns
    -------
    float or None
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b) or len(a) < min_n or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    ra, rb = rankdata(a) - (len(a) + 1) / 2, rankdata(b) - (len(b) + 1) / 2
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    if d == 0:
        return None
    return float((ra * rb).sum() / d)


def shift_null(a, b, n_shifts=N_SHIFTS, min_shift=MIN_SHIFT_FRAMES, rng=None):
    """Spearman rho between ``a`` and random circular shifts of ``b`` (breaks the alignment, keeps both spectra).

    Circular shifting preserves ranks, so ranks are computed once.

    Parameters
    ----------
    a, b : numpy.ndarray, shape (n,)
    n_shifts : int
    min_shift : int
        Minimum shift in frames (the shift is drawn in [min_shift, n - min_shift]).
    rng : numpy.random.Generator or None

    Returns
    -------
    numpy.ndarray, shape (n_shifts,) or None
        None when the series is too short or constant.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a)
    if n <= 2 * min_shift or spearman_safe(a, b) is None:
        return None
    rng = np.random.default_rng(0) if rng is None else rng
    ra, rb = rankdata(a) - (n + 1) / 2, rankdata(b) - (n + 1) / 2
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    shifts = rng.integers(min_shift, n - min_shift + 1, size=n_shifts)
    return np.array([(ra * np.roll(rb, int(s))).sum() / d for s in shifts])


def null_summary(obs, null):
    """Summary of the shift null against the observed rho.

    Parameters
    ----------
    obs : float or None
    null : numpy.ndarray or None

    Returns
    -------
    dict
        ``null_median``, ``null_ci`` (2.5/97.5 percentiles), ``p_shift`` = (count(null |rho| >= |obs|) + 1) /
        (n_null + 1) (never exactly 0).
    """
    if obs is None or null is None:
        return {"null_median": None, "null_ci": None, "p_shift": None}
    return {"null_median": float(np.median(null)),
            "null_ci": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
            "p_shift": float((np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1))}


def analyse_subject(g, alpha, rng=None):
    """Selector-vs-alpha statistics of one subject.

    Parameters
    ----------
    g : numpy.ndarray, shape (K, n)
        Frame-level mixture weights.
    alpha : numpy.ndarray, shape (n,)
        Frame-level posterior alpha power.
    rng : numpy.random.Generator or None

    Returns
    -------
    dict
        JSON-ready statistics (see the module docstring); ``rho_frames_away_from_filter1`` is the
        correlation of 1 - g1 with alpha.
    """
    away = 1.0 - g[0]
    obs = spearman_safe(away, alpha)
    ab, gb = block_means(alpha), block_means(away)
    out = {"rho_frames_per_k": [spearman_safe(g[k], alpha) for k in range(g.shape[0])],
           "rho_frames_away_from_filter1": obs,
           "rho_blocks": spearman_safe(gb, ab, min_n=5),   # descriptive (~27 blocks), no null
           "g1_mean": float(g[0].mean()), "g1_std": float(g[0].std()),
           "g1_iqr": float(np.percentile(g[0], 75) - np.percentile(g[0], 25)),
           "n_frames": int(g.shape[1])}
    out.update(null_summary(obs, shift_null(away, alpha, rng=rng)))
    return out


def posterior_channels(x_loc, y_loc):
    """Fixed posterior scalp channel set, defined a priori from the electrode layout only.

    Scalp electrodes are those with r = hypot(x, y) <= 0.5 (neck/peripheral channels, which carry the
    strongest BCG/EMG, are excluded); among them, those with y <= the 25th percentile of y (nose up, so
    posterior). No data-driven selection.

    Parameters
    ----------
    x_loc, y_loc : numpy.ndarray, shape (C,)

    Returns
    -------
    numpy.ndarray
        Channel indices.
    """
    x_loc, y_loc = np.asarray(x_loc), np.asarray(y_loc)
    scalp = np.hypot(x_loc, y_loc) <= 0.5
    return np.where(scalp & (y_loc <= np.percentile(y_loc[scalp], 25)))[0]


def alpha_power(eeg, start, channels):
    """Alpha (8-13 Hz) power averaged over ``channels`` for t = start..T-1.

    The band-pass runs on eeg[:, start-FS:T] (1 s of extra context) and is then cropped.

    Parameters
    ----------
    eeg : numpy.ndarray, shape (C, T)
    start : int
    channels : numpy.ndarray

    Returns
    -------
    numpy.ndarray, shape (T - start,)
    """
    sos = sps.butter(4, (8, 13), btype="band", fs=FS, output="sos")
    seg = np.asarray(eeg[channels, start - FS:], dtype=np.float64)
    return (sps.sosfiltfilt(sos, seg, axis=1)[:, FS:] ** 2).mean(0)


def activation_patterns(Cx, W, js):
    """Haufe activation patterns A_k = C_x w_k[:, j_k], normalised to max |A_k| = 1.

    Uses the peak-lag column only: an approximation of the full spatio-temporal pattern.

    Parameters
    ----------
    Cx : numpy.ndarray, shape (C, C)
    W : numpy.ndarray, shape (K, C, n_lags)
    js : sequence of int
        Peak-lag index per filter.

    Returns
    -------
    numpy.ndarray, shape (K, C)
    """
    A = np.stack([Cx @ W[k][:, j] for k, j in enumerate(js)])
    return A / np.maximum(np.abs(A).max(1, keepdims=True), 1e-12)


def plot_filter_maps(W, patterns, x_loc, y_loc, path):
    """Two-row scalp figure: decoder weights (shared scale) and activation patterns.

    Parameters
    ----------
    W : numpy.ndarray, shape (K, C, n_lags)
    patterns : numpy.ndarray, shape (K, C)
        Normalised activation patterns.
    x_loc, y_loc : numpy.ndarray
        Electrode layout.
    path : str
        Output PNG.
    """
    K = W.shape[0]
    js = [int(np.argmax(np.abs(W[k]).sum(0))) for k in range(K)]
    vmax = max(float(np.abs(W[k][:, j]).max()) for k, j in enumerate(js))
    fig, axes = plt.subplots(2, K, figsize=(3.2 * K + 1.0, 6.8), squeeze=False)
    for k, j in enumerate(js):
        topoplot(axes[0, k], W[k][:, j], x_loc, y_loc,
                 f"filtro {k + 1}\nritardo {LAGS[j] * 1000 / FS:+.0f} ms", vlim=vmax)
        topoplot(axes[1, k], patterns[k], x_loc, y_loc, f"pattern di attivazione {k + 1}", vlim=1.0)
    fig.colorbar(ScalarMappable(norm=Normalize(-vmax, vmax), cmap="RdBu_r"), ax=axes[0, :],
                 shrink=0.8, label="peso (scala comune)")
    fig.colorbar(ScalarMappable(norm=Normalize(-1, 1), cmap="RdBu_r"), ax=axes[1, :],
                 shrink=0.8, label="pattern (norm. per mappa)")
    fig.suptitle("Riga alta: pesi del decoder (non sono mappe di sorgente). Riga bassa: pattern di "
                 "attivazione (Haufe et al. 2014), solo colonna del ritardo di picco (approssimazione).\nGli elettrodi periferici oltre r=0.55 non sono colorati.",
                 fontsize=9)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_selector_vs_alpha(res, path):
    """Per-subject rho(1 - g1, alpha): frame-level point, shift-null interval, block-level marker.

    Parameters
    ----------
    res : dict
        sid -> output of :func:`analyse_subject`.
    path : str
        Output PNG.
    """
    sids = list(res)
    x = np.arange(len(sids))
    fig, ax = plt.subplots(figsize=(max(6.0, 0.9 * len(sids) + 2), 4.5))
    for i, s in enumerate(sids):
        r = res[s]
        if r["null_ci"] is not None:
            m, (lo, hi) = r["null_median"], r["null_ci"]
            ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color="#999999", capsize=5, lw=2, zorder=1)
        o = r["rho_frames_away_from_filter1"]
        if o is None:
            ax.text(i, 0.01, "n.d.", ha="center", fontsize=8)
        else:
            ax.plot(i, o, "o", color="#3b6ea5", zorder=3)
        if r["rho_blocks"] is not None:
            ax.plot(i + 0.2, r["rho_blocks"], "D", color="#d98324", ms=5, zorder=3)
    ax.plot([], [], "o", color="#3b6ea5", label="rho sui frame da 50 ms")
    ax.plot([], [], "D", color="#d98324", label="rho sui blocchi da 5 s")
    ax.errorbar([], [], yerr=[[], []], color="#999999", lw=2, label="nullo (shift circolare), IC 95%")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sids, rotation=45, ha="right")
    ax.set_ylabel("rho di Spearman\n(1 - peso filtro 1 vs potenza alfa)")
    ax.margins(y=0.2)
    ax.legend(fontsize=8, loc="best")
    ax.set_title("Il selettore si sposta dal filtro 1 quando l'alfa è forte? (analisi a posteriori)\n"
                 "rho > 0: il selettore lascia il filtro 1 quando l'alfa sale (rho sui blocchi: solo descrittivo)", fontsize=10)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--eval-windows", default="../dati/cw5_sync/eval_windows.json")
    p.add_argument("--chanlocs-from", default="../dati/WP2/P010_raw.mat")
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    device = torch.device("cpu")
    model, _ = load_model(a.checkpoint, device)
    W = model.filters.detach().cpu().numpy()
    K, C = W.shape[0], W.shape[1]
    x_loc, y_loc, _ = load_chanlocs(a.chanlocs_from)
    assert len(y_loc) == C, f"chanlocs {len(y_loc)} != model channels {C}"
    post = posterior_channels(x_loc, y_loc)
    with open(a.eval_windows) as f:
        sids = list(json.load(f)["val"])

    Cx, res = np.zeros((C, C)), {}
    rng = np.random.default_rng(0)
    for sid in sids:                                   # one subject at a time (memory)
        rec = load_recording(a.data_dir, sid)
        eeg, T = rec["eeg"], rec["T"]
        start = int(0.7 * T)
        seg = np.asarray(eeg[:, start:T], dtype=np.float64)
        seg -= seg.mean(1, keepdims=True)
        Cx += seg @ seg.T / seg.shape[1]
        del seg
        if K > 1:
            g = segment_weights(model, eeg, start, device)
            gf = frame_series(g, start)
            af = frame_series(alpha_power(eeg, start, post), start)
            res[sid] = analyse_subject(gf, af, rng)
            print(sid, res[sid])
            del g
    Cx /= len(sids)

    js = [int(np.argmax(np.abs(W[k]).sum(0))) for k in range(K)]
    plot_filter_maps(W, activation_patterns(Cx, W, js), x_loc, y_loc,
                     os.path.join(a.output_dir, "mappe_filtri.png"))
    if K == 1:
        res = {"skipped": "K=1"}
    else:
        plot_selector_vs_alpha(res, os.path.join(a.output_dir, "selettore_vs_alfa.png"))
    with open(os.path.join(a.output_dir, "selector_vs_alpha.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
