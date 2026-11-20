"""Didactic figure (Italian): why autocorrelation (equivalently the power spectrum) cannot see
WHERE the R-peaks fall, while correlation can. Synthetic ECG-like signals.

Usage: python3 scripts/make_autocorr_figure.py
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FS = 500


def ecg_like(t, beats):
    x = np.zeros_like(t)
    for b in beats:
        x += 1.0 * np.exp(-((t - b) / 0.012) ** 2) - 0.25 * np.exp(-((t - b - 0.03) / 0.015) ** 2)
        x += 0.25 * np.exp(-((t - b - 0.28) / 0.05) ** 2) + 0.1 * np.exp(-((t - b + 0.16) / 0.03) ** 2)
    return x


def acf(x, maxlag):
    x = x - x.mean()
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) - 1 + maxlag]
    return r / r[0]


def main():
    t = np.arange(0, 5, 1 / FS)
    rr = 0.8
    beats = np.arange(0.4, 5, rr)
    true = ecg_like(t, beats)
    good = ecg_like(t, beats + 0.006)
    bad = ecg_like(t, beats + rr / 2)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.4), gridspec_kw={"width_ratios": [2.2, 1]})
    fig.subplots_adjust(hspace=0.55, wspace=0.18)
    for row, (est, name, col) in enumerate(((good, "stima A: battiti al posto giusto", "#009E73"),
                                            (bad, "stima B: battiti spostati di mezzo battito", "#D55E00"))):
        ax = axes[row, 0]
        ax.plot(t, true + 1.6, color="black", lw=0.9, label="ECG vero")
        ax.plot(t, est, color=col, lw=0.9, label=name)
        for b in beats:
            ax.axvline(b, color="black", lw=0.4, alpha=0.3)
        r = np.corrcoef(true, est)[0, 1]
        err = 6 if row == 0 else rr / 2 * 1000
        ax.set_yticks([]); ax.set_xlabel("tempo (s)")
        ax.set_title(f"{name}\ncorrelazione con l'ECG vero = {r:+.2f}   ·   errore sul picco R ≈ {err:.0f} ms",
                     loc="left", fontsize=9.5, fontweight="bold", color=col)
        bx = axes[row, 1]
        lags = np.arange(int(1.6 * FS)) / FS
        bx.plot(lags, acf(true, len(lags)), color="black", lw=1.4, label="ECG vero")
        bx.plot(lags, acf(est, len(lags)), color=col, lw=1.0, ls="--", label=name.split(":")[0])
        bx.set_xlabel("ritardo (s)"); bx.set_ylabel("autocorrelazione")
        bx.legend(frameon=False, fontsize=7.5)
        bx.set_title("autocorrelazione: IDENTICA\nall'ECG vero in entrambi i casi", loc="left", fontsize=9.5,
                     fontweight="bold")
    fig.suptitle("L'autocorrelazione (e lo spettro) dice OGNI QUANTO battono i picchi, non DOVE cadono → da sola non "
                 "può ridurre l'errore sul picco R;\nla correlazione invece distingue A (+0.88) da B (≈ 0). "
                 "Per questo: errore principale = 1 − correlazione, spettro solo come aiuto sul ritmo.",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold", y=1.04)
    out = os.path.join(ROOT, "docs/figures_nl_decoder/autocorrelazione_vs_correlazione.png")
    fig.savefig(out, dpi=230, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
