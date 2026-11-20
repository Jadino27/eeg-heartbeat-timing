"""Brainstorming figure (Italian): where does the non-linear decoder sit? Modular vs end-to-end.

Usage: python3 scripts/make_nl_decoder_q1_figure.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_EEG, C_DEC, C_GEN, C_ECG, C_OK, C_BAD = "#0072B2", "#CC79A7", "#009E73", "#000000", "#009E73", "#D55E00"


def box(ax, x, y, w, h, text, color, fs=9, bold=False, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, alpha=0.13, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="none", ec=color,
                                lw=1.6, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color="#444444"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))


def main():
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 7.4); ax.axis("off")
    bw, bh = 2.3, 1.0

    y = 5.2
    ax.text(0.1, y + 1.45, "A · Modulare (consigliato per iniziare)", fontsize=12, fontweight="bold", color=C_OK)
    box(ax, 0.1, y, bw, bh, "EEG grezzo\n128 canali\n(alfa compresa)", C_EEG)
    box(ax, 3.3, y, bw + 0.3, bh, "DECODER NON LINEARE\nunico per tutti\n(nuovo)", C_DEC, bold=True)
    box(ax, 6.6, y, bw, bh, "stima ŷ\n(1 canale, come oggi)", C_DEC)
    box(ax, 9.6, y, bw, bh, "Generatore\nCW-4b-sync\n(già addestrato)", C_GEN)
    for x0, x1 in ((2.4, 3.3), (5.9, 6.6), (8.9, 9.6)):
        arrow(ax, x0, y + bh / 2, x1, y + bh / 2)
    ax.text(4.7, y - 0.3, "addestrato da solo: ŷ deve somigliare all'ECG", ha="center", fontsize=8.5, color="#555555")
    ax.text(0.1, y - 0.85, "✓ si confronta 1:1 con il decoder lineare (stessa misura, 0.292)   ✓ si riusa il generatore che funziona   "
                           "✓ se fallisce, sappiamo dove", fontsize=8.8, color=C_OK)

    y = 1.6
    ax.text(0.1, y + 1.45, "B · Tutto insieme (end-to-end)", fontsize=12, fontweight="bold", color="#555555")
    box(ax, 0.1, y, bw, bh, "EEG grezzo\n128 canali", C_EEG)
    box(ax, 3.3, y - 0.1, 8.6, bh + 0.2, "", C_DEC, dashed=True)
    box(ax, 3.6, y, bw + 0.3, bh, "decoder\nnon lineare", C_DEC)
    box(ax, 7.0, y, bw + 0.2, bh, "generatore\n(riaddestrato)", C_GEN)
    box(ax, 10.2, y, 1.5, bh, "ECG", C_ECG)
    for x0, x1 in ((2.4, 3.6), (6.2, 7.0), (9.5, 10.2)):
        arrow(ax, x0, y + bh / 2, x1, y + bh / 2)
    ax.text(7.6, y + bh + 0.2, "un unico modello, addestrato insieme sulla perdita della diffusione", ha="center", fontsize=8.5, color="#555555")
    ax.text(0.1, y - 0.85, "✓ potenzialmente il più potente   ✗ addestramento lungo e instabile (già visto in CW-1/CW-2: il generatore "
                           "tende a ignorare l'EEG)   ✗ difficile capire cosa non va", fontsize=8.8, color=C_BAD)
    ax.text(0.1, 0.1, "Si può passare da A a B dopo: il decoder di A diventa il punto di partenza di B.", fontsize=9, style="italic")

    out = os.path.join(ROOT, "docs/figures_nl_decoder/q1_modulare_vs_end2end.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
