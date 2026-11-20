"""Brainstorming figure (Italian): three architectures for the non-linear shared decoder.

1 mixture of linear filters with a learned, context-dependent selector (recommended)
2 convolutional network (EEGNet-like)
3 transformer across channels and time

Bottom: toy illustration of option 1 — the selector weights shift when alpha is strong.

Usage: python3 scripts/make_nl_decoder_q2_figure.py
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_EEG, C_DEC, C_SEL, C_OUT, C_OK, C_BAD, C_MID = "#0072B2", "#CC79A7", "#E69F00", "#009E73", "#009E73", "#D55E00", "#999999"


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, alpha=0.14, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="none", ec=color, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color="#444444"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))


def main():
    fig = plt.figure(figsize=(14, 10.5))
    ax = fig.add_axes([0, 0.36, 1, 0.64]); ax.set_xlim(0, 14); ax.set_ylim(0, 9); ax.axis("off")

    # Option 1
    y0 = 6.2
    ax.text(0.15, 8.6, "1 · Miscela di filtri lineari + selettore che guarda il contesto  (consigliato)", fontsize=11.5,
            fontweight="bold", color=C_OK)
    box(ax, 0.15, y0 + 0.5, 1.7, 1.0, "EEG grezzo\n128 canali", C_EEG)
    for i in range(4):
        box(ax, 2.6, y0 + 1.55 - i * 0.62, 2.2, 0.5, f"filtro lineare {i + 1}" + ("  (= decoder\nunico di oggi)" if i == 0 else ""),
            C_DEC, fs=7.5)
        arrow(ax, 1.85, y0 + 1.0, 2.6, y0 + 1.8 - i * 0.62)
        arrow(ax, 4.8, y0 + 1.8 - i * 0.62, 6.0, y0 + 1.0)
    box(ax, 2.6, y0 - 1.45, 2.2, 0.75, "selettore (piccola rete)\nguarda l'EEG vicino:\nquanta alfa, quanto rumore…", C_SEL, fs=7.5)
    arrow(ax, 1.85, y0 + 0.7, 2.6, y0 - 1.05)
    box(ax, 6.0, y0 + 0.5, 1.6, 1.0, "somma pesata\nistante per istante", C_SEL, fs=8)
    arrow(ax, 4.8, y0 - 1.05, 6.6, y0 + 0.5, C_SEL)
    ax.text(5.75, y0 - 0.75, "pesi dei filtri", fontsize=7.5, color=C_SEL)
    box(ax, 8.2, y0 + 0.5, 1.3, 1.0, "stima ŷ", C_OUT)
    arrow(ax, 7.6, y0 + 1.0, 8.2, y0 + 1.0)
    ax.text(9.9, y0 + 1.75, "✓ parte dal decoder lineare che già funziona (0.292):\n   il resto è un miglioramento, non un salto nel buio",
            fontsize=8.3, color=C_OK, va="top")
    ax.text(9.9, y0 + 0.85, "✓ pochi parametri (~30 mila) → poco rischio con 45 soggetti", fontsize=8.3, color=C_OK, va="top")
    ax.text(9.9, y0 + 0.35, "✓ interpretabile: ogni filtro è una mappa sullo scalpo,\n   e si vede quando il selettore cambia filtro",
            fontsize=8.3, color=C_OK, va="top")
    ax.text(9.9, y0 - 0.55, "✗ meno flessibile di una rete grande", fontsize=8.3, color=C_BAD, va="top")

    # Option 2
    y = 2.6
    ax.text(0.15, y + 1.35, "2 · Rete convoluzionale (tipo EEGNet)", fontsize=11.5, fontweight="bold", color="#555555")
    box(ax, 0.15, y, 1.7, 0.9, "EEG grezzo\n128 canali", C_EEG)
    box(ax, 2.6, y, 2.2, 0.9, "filtri nel tempo\n(per canale)", C_DEC, fs=8)
    box(ax, 5.3, y, 2.0, 0.9, "mescola i canali\n+ non linearità", C_DEC, fs=8)
    box(ax, 7.8, y, 1.4, 0.9, "stima ŷ", C_OUT)
    for x0, x1 in ((1.85, 2.6), (4.8, 5.3), (7.3, 7.8)):
        arrow(ax, x0, y + 0.45, x1, y + 0.45)
    ax.text(9.9, y + 0.85, "✓ generica, impara tutto da zero", fontsize=8.3, color=C_OK, va="top")
    ax.text(9.9, y + 0.4, "✗ ~100–500 mila parametri: rischio di imparare i\n   45 soggetti a memoria; parte da zero, non dal lineare",
            fontsize=8.3, color=C_BAD, va="top")

    # Option 3
    y = 0.4
    ax.text(0.15, y + 1.35, "3 · Transformer su canali e tempo", fontsize=11.5, fontweight="bold", color="#555555")
    box(ax, 0.15, y, 1.7, 0.9, "EEG grezzo\n128 canali", C_EEG)
    box(ax, 2.6, y, 4.7, 0.9, "attenzione tra canali e tra istanti\n(come la testa spaziale del SubjectEncoder)", C_DEC, fs=8)
    box(ax, 7.8, y, 1.4, 0.9, "stima ŷ", C_OUT)
    arrow(ax, 1.85, y + 0.45, 2.6, y + 0.45); arrow(ax, 7.3, y + 0.45, 7.8, y + 0.45)
    ax.text(9.9, y + 0.85, "✓ massima flessibilità", fontsize=8.3, color=C_OK, va="top")
    ax.text(9.9, y + 0.4, "✗ milioni di parametri, troppo per 45 soggetti;\n   in CW-5 una testa simile faticava a imparare",
            fontsize=8.3, color=C_BAD, va="top")

    # Toy illustration of option 1
    rng = np.random.default_rng(0)
    t = np.arange(0, 6, 0.002)
    alpha_env = np.where((t > 2.0) & (t < 4.0), 1.0, 0.15)
    alpha = alpha_env * np.sin(2 * np.pi * 10 * t)
    w1 = 1 / (1 + np.exp(6 * (alpha_env - 0.55)))
    w2 = 1 - w1
    bx = fig.add_axes([0.07, 0.06, 0.86, 0.24])
    bx.plot(t, alpha * 0.8 + 2.3, color=C_MID, lw=0.6)
    bx.text(-0.05, 2.3, "alfa\nnell'EEG", ha="right", va="center", fontsize=8.5)
    bx.fill_between(t, 0, w1, color=C_DEC, alpha=0.55, lw=0)
    bx.fill_between(t, w1, 1, color=C_SEL, alpha=0.45, lw=0)
    bx.text(-0.05, 0.5, "peso dei\nfiltri", ha="right", va="center", fontsize=8.5)
    bx.text(1.0, 0.5, "filtro 1\n(decoder di oggi)", ha="center", va="center", fontsize=8)
    bx.text(3.0, 0.5, "filtro 2\n(meno sensibile all'alfa)", ha="center", va="center", fontsize=8)
    bx.text(5.0, 0.5, "filtro 1", ha="center", va="center", fontsize=8)
    bx.set_xlim(-0.6, 6); bx.set_ylim(-0.1, 3.3); bx.set_yticks([])
    for sp in ("top", "right", "left"):
        bx.spines[sp].set_visible(False)
    bx.set_xlabel("tempo (s)")
    bx.set_title("Esempio (illustrativo) dell'opzione 1: quando l'alfa diventa forte, il selettore sposta il peso su un altro filtro "
                 "— lo IMPARA dai dati, nessuna regola manuale", fontsize=9.5, loc="left", fontweight="bold")

    out = os.path.join(ROOT, "docs/figures_nl_decoder/q2_architetture.png")
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
