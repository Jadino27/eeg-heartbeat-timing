"""Design figure (Italian), section 1: detailed architecture of the mixture-of-linear-filters decoder.

Usage: python3 scripts/make_nl_decoder_s1_figure.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_EEG, C_DEC, C_SEL, C_OUT = "#0072B2", "#CC79A7", "#E69F00", "#009E73"


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, alpha=0.14, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="none", ec=color, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color="#444444"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))


def main():
    fig, ax = plt.subplots(figsize=(14, 8.2))
    ax.set_xlim(0, 14); ax.set_ylim(0, 8.4); ax.axis("off")
    ax.text(0.1, 8.1, "Sezione 1 · Architettura: miscela di 4 filtri lineari + selettore", fontsize=12.5, fontweight="bold")

    box(ax, 0.1, 4.2, 1.8, 1.4, "EEG grezzo\n128 canali\nfinestra di 5 s\n(+ 100 ms di bordo)", C_EEG, fs=8)

    # filters
    ax.text(2.6, 7.35, "RAMO DEI FILTRI  (cosa estrarre)", fontsize=9.5, fontweight="bold", color=C_DEC)
    names = ["filtro 1", "filtro 2", "filtro 3", "filtro 4"]
    for i, n in enumerate(names):
        y = 6.6 - i * 0.6
        box(ax, 2.6, y, 2.9, 0.48, f"{n}: 128 canali × 51 ritardi (±100 ms)", C_DEC, fs=7.4)
        arrow(ax, 1.9, 4.9, 2.6, y + 0.24)
        box(ax, 5.9, y, 0.9, 0.48, f"z{i + 1}(t)", C_DEC, fs=8)
        arrow(ax, 5.5, y + 0.24, 5.9, y + 0.24)
        arrow(ax, 6.8, y + 0.24, 8.0, 4.45)
    ax.text(2.6, 4.25, "partenza: filtro 1 = decoder unico di oggi;\nfiltri 2–4 = le direzioni in cui i decoder dei\n45 soggetti differiscono di più (PCA)",
            fontsize=7.8, color="#555555", va="top")

    # selector
    ax.text(2.6, 2.75, "RAMO DEL SELETTORE  (quanto fidarsi di ciascun filtro, istante per istante)", fontsize=9.5,
            fontweight="bold", color=C_SEL)
    sel = [("riduce i 128 canali\na 16 (imparato)", 2.6), ("filtri nel tempo\n(~1 s di contesto)", 4.45),
           ("4 punteggi ogni 50 ms\n→ softmax = 4 pesi", 6.3)]
    for text, x in sel:
        box(ax, x, 1.4, 1.6, 0.95, text, C_SEL, fs=7.6)
    arrow(ax, 1.9, 4.5, 2.6, 1.9)
    arrow(ax, 4.2, 1.87, 4.45, 1.87); arrow(ax, 6.05, 1.87, 6.3, 1.87)
    arrow(ax, 7.9, 1.87, 8.6, 3.9, C_SEL)
    ax.text(2.6, 1.15, "~5 mila parametri · legge l'EEG grezzo (alfa compresa) e impara da solo cosa conta", fontsize=7.8,
            color="#555555", va="top")

    # combination
    box(ax, 8.0, 3.9, 2.4, 1.1, "ŷ(t) = Σ peso_k(t) · z_k(t)\nsomma pesata", C_SEL, fs=8.5, bold=True)
    box(ax, 11.0, 3.9, 1.7, 1.1, "stima ŷ\n(1 canale)", C_OUT, fs=9)
    arrow(ax, 10.4, 4.45, 11.0, 4.45)
    box(ax, 11.0, 2.2, 1.7, 1.0, "generatore\nCW-4b-sync\n(invariato)", C_OUT, fs=8)
    arrow(ax, 11.85, 3.9, 11.85, 3.2)

    ax.text(8.0, 7.6, "Perché così", fontsize=9.5, fontweight="bold")
    notes = ["• con un solo filtro e pesi costanti è ESATTAMENTE il decoder lineare di oggi:",
             "   il modello può solo migliorarlo, e lo confrontiamo con questo caso",
             "• totale ~31 mila parametri (4 × 6 528 + ~5 mila) per 45 soggetti",
             "• unico per tutti i soggetti, solo EEG, nessuna taratura",
             "• leggibile: i 4 filtri sono mappe sullo scalpo; i pesi nel tempo",
             "   mostrano quando il modello cambia strategia (es. alfa forte)"]
    for i, n in enumerate(notes):
        ax.text(8.0, 7.3 - i * 0.28, n, fontsize=8, va="top")

    out = os.path.join(ROOT, "docs/figures_nl_decoder/s1_architettura.png")
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
