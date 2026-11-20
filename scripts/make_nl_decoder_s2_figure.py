"""Design figure (Italian), section 2: how the mixture decoder is trained.

Top: which part of which recording is used for what (train / model selection / evaluation / closed).
Bottom-left: one training step. Bottom-right: choice of K by 5-fold CV across training subjects.

Usage: python3 scripts/make_nl_decoder_s2_figure.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_TR, C_SEL, C_EVAL, C_CLOSED, C_CTX = "#0072B2", "#E69F00", "#009E73", "#999999", "#56B4E9"
C_DEC, C_ECG = "#CC79A7", "#000000"


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, alpha=0.14, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="none", ec=color, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color="#444444"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))


def seg(ax, x0, x1, y, color, text="", hatch=None, alpha=0.55):
    ax.add_patch(Rectangle((x0, y), x1 - x0, 0.42, fc=color, alpha=alpha, ec="white", lw=1.2, hatch=hatch))
    if text:
        ax.text((x0 + x1) / 2, y + 0.21, text, ha="center", va="center", fontsize=7.8, color="black")


def main():
    fig = plt.figure(figsize=(14, 9.6))
    ax = fig.add_axes([0, 0.52, 1, 0.48]); ax.set_xlim(0, 14); ax.set_ylim(0, 4.6); ax.axis("off")
    ax.text(0.1, 4.3, "Sezione 2 · Come si addestra — quale parte di quale registrazione serve a cosa", fontsize=12.5,
            fontweight="bold")
    X0, X1 = 3.2, 12.2
    sx = lambda f: X0 + f * (X1 - X0)
    ax.text(sx(0), 3.7, "inizio registrazione", fontsize=7.5, ha="left", color="#555555")
    ax.text(sx(0.7), 3.7, "70%", fontsize=8, ha="center", color="#555555")
    ax.text(sx(1.0), 3.7, "fine", fontsize=7.5, ha="right", color="#555555")
    rows = [("45 soggetti di TRAINING", [(0, 0.7, C_TR, "addestramento del decoder (finestre di 5 s a caso)"),
                                         (0.7, 1.0, C_EVAL, "valutazione secondaria\n(mai usata per allenare)")]),
            ("12 soggetti di VALIDAZIONE\n(mai visti)", [(0, 0.12, C_CTX, "60 s"),
                                                       (0.12, 0.7, C_SEL, "scelta del modello: quando fermarsi (finestre fisse)"),
                                                       (0.7, 1.0, C_EVAL, "VALUTAZIONE principale\n(stesse finestre di sempre)")]),
            ("12 soggetti di TEST\n(mai visti)", [(0, 1.0, C_CLOSED, "CHIUSO — si apre una sola volta, alla fine, per tutte le varianti")])]
    for i, (name, parts) in enumerate(rows):
        y = 2.9 - i * 0.95
        ax.text(X0 - 0.15, y + 0.21, name, ha="right", va="center", fontsize=9, fontweight="bold")
        for a, b, c, t in parts:
            seg(ax, sx(a), sx(b), y, c, t, alpha=0.35 if c == C_CLOSED else 0.55)
    ax.text(sx(0.06), 1.62, "contesto per la scala di ŷ (solo EEG)", fontsize=7, ha="left", va="top", color="#2a6f97")
    ax.text(0.1, 0.25, "Regola: nessun dato dell'ultimo 30% della validazione e nessun dato del test entra mai nell'addestramento "
                       "o nelle scelte (K, quando fermarsi, iperparametri).", fontsize=8.8, style="italic")

    bx = fig.add_axes([0, 0.02, 0.6, 0.47]); bx.set_xlim(0, 8.6); bx.set_ylim(0, 4.6); bx.axis("off")
    bx.text(0.1, 4.3, "Un passo di addestramento", fontsize=11, fontweight="bold")
    box(bx, 0.1, 2.4, 1.6, 1.1, "finestra di 5 s\nEEG 128 canali\n(soggetto di\ntraining, primo 70%)", C_TR, fs=7.5)
    box(bx, 2.3, 2.4, 1.8, 1.1, "decoder\n(K filtri +\nselettore)", C_DEC, fs=8.5, bold=True)
    box(bx, 4.7, 2.4, 1.3, 1.1, "ŷ", C_DEC, fs=11)
    box(bx, 4.7, 0.9, 1.3, 1.0, "ECG vero\n(stessa finestra)", C_ECG, fs=7.5)
    box(bx, 6.6, 1.7, 1.9, 1.1, "errore =\n1 − correlazione(ŷ, ECG)", "#D55E00", fs=8)
    arrow(bx, 1.7, 2.95, 2.3, 2.95); arrow(bx, 4.1, 2.95, 4.7, 2.95)
    arrow(bx, 6.0, 2.95, 6.6, 2.4); arrow(bx, 6.0, 1.4, 6.6, 2.0)
    bx.annotate("", xy=(3.2, 2.4), xytext=(7.55, 1.7), arrowprops=dict(arrowstyle="-|>", color="#D55E00", lw=1.0,
                                                                         connectionstyle="arc3,rad=-0.45", ls="--"))
    bx.text(4.6, 0.25, "aggiorna i pesi", fontsize=8, color="#D55E00")
    notes = ["• stessa misura usata per valutare (correlazione): non conta la scala, la scala di ŷ si fissa dopo",
             "• si parte ESATTAMENTE dal decoder lineare (selettore che dà tutto il peso al filtro 1)",
             "• i filtri non possono allontanarsi troppo dal punto di partenza (penalità L2 verso l'inizio):",
             "   con 45 soggetti evita di imparare a memoria"]
    for i, n in enumerate(notes):
        bx.text(0.1, -0.15 - i * 0.28, n, fontsize=7.8, va="top")

    cx = fig.add_axes([0.62, 0.02, 0.38, 0.47]); cx.set_xlim(0, 5.6); cx.set_ylim(0, 4.6); cx.axis("off")
    cx.text(0.05, 4.3, "Scelta di K (1, 2, 4, 8): validazione\nincrociata tra i soggetti di training", fontsize=11,
            fontweight="bold", va="top")
    gw = 0.62
    for r in range(5):
        y = 3.0 - r * 0.5
        for g in range(5):
            held = g == r
            cx.add_patch(Rectangle((0.1 + g * (gw + 0.06), y), gw, 0.38, fc=C_EVAL if held else C_TR,
                                   alpha=0.6 if held else 0.35, ec="white"))
            cx.text(0.1 + g * (gw + 0.06) + gw / 2, y + 0.19, f"G{g + 1}", ha="center", va="center", fontsize=7)
        cx.text(3.65, y + 0.19, f"allena su 4 gruppi,\nmisura su G{r + 1}", fontsize=7, va="center")
    cx.text(0.1, 0.2, "per ogni K: media sui 5 gruppi esclusi → vince il K migliore.\n"
                      "K = 1 è il controllo: se il selettore non aiuta, si vede qui.\n"
                      "Poi il K scelto si riallena su tutti i 45 soggetti.", fontsize=7.8, va="bottom")

    out = os.path.join(ROOT, "docs/figures_nl_decoder/s2_addestramento.png")
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
