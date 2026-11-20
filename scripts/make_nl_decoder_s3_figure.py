"""Design figure (Italian), section 3: evaluation stages and pre-registered success criteria.

Usage: python3 scripts/make_nl_decoder_s3_figure.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C1, C2, C3, CG, CB = "#CC79A7", "#0072B2", "#009E73", "#E69F00", "#D55E00"


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, alpha=0.13, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="none", ec=color, lw=1.6))
    tx = x + w / 2 if ha == "center" else x + 0.15
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color="#444444", text=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
    if text:
        ax.text((x0 + x1) / 2 + 0.1, (y0 + y1) / 2, text, fontsize=8, color=color, va="center")


def main():
    fig, ax = plt.subplots(figsize=(14, 9.4))
    ax.set_xlim(0, 14); ax.set_ylim(0, 9.6); ax.axis("off")
    ax.text(0.1, 9.3, "Sezione 3 · Come valutiamo — tre passi, ognuno con un cancello deciso PRIMA di vedere i risultati",
            fontsize=12.5, fontweight="bold")

    box(ax, 0.1, 6.3, 4.3, 2.5, "", C1)
    ax.text(0.3, 8.55, "PASSO 1 · qualità della stima ŷ", fontsize=10.5, fontweight="bold", color=C1)
    ax.text(0.3, 8.15, "12 soggetti di validazione, ultimo 30%,\nstesse finestre di tutti i confronti", fontsize=8.3, va="top")
    ax.text(0.3, 7.35, "misura: correlazione ŷ–ECG\nriferimenti: decoder lineare 0.292 ·\noracle con ECG 0.360", fontsize=8.3,
            va="top", color="#333333")
    box(ax, 4.9, 6.3, 4.6, 2.5, "", CG)
    ax.text(5.1, 8.55, "CANCELLO 1 — si va avanti se TUTTE vere:", fontsize=9.5, fontweight="bold", color="#9A6A00")
    crit1 = ["① media ≥ 0.32 (lineare: 0.292)",
             "② migliore del lineare in ≥ 8 soggetti su 12",
             "③ soggetti con stima ≥ 0.30: da 5 a ≥ 7",
             "   (la soglia oltre cui il generatore funziona)",
             "④ nessuno dei 5 soggetti che già funzionano",
             "   perde più di 0.05"]
    for i, c in enumerate(crit1):
        ax.text(5.1, 8.1 - i * 0.3, c, fontsize=8.3, va="top")
    arrow(ax, 4.4, 7.55, 4.9, 7.55)

    box(ax, 0.1, 3.3, 4.3, 2.5, "", C2)
    ax.text(0.3, 5.55, "PASSO 2 · errore sul picco R", fontsize=10.5, fontweight="bold", color=C2)
    ax.text(0.3, 5.15, "stessi 12 soggetti; ŷ → generatore\nCW-4b-sync (invariato)\nguida (CFG) scelta con la regola fissa:",
            fontsize=8.3, va="top")
    ax.text(0.3, 4.2, "mediana delle mediane più bassa,\nin caso di parità la guida più bassa", fontsize=8.3, va="top", color="#333333")
    box(ax, 4.9, 3.3, 4.6, 2.5, "", CG)
    ax.text(5.1, 5.55, "CANCELLO 2 — si va al test se:", fontsize=9.5, fontweight="bold", color="#9A6A00")
    crit2 = ["① più soggetti al limite della misura (≤ 15 ms)",
             "   del decoder lineare (oggi 5 su 12)",
             "② mediana delle mediane < 80 ms",
             "   (decoder lineare, guida 2: 80 ms)"]
    for i, c in enumerate(crit2):
        ax.text(5.1, 5.1 - i * 0.3, c, fontsize=8.3, va="top")
    arrow(ax, 2.25, 6.3, 2.25, 5.8, C3, " sì")
    arrow(ax, 4.4, 4.55, 4.9, 4.55)

    box(ax, 0.1, 0.3, 9.4, 2.5, "", C3)
    ax.text(0.3, 2.55, "PASSO 3 · TEST, una sola volta, tutte le varianti insieme", fontsize=10.5, fontweight="bold", color=C3)
    rows = ["• oracle con taratura ECG (CW-4b-sync)               → il limite superiore",
            "• decoder lineare unico, solo EEG                     → il riferimento semplice",
            "• decoder non lineare, solo EEG (questo progetto)  → se ha passato i cancelli",
            "ognuna con la sua guida già scelta sulla validazione · per soggetto + aggregati\n"
            "nessuna scelta dopo aver visto il test"]
    for i, r in enumerate(rows):
        ax.text(0.3, 2.1 - i * 0.4, r, fontsize=8.6, va="top", style="italic" if i == 3 else "normal")
    arrow(ax, 2.25, 3.3, 2.25, 2.8, C3, " sì")

    box(ax, 10.0, 0.3, 3.9, 8.5, "", "#777777")
    ax.text(10.2, 8.55, "In ogni caso (anche se un cancello\nnon passa): cosa ha imparato?", fontsize=9.8,
            fontweight="bold", va="top")
    side = ["• mappe sullo scalpo dei K filtri",
            "• peso del selettore nel tempo,",
            "  confrontato A POSTERIORI con la",
            "  potenza dell'alfa: il modello ha",
            "  imparato da solo a evitarla?",
            "  (solo analisi, mai usato nel modello)",
            "",
            "• K = 1 contro K scelto: quanto vale",
            "  la parte «adattiva»",
            "",
            "• correlazione contro",
            "  correlazione + spettro (ritmo)",
            "",
            "• se un cancello non passa: si",
            "  documenta il NO-GO e il perché,",
            "  come per tutti gli esperimenti"]
    for i, s in enumerate(side):
        ax.text(10.2, 7.6 - i * 0.43, s, fontsize=8.3, va="top")

    out = os.path.join(ROOT, "docs/figures_nl_decoder/s3_valutazione.png")
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
