"""Explanatory schema (Italian): oracle CW-4b-sync vs EEG-only stage 2, the two gaps,
and the cross-fitting proposal (option A).

Usage: python3 scripts/make_cw5_stage2_schema.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_EEG, C_ECG, C_GEN, C_CAL, C_ENC, C_BAD, C_OK = "#0072B2", "#000000", "#009E73", "#E69F00", "#CC79A7", "#D55E00", "#009E73"


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False, alpha=0.13, lw=1.6, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=color, alpha=alpha, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="none", ec=color, lw=lw, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color="#444444"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))


def badge(ax, x, y, n, color):
    ax.add_patch(plt.Circle((x, y), 0.17, color=color, zorder=5))
    ax.text(x, y, str(n), ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=6)


def main():
    fig, ax = plt.subplots(figsize=(13, 9.6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 9.8); ax.axis("off")
    bw, bh = 2.0, 0.9

    # Row 1 — oracle
    y = 8.0
    ax.text(0.1, y + 1.25, "1 · Oggi, CW-4b-sync — taratura CON ECG", fontsize=11, fontweight="bold")
    box(ax, 0.1, y, bw, bh, "EEG grezzo\n128 canali", C_EEG)
    box(ax, 2.8, y, bw + 0.3, bh, "taratura del soggetto\ncon il suo ECG\n(filtro + kernel)", C_CAL, fs=8)
    box(ax, 5.8, y, bw, bh, "stima ŷ «oracle»\ncorr. con ECG 0.36", C_CAL, fs=8.5)
    box(ax, 8.5, y, bw, bh, "Generatore\n(diffusione)", C_GEN, bold=True)
    box(ax, 11.2, y, 1.6, bh, "ECG", C_ECG, alpha=0.06)
    for x0, x1 in ((2.1, 2.8), (5.1, 5.8), (7.8, 8.5), (10.5, 11.2)):
        arrow(ax, x0, y + bh / 2, x1, y + bh / 2)
    ax.text(12.0, y - 0.3, "14 ms ✓", ha="center", fontsize=10.5, color=C_OK, fontweight="bold")
    ax.text(9.5, y - 0.3, "addestrato su ŷ oracle", ha="center", fontsize=7.5, color="#555555")

    # Row 2 — EEG only, stage 2
    y = 5.0
    ax.text(0.1, y + 1.25, "2 · Stadio 2 appena fatto — SOLO EEG", fontsize=11, fontweight="bold")
    box(ax, 0.1, y, bw, bh, "EEG grezzo\n(primi 60 s + finestra)", C_EEG, fs=8)
    box(ax, 2.8, y, bw + 0.3, bh, "SubjectEncoder\n(rete, solo EEG)\nstima filtro + kernel", C_ENC, fs=8)
    box(ax, 5.8, y, bw, bh, "stima ŷ «encoder»\ncorr. con ECG 0.18\n(più debole, più rumorosa)", C_ENC, fs=7.8)
    box(ax, 8.5, y, bw, bh, "stesso Generatore\n(addestrato SOLO\nsu ŷ oracle)", C_GEN, fs=8)
    box(ax, 11.2, y, 1.6, bh, "ECG", C_ECG, alpha=0.06)
    for x0, x1 in ((2.1, 2.8), (5.1, 5.8), (7.8, 8.5), (10.5, 11.2)):
        arrow(ax, x0, y + bh / 2, x1, y + bh / 2)
    ax.text(12.0, y - 0.3, "158 ms ✗\n(caso: 193)", ha="center", va="top", fontsize=10, color=C_BAD, fontweight="bold")
    badge(ax, 6.8, y + bh + 0.15, 1, C_BAD)
    badge(ax, 9.5, y + bh + 0.15, 2, C_BAD)
    ax.text(0.1, y - 0.55, "①  la stima dell'encoder è più debole di quella oracle (0.18 contro 0.36): funziona solo dove è forte (P023: 8 ms, P046: 67 ms)",
            fontsize=8.5, color=C_BAD)
    ax.text(0.1, y - 0.9, "②  il generatore non ha MAI visto una stima «stile encoder» in addestramento: riceve in uso un segnale diverso da quello che conosce",
            fontsize=8.5, color=C_BAD)

    # Row 3 — option A, cross-fitting
    y = 1.3
    ax.text(0.1, 3.55, "3 · Proposta A — cross-fitting: il generatore impara proprio dalla stima dell'encoder (risolve ②)",
            fontsize=11, fontweight="bold")
    ax.text(0.1, 3.15, "i 45 soggetti di training divisi in 5 gruppi; per ogni gruppo un encoder allenato sugli ALTRI 4 produce la sua stima",
            fontsize=8.5, color="#333333")
    gw, gh, gx0 = 0.48, 0.42, 0.25
    for row in range(5):
        yy = 2.55 - row * 0.5
        for g in range(5):
            held = g == row
            box(ax, gx0 + g * (gw + 0.08), yy, gw, gh, f"G{g + 1}", C_ENC if held else "#999999", fs=7,
                alpha=0.35 if held else 0.08, lw=1.2)
        ax.text(gx0 + 5 * (gw + 0.08) + 0.05, yy + gh / 2,
                f"encoder {row + 1}: allenato su {'+'.join(f'G{g + 1}' for g in range(5) if g != row)} → stima ŷ di G{row + 1}",
                fontsize=7.5, va="center")
    box(ax, 7.3, 1.25, 2.4, 1.0, "stime ŷ «encoder» di tutti\ni soggetti di training,\nognuna fuori campione", C_ENC, fs=8)
    box(ax, 10.3, 1.25, 2.5, 1.0, "Generatore NUOVO\naddestrato su queste stime", C_GEN, bold=True, fs=8.5)
    arrow(ax, 6.95, 1.75, 7.3, 1.75)
    arrow(ax, 9.7, 1.75, 10.3, 1.75)
    ax.text(11.55, 0.95, "in uso: EEG → encoder → ŷ → generatore\nche conosce quel tipo di segnale",
            ha="center", va="top", fontsize=8, color=C_GEN)
    ax.text(0.1, 0.05, "Perché i gruppi: se l'encoder producesse la stima di un soggetto che ha già visto in addestramento, sarebbe "
                       "troppo buona rispetto all'uso reale e il generatore imparerebbe la cosa sbagliata.",
            fontsize=8, style="italic", color="#444444")

    out = os.path.join(ROOT, "eda_output/cw5_sync/schema_stadio2_crossfitting.png")
    fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
