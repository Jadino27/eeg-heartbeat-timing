"""Design figure (Italian), activity 2: Leave-One-Subject-Out ensemble with majority vote and "indeterminate" beats.

A: one LOSO round — test subject, the other 53 split at random into N = 5 groups, one linear decoder + rhythm tracker
   per group, repeated 10 times with different random splits.
B: the vote on a timeline (synthetic) — true beats, beats proposed by the 5 models, determinate beats (>= 3 of 5 within
   the threshold tau: answer = median) and indeterminate ones.
C: what is measured — coverage vs accuracy as the threshold changes (schematic, not data).

Usage: python3 scripts/make_loso_vote_schema.py
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_TEST, C_GRP, C_MOD, C_OK, C_IND, C_TRUE = "#CC79A7", "#56B4E9", "#0072B2", "#009E73", "#E69F00", "#D55E00"


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, alpha=0.13, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="none", ec=color, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.2))


def main():
    fig = plt.figure(figsize=(15, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1.55, 1], hspace=0.32, wspace=0.12)

    # A: one LOSO round
    a = fig.add_subplot(gs[0, :])
    a.set_xlim(0, 15); a.set_ylim(0, 4.85); a.axis("off")
    a.text(0, 4.7, "A · Un giro del Leave-One-Subject-Out (54 soggetti inclusi)", fontsize=11.5, fontweight="bold")
    box(a, 0.1, 2.2, 1.8, 1.2, "1 soggetto\ndi TEST\n(mai visto)", C_TEST, bold=True)
    box(a, 2.4, 2.2, 2.0, 1.2, "gli altri 53\ndivisi a caso\nin 5 gruppi", C_GRP)
    for i in range(5):
        y = 3.9 - i * 0.7
        box(a, 5.0, y, 1.5, 0.5, f"gruppo {i + 1}\n(10–11 sogg.)", C_GRP, fs=7.5)
        box(a, 7.0, y, 2.4, 0.5, f"modello {i + 1}: decoder lineare\n+ inseguitore del ritmo", C_MOD, fs=7.5)
        arrow(a, 6.5, y + 0.25, 7.0, y + 0.25)
        arrow(a, 9.4, y + 0.25, 10.0, 2.6 + (2 - i) * 0.12)
    arrow(a, 4.4, 2.8, 5.0, 2.8)
    box(a, 10.0, 2.0, 2.0, 1.2, "VOTO\nsulle posizioni\ndei battiti", C_OK, bold=True)
    box(a, 12.6, 2.0, 2.3, 1.2, "battiti determinati\n+ indeterminati\ndel soggetto di test", C_OK)
    arrow(a, 12.0, 2.6, 12.6, 2.6)
    a.annotate("", xy=(10.0, 0.75), xytext=(1.0, 0.75), arrowprops=dict(arrowstyle="-|>", color=C_TEST, lw=1.2, ls="--"))
    a.text(5.5, 0.4, "l'EEG del soggetto di test entra in tutti e 5 i modelli (ultimo 30 % della registrazione)",
           ha="center", fontsize=8.5, color=C_TEST)
    a.text(0.1, 0.0, "si ripete per tutti i 54 soggetti, e tutto 10 volte con divisioni casuali diverse → intervallo di "
                     "confidenza al 95 %", fontsize=9, style="italic")

    # B: the vote
    b = fig.add_subplot(gs[1, 0])
    true = np.array([0.4, 1.2, 2.0, 2.8, 3.6, 4.4])
    rng = np.random.default_rng(4)
    props = []
    for m in range(5):
        p = list(true[[0, 1, 3, 4]] + rng.normal(0, 0.008, 4))
        if m < 3:
            p.append(true[2] + rng.normal(0, 0.006))
        else:
            p.append(true[2] + (0.11 if m == 3 else -0.13))
        p.append(true[5] + [-0.2, 0.15, 0.03, -0.06, 0.22][m])
        if m == 1:
            p.append(3.2)
        props.append(np.array(p))
    for t in true:
        b.axvline(t, color=C_TRUE, ls=":", lw=1)
    b.text(0.02, 6.45, "battiti veri (solo per misurare)", fontsize=8, color=C_TRUE)
    for m, p in enumerate(props):
        y = 5 - m
        b.scatter(p, np.full(len(p), y), marker="|", s=320, color=C_MOD, lw=2)
        b.text(-0.05, y, f"modello {m + 1}", ha="right", va="center", fontsize=8.5)
    tau = 0.02
    for i, t in enumerate(true):
        if i in (0, 1, 3, 4, 2):
            b.add_patch(Rectangle((t - tau, -0.2), 2 * tau, 5.7, color=C_OK, alpha=0.15, lw=0))
            b.scatter([t], [-0.6], marker="v", s=90, color=C_OK, zorder=5)
    b.add_patch(Rectangle((true[5] - 0.25, -0.2), 0.5, 5.7, color=C_IND, alpha=0.12, lw=0))
    b.text(true[5], -0.9, "?", ha="center", fontsize=16, fontweight="bold", color=C_IND)
    b.annotate("3 su 5 concordano entro τ\n→ determinato (mediana)", xy=(true[2], -0.6), xytext=(1.35, -1.9),
               arrowprops=dict(arrowstyle="->", color=C_OK), fontsize=8.3, color=C_OK)
    b.annotate("i 5 modelli non concordano\n→ INDETERMINATO", xy=(true[5], -0.9), xytext=(3.55, -1.9),
               arrowprops=dict(arrowstyle="->", color=C_IND), fontsize=8.3, color=C_IND)
    b.annotate("picco proposto da un solo\nmodello → scartato", xy=(3.2, 4), xytext=(2.55, 6.0),
               arrowprops=dict(arrowstyle="->", color="#777777"), fontsize=8, color="#555555")
    b.set_xlim(-0.6, 4.9); b.set_ylim(-2.4, 6.8)
    b.set_yticks([]); b.set_xlabel("tempo (s)")
    for s in ("top", "right", "left"):
        b.spines[s].set_visible(False)
    b.set_title("B · Il voto: si usano solo le proposte dei modelli (EEG), mai i battiti veri", loc="left",
                fontweight="bold", fontsize=10.5)

    # C: what is measured
    c = fig.add_subplot(gs[1, 1])
    taus = np.array([10, 20, 30, 50, 100])
    cov = np.array([0.45, 0.62, 0.72, 0.82, 0.92]) * 100
    acc = np.array([0.93, 0.88, 0.83, 0.76, 0.68]) * 100
    c.plot(cov, acc, "-o", color=C_OK)
    for t, x, y in zip(taus, cov, acc):
        c.annotate(f"τ = {t} ms", (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
    c.scatter([100], [62], marker="s", s=60, color=C_MOD, zorder=4)
    c.annotate("un solo modello,\nsenza voto", (100, 62), xytext=(-85, -28), textcoords="offset points", fontsize=8,
               color=C_MOD, arrowprops=dict(arrowstyle="->", color=C_MOD))
    c.set_xlim(35, 105); c.set_ylim(55, 100)
    c.set_xlabel("copertura: battiti con una risposta (%)")
    c.set_ylabel("battiti determinati entro 50 ms (%)")
    c.set_title("C · Cosa misuriamo (schematico, non dati):\npiù prudenza → meno risposte, ma più giuste",
                loc="left", fontweight="bold", fontsize=10.5)
    for s in ("top", "right"):
        c.spines[s].set_visible(False)
    c.text(36, 56.5, "+ intervallo di confidenza dalle 10 ripetizioni,\n   calcolato solo sui battiti determinati",
           fontsize=8, style="italic")

    out = os.path.join(ROOT, "docs/figures_cv/schema_voto_loso.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
