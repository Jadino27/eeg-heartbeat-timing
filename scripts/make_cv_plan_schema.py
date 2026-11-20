"""Planning figure (Italian): activity 1 requested by the supervisor — a-priori exclusion of subjects with a weak cardiac
signal, then 5-fold subject-wise cross-validation of the full pipeline, with and without exclusion; activity 2 (LOSO
ensemble with "indeterminate" outputs) shown as the next step.

Usage: python3 scripts/make_cv_plan_schema.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_DATA, C_EXCL, C_TRAIN, C_SEL, C_TEST, C_MODEL, C_RES, C_NEXT = (
    "#0072B2", "#D55E00", "#56B4E9", "#E69F00", "#CC79A7", "#009E73", "#000000", "#999999")


def box(ax, x, y, w, h, text, color, fs=9, bold=False, dashed=False, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, alpha=0.12, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="none", ec=color, lw=1.6,
                                linestyle="--" if dashed else "-"))
    tx = x + w / 2 if align == "center" else x + 0.15
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, text=None, color="#444444"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
    if text:
        ax.text((x0 + x1) / 2 + 0.12, (y0 + y1) / 2, text, fontsize=8, color=color, va="center")


def main():
    fig, ax = plt.subplots(figsize=(16, 11))
    ax.set_xlim(0, 16); ax.set_ylim(0, 11); ax.axis("off")
    ax.text(0.1, 10.6, "Cosa facciamo ora (attività 1 del supervisore) e dopo (attività 2)", fontsize=14, fontweight="bold")

    # step 1: exclusion
    ax.text(0.1, 10.0, "PASSO 1 · Chi tenere fuori (deciso una volta, prima di tutto il resto)", fontsize=11,
            fontweight="bold", color=C_EXCL)
    box(ax, 0.1, 8.3, 2.6, 1.3, "69 soggetti\n(dati risincronizzati)", C_DATA, bold=True)
    box(ax, 3.4, 8.3, 5.2, 1.3, "Indice battito / rumore della stima ŷ di CW-7\nmisurato SOLO sul primo 70 % della registrazione\n"
                                "(stima di un modello che non ha mai visto il soggetto)", C_EXCL, fs=8.8)
    box(ax, 9.4, 8.95, 3.0, 0.65, "indice ≥ 1 → INCLUSI", C_MODEL, bold=True)
    box(ax, 9.4, 8.15, 3.0, 0.65, "indice < 1 → ESCLUSI", C_EXCL, bold=True)
    arrow(ax, 2.7, 8.95, 3.4, 8.95)
    arrow(ax, 8.6, 9.15, 9.4, 9.25)
    arrow(ax, 8.6, 8.75, 9.4, 8.5)
    ax.text(12.6, 9.0, "stesso criterio che ha individuato i 9\nsoggetti dell'aggiornamento, esteso a tutti;\n"
                       "controllo che la lista li contenga", fontsize=8.3, va="center", style="italic")
    ax.text(12.6, 8.3, "metrica e criterio sono cose diverse:\nl'indice serve solo a scegliere chi entra", fontsize=8.3,
            va="center", style="italic", color=C_EXCL)

    # step 2: CV
    ax.text(0.1, 7.55, "PASSO 2 · Cross-validazione a 5 gruppi divisa per soggetto (pipeline completa)", fontsize=11,
            fontweight="bold", color=C_TEST)
    ax.text(0.1, 7.1, "I soggetti inclusi vengono divisi in 5 gruppi (bilanciati depressi / controlli). Per ogni gruppo, a turno:",
            fontsize=9)
    y0 = 6.15
    for g in range(5):
        x = 0.6 + g * 1.0
        for r in range(5):
            col = C_TEST if r == g else C_TRAIN
            ax.add_patch(Rectangle((x, y0 - r * 0.42), 0.8, 0.36, fc=col, alpha=0.75 if r == g else 0.4, ec="white"))
        ax.text(x + 0.4, y0 + 0.5, f"giro {g + 1}", ha="center", fontsize=8)
    ax.text(0.15, y0 + 0.18, "gr. 1", fontsize=7.5); ax.text(0.15, y0 - 1.5, "gr. 5", fontsize=7.5)
    ax.add_patch(Rectangle((0.6, 3.75), 0.3, 0.25, fc=C_TRAIN, alpha=0.4)); ax.text(1.0, 3.87, "addestramento", fontsize=8, va="center")
    ax.add_patch(Rectangle((2.6, 3.75), 0.3, 0.25, fc=C_TEST, alpha=0.75)); ax.text(3.0, 3.87, "test (mai visto)", fontsize=8, va="center")

    box(ax, 6.0, 4.0, 4.6, 2.8, "", C_MODEL)
    ax.text(6.15, 6.55, "In ogni giro si RIADDESTRA tutto:", fontsize=9.5, fontweight="bold", color=C_MODEL)
    steps = ["① ~15 % dei soggetti di addestramento →",
             "    arresto anticipato e scelte",
             "② CW-7 (stessa architettura)",
             "③ generatore a diffusione (~6–8 h)",
             "④ inseguitore del ritmo (parametri",
             "    stimati sui soli soggetti di addestramento)",
             "⑤ ECG ricostruito sul gruppo di test"]
    for i, s in enumerate(steps):
        ax.text(6.15, 6.15 - i * 0.3, s, fontsize=8.6, va="top")
    arrow(ax, 5.5, 5.2, 6.0, 5.2)

    box(ax, 11.2, 4.0, 4.6, 2.8, "", C_RES)
    ax.text(11.35, 6.55, "Misura: errore sul picco R (come chiesto)", fontsize=9.5, fontweight="bold")
    res = ["• % battiti entro 50 ms (numero principale)",
           "• errore mediano per soggetto",
           "• soggetti entro 15 ms",
           "• riferimento «senza EEG» (caso)",
           "per CW-7 e per CW-7 + inseguitore:",
           "media e intervallo sui 5 giri + per soggetto"]
    for i, s in enumerate(res):
        ax.text(11.35, 6.15 - i * 0.33, s, fontsize=8.6, va="top", style="italic" if i >= 4 else "normal")
    arrow(ax, 10.6, 5.4, 11.2, 5.4)

    box(ax, 6.0, 1.75, 9.8, 1.8, "", C_SEL)
    ax.text(6.15, 3.3, "Confronto: stessa cross-validazione SENZA esclusione (addestramento su tutti i 69)", fontsize=9,
            fontweight="bold")
    for i, t in enumerate(["• valutata su tutti i 69 → «come evolve l'errore» togliendo i soggetti deboli",
                           "• valutata SOLO sui soggetti inclusi, come la versione con esclusione → separa i due effetti:",
                           "     modello con esclusione meglio sugli stessi soggetti = miglioramento VERO (addestramento più pulito)",
                           "     uguale = il guadagno viene solo dall'aver tolto i soggetti difficili dalla valutazione",
                           "(per contenere i tempi: si riaddestrano CW-7 e inseguitore, si riusano i generatori — dichiarato)"]):
        ax.text(6.15, 2.98 - i * 0.26, t, fontsize=8.3, va="top", style="italic" if i == 4 else "normal")

    # costs
    ax.text(0.1, 3.2, "Tempi stimati", fontsize=10, fontweight="bold")
    for i, s in enumerate(["• preparazione dati e codice: ~½ giornata",
                           "• con esclusione: ~45 h di GPU (5 generatori)",
                           "• senza esclusione: ~6–10 h in più",
                           "• in totale ≈ 2–3 giorni sul cluster"]):
        ax.text(0.1, 2.85 - i * 0.32, s, fontsize=8.8, va="top")

    # step 3: next
    box(ax, 0.1, 0.05, 15.7, 1.25, "", C_NEXT, dashed=True)
    ax.text(0.3, 1.05, "DOPO (attività 2) · Leave-One-Subject-Out con ensemble che «sa di non sapere»", fontsize=10.5,
            fontweight="bold", color="#555555")
    ax.text(0.3, 0.65, "un soggetto alla volta in test · gli altri divisi a caso in N (dispari ≥ 5) gruppi → N modelli · "
                       "se le N posizioni del battito concordano entro una soglia si aggrega, altrimenti «indeterminato»",
            fontsize=8.8, color="#555555")
    ax.text(0.3, 0.32, "ripetuto 10 volte → intervallo di confidenza dell'errore sui battiti determinati + % di indeterminati "
                       "(il modello base lo decidiamo dopo l'attività 1)", fontsize=8.8, color="#555555")

    out = os.path.join(ROOT, "docs/figures_cv/schema_attivita.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
