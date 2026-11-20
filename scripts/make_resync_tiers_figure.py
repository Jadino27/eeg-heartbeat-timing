"""Before/after figure (Italian): per-subject linear EEG->ECG decoder on the
original vs re-synchronised data, same 69 subjects.

Inputs: eda_output/bcg_atlas_before69/atlas.json (original data, atlas rerun on
the 69 reliable-sync subjects) and eda_output/bcg_atlas_sync/atlas.json
(re-synchronised data).

Usage: python3 scripts/make_resync_tiers_figure.py
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_BEFORE, C_AFTER, C_GRID = "#999999", "#0072B2", "#DDDDDD"
TIERS = [("top", 0.30), ("strong", 0.20), ("mid", 0.05), ("null", -np.inf)]


def tier(r):
    return next(name for name, lo in TIERS if r >= lo)


def main():
    B = json.load(open(os.path.join(ROOT, "eda_output/bcg_atlas_before69/atlas.json")))
    A = json.load(open(os.path.join(ROOT, "eda_output/bcg_atlas_sync/atlas.json")))
    pb, pa = B["per_subject"], A["per_subject"]
    sids = sorted(pa)
    rb = np.array([pb[s]["ridge_r"] for s in sids])
    ra = np.array([pa[s]["ridge_r"] for s in sids])

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    fig.subplots_adjust(hspace=0.45, wspace=0.28)

    ax = axes[0, 0]
    ax.scatter(rb, ra, s=18, color=C_AFTER, alpha=0.85, edgecolor="white", lw=0.4)
    ax.plot([0, 0.8], [0, 0.8], color="black", lw=0.7, ls="--")
    ax.axhline(0.2, color=C_GRID, lw=0.8)
    ax.axvline(0.2, color=C_GRID, lw=0.8)
    for sid in ("P047", "P099", "P052", "P095"):
        i = sids.index(sid)
        ax.annotate(sid, (rb[i], ra[i]), xytext=(4, -9), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("correlazione decoder–ECG, dati originali")
    ax.set_ylabel("correlazione decoder–ECG, dati risincronizzati")
    ax.set_xlim(-0.02, 0.8); ax.set_ylim(-0.02, 0.8)
    ax.set_title(f"A · Il decoder migliora in {int((ra > rb).sum())} soggetti su {len(sids)}\n"
                 f"mediana {np.median(rb):.2f} → {np.median(ra):.2f}  (sopra la diagonale = meglio)",
                 loc="left", fontsize=9.5, fontweight="bold")
    ax.text(0.64, 0.66, "invariato", fontsize=7.5, color="#555555", rotation=37)

    ax = axes[0, 1]
    names = [t for t, _ in TIERS]
    nb = [sum(tier(r) == t for r in rb) for t in names]
    na = [sum(tier(r) == t for r in ra) for t in names]
    x = np.arange(len(names))
    ax.bar(x - 0.2, nb, 0.4, color=C_BEFORE, label="dati originali")
    ax.bar(x + 0.2, na, 0.4, color=C_AFTER, label="risincronizzati")
    for i in range(len(names)):
        ax.text(x[i] - 0.2, nb[i] + 0.6, str(nb[i]), ha="center", fontsize=8)
        ax.text(x[i] + 0.2, na[i] + 0.6, str(na[i]), ha="center", fontsize=8, color=C_AFTER, fontweight="bold")
    ax.set_xticks(x, ["top\n(r ≥ 0.3)", "strong\n(0.2–0.3)", "mid\n(0.05–0.2)", "null\n(< 0.05)"])
    ax.set_ylabel("numero di soggetti")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"B · Soggetti con segnale cardiaco forte (r ≥ 0.2)\n"
                 f"{int((rb >= 0.2).sum())} → {int((ra >= 0.2).sum())} su {len(sids)}",
                 loc="left", fontsize=9.5, fontweight="bold")

    ax = axes[1, 0]
    lb = np.array([pb[s]["kernel_peak_lag_ms"] for s in sids])
    la = np.array([pa[s]["kernel_peak_lag_ms"] for s in sids])
    bins = np.arange(-104, 105, 8)
    ax.hist(lb, bins=bins, color=C_BEFORE, alpha=0.8, label="dati originali")
    ax.hist(la, bins=bins, color=C_AFTER, alpha=0.75, label="risincronizzati")
    ax.axvline(0, color="black", lw=0.7, ls="--")
    ax.set_xlabel("ritardo del picco del decoder rispetto all'R (ms)")
    ax.set_ylabel("numero di soggetti")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"C · Il decoder guarda l'istante dell'R\n"
                 f"entro ±8 ms dall'R: {int((np.abs(lb) <= 8).sum())} → {int((np.abs(la) <= 8).sum())} soggetti",
                 loc="left", fontsize=9.5, fontweight="bold")

    ax = axes[1, 1]
    sb = np.array([pb[s]["spatial_sim_mean_others"] for s in sids])
    sa = np.array([pa[s]["spatial_sim_mean_others"] for s in sids])
    null = A["summary"]["spatial_sim_null_permutation_mean"]
    parts = ax.violinplot([sb, sa], positions=[0, 1], showmedians=True, widths=0.7)
    for body, c in zip(parts["bodies"], (C_BEFORE, C_AFTER)):
        body.set_facecolor(c); body.set_alpha(0.6)
    for k in ("cbars", "cmins", "cmaxes", "cmedians"):
        parts[k].set_color("black"); parts[k].set_linewidth(0.7)
    ax.axhline(null, color="#D55E00", lw=0.9, ls=":")
    ax.text(1.42, null + 0.01, "caso", color="#D55E00", fontsize=7.5)
    ax.set_xticks([0, 1], ["dati originali", "risincronizzati"])
    ax.set_xlim(-0.6, 1.7)
    ax.set_ylabel("somiglianza media con gli altri soggetti\n(|cos| dei pattern spaziali)")
    ax.set_title(f"D · Il pattern spaziale è comune tra soggetti\n"
                 f"varianza spiegata da un pattern condiviso: "
                 f"{B['summary']['shared_spatial_pc1_variance_fraction'] * 100:.0f}% → "
                 f"{A['summary']['shared_spatial_pc1_variance_fraction'] * 100:.0f}%",
                 loc="left", fontsize=9.5, fontweight="bold")

    fig.text(0.5, 0.005, "Decoder lineare per soggetto (EEG 128 canali → ECG, ritardi ±100 ms), allenato sul primo 70% "
             "e valutato sull'ultimo 20% della registrazione; stessi 69 soggetti nei due casi.",
             ha="center", fontsize=8, style="italic")
    out = os.path.join(ROOT, "eda_output/sync/risincronizzazione_prima_dopo.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
