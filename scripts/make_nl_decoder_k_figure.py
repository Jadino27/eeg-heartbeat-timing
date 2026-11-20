"""Design figure (Italian): how many filters? Variance of the 45 training subjects' decoder
deviations (from the shared decoder) per principal component, and cumulative.

The isotropic random-direction null is NOT shown: decoder noise follows the EEG covariance
structure, so an isotropic null is too lenient and does not discriminate. Conclusion drawn
from the shape only: two leading directions, then a gradual decline without a sharp cut →
K chosen by cross-validation across training subjects.

Input: eda_output/pooled_decoder/decoder_pca.json. Usage: python3 scripts/make_nl_decoder_k_figure.py
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    d = json.load(open(os.path.join(ROOT, "eda_output/pooled_decoder/decoder_pca.json")))
    ev = np.array(d["dev_explained"][:12]) * 100
    k = np.arange(1, len(ev) + 1)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    col = ["#CC79A7" if i < 2 else "#E0B0CC" if i < 8 else "#CCCCCC" for i in range(len(ev))]
    ax.bar(k, ev, color=col, edgecolor="white")
    ax2 = ax.twinx()
    ax2.plot(k, np.cumsum(ev), color="#0072B2", marker="o", ms=3, lw=1.3)
    ax2.set_ylabel("cumulata (%)", color="#0072B2"); ax2.tick_params(axis="y", colors="#0072B2")
    ax2.spines["top"].set_visible(False)
    ax.text(2.0, ev[1] + 0.25, "2 direzioni principali", ha="left", va="bottom", fontsize=8.5, color="#AA4488", fontweight="bold")
    ax.text(5.5, ev[3] * 1.15, "poi un calo graduale,\nsenza un taglio netto", ha="center", fontsize=8.5, color="#996688")
    ax.set_xticks(k)
    ax.set_xlabel("direzione (componente principale) delle differenze tra i decoder dei 45 soggetti di training")
    ax.set_ylabel("% delle differenze tra soggetti spiegate")
    for K, x in ((1, 0.55), (2, 1.5), (4, 3.5), (8, 7.5)):
        ax.axvline(x, color="#999999", lw=0.7, ls=":")
    ax.text(0.62, ev.max() * 1.115, "K = 1:\nsolo il comune\n(controllo)", fontsize=7.5, color="#555555", va="top")
    for K, x in ((2, 1.5), (4, 3.5), (8, 7.5)):
        ax.text(x + 0.05, ev.max() * 1.28, f"K = {K}:\ncomune +\n{K - 1} extra", fontsize=7.5, color="#555555", va="top")
    ax.set_ylim(0, ev.max() * 1.35)
    ax.set_title(f"Quanti filtri?  Il decoder comune spiega il {d['shared_fraction'] * 100:.0f}% dei decoder per soggetto; nelle differenze "
                 "tra soggetti\nnon c'è un numero «giusto» evidente → K si sceglie con la validazione incrociata tra soggetti: K ∈ {1, 2, 4, 8}",
                 loc="left", fontsize=10, fontweight="bold")
    out = os.path.join(ROOT, "docs/figures_nl_decoder/s1b_quanti_filtri.png")
    fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
