"""Figure (Italian): multi-sample consensus at inference (CW-7 improvement 3), VALIDATION.

A/B: one representative window (median error of the consensus closest to the subject's median) for a subject where
     CW-7 works (P047) and one at chance (P010): the 5 generations from different noise, their mean, the true ECG
     and the real R-peaks.
C:   per validation subject, CW-7 median R-peak error: range over the 5 single generations vs mean consensus (N=5).
D:   one number per model: beats <= 50 ms, single generation (mean of 5 seeds, range) vs consensus.

Inputs: cluster_results/consensus/{consensus_summary.json, example_windows.npz} (example windows extracted on the
cluster from the CW-7 samples; the full samples stay there).
Usage: python3 scripts/make_consensus_figure.py
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "cluster_results/consensus")
FS = 500
C_GEN, C_MEAN, C_ECG, C_R = "#56B4E9", "#0072B2", "#000000", "#D55E00"
COL = {"cw7": "#0072B2", "pooled": "#56B4E9", "oracle": "#E69F00"}


def example(ax, ex, sid, title):
    g, ecg, rp = ex[f"{sid}/gen"], ex[f"{sid}/ecg"], ex[f"{sid}/rpeaks"]
    t = np.arange(g.shape[1]) / FS
    z = lambda x: (x - x.mean()) / (x.std() + 1e-8)
    ax.plot(t, z(ecg) + 6, color=C_ECG, lw=0.9)
    ax.text(0.02, 7.6, "ECG vero", fontsize=8)
    for i, gi in enumerate(g):
        ax.plot(t, z(gi), color=C_GEN, lw=0.6, alpha=0.55, label="5 generazioni (rumore diverso)" if i == 0 else None)
    ax.plot(t, z(g.mean(0)) - 6, color=C_MEAN, lw=1.1, label="consenso = media delle 5")
    for r in rp:
        ax.axvline(r / FS, color=C_R, lw=0.8, ls=":", zorder=0)
    ax.set_yticks([]); ax.set_xlim(0, t[-1]); ax.set_xlabel("tempo (s)")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)


def main():
    S = json.load(open(os.path.join(D, "consensus_summary.json")))
    ex = np.load(os.path.join(D, "example_windows.npz"))
    split = json.load(open(os.path.join(ROOT, "data/split_sync.json")))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], hspace=0.38, wspace=0.18)

    example(fig.add_subplot(gs[0, 0]), ex, "P047",
            "A · P047 (CW-7 funziona): le 5 generazioni concordano sul battito\n"
            "     → la media conserva il picco (linee arancioni = picchi R veri)")
    example(fig.add_subplot(gs[1, 0]), ex, "P010",
            "B · P010 (CW-7 al livello del caso): le generazioni non concordano\n"
            "     → la media non trova il battito")

    R = S["cw7"]["runs"]
    seeds = [R[f"seed{k}"]["3.0"]["per_subject_median_ms"] for k in range(5)]
    mean5 = R["mean_N5"]["3.0"]["per_subject_median_ms"]
    order = sorted(mean5, key=mean5.get)
    cx = fig.add_subplot(gs[0, 1])
    y = np.arange(len(order))
    lo = [min(s[k] for s in seeds) for k in order]; hi = [max(s[k] for s in seeds) for k in order]
    cx.hlines(y, lo, hi, color=C_GEN, lw=5, alpha=0.6, label="1 generazione (min–max su 5 rumori)")
    cx.scatter([mean5[k] for k in order], y, color=C_MEAN, s=40, zorder=3, edgecolor="black", lw=0.5,
               label="consenso (media di 5)")
    cx.axvspan(2, 15, color="#009E73", alpha=0.10)
    cx.set_xscale("log"); cx.set_xlim(3, 300)
    cx.set_xticks([4, 8, 15, 30, 60, 120, 240], ["4", "8", "15", "30", "60", "120", "240"])
    cx.set_yticks(y, [f"{k} ({split['tier'][k]})" for k in order], fontsize=8)
    cx.invert_yaxis()
    cx.set_xlabel("errore sul picco R, mediana per soggetto (ms)")
    cx.legend(frameon=False, fontsize=7.5, loc="lower right")
    cx.set_title("C · CW-7 per soggetto (validazione):\naffina chi funziona, non recupera chi è al caso",
                 loc="left", fontsize=10, fontweight="bold")

    dx = fig.add_subplot(gs[1, 1])
    names = {"cw7": "CW-7\n(solo EEG)", "pooled": "decoder lineare\n(solo EEG)", "oracle": "oracle\n(taratura ECG)"}
    for i, v in enumerate(("cw7", "pooled", "oracle")):
        s, (a, b) = S[v]["single_ref_pct50"], S[v]["single_range_pct50"]
        c = S[v]["runs"]["mean_N5"]["3.0"]["pct50"]
        dx.bar(i - 0.18, s, 0.36, color=COL[v], alpha=0.45)
        dx.errorbar(i - 0.18, s, yerr=[[s - a], [b - s]], color="black", lw=1, capsize=3)
        dx.bar(i + 0.18, c, 0.36, color=COL[v])
        dx.text(i, max(c, b) + 1.2, f"+{c - s:.1f} punti", ha="center", fontsize=9, fontweight="bold")
    dx.axhline(S["cw7"]["runs"]["seed0"]["0.0"]["pct50"], color="#999999", ls="--", lw=0.9)
    dx.text(2.45, S["cw7"]["runs"]["seed0"]["0.0"]["pct50"] + 1, "caso (senza EEG)", ha="right", fontsize=8,
            color="#777777")
    dx.set_xticks(range(3), names.values(), fontsize=8.5)
    dx.set_ylim(0, 70)
    dx.set_ylabel("battiti con errore ≤ 50 ms (%)")
    dx.set_title("D · Un numero per modello: chiaro = 1 generazione,\nscuro = consenso. Soglia per adottarlo: +2 punti",
                 loc="left", fontsize=10, fontweight="bold")

    fig.text(0.5, 0.02, "Validazione (12 soggetti mai visti), guida 3, generatore CW-4b-sync invariato. Consenso calcolato "
             "solo dai segnali generati, senza conoscere i battiti veri. CW-7: +1,2 punti → non adottato (regola "
             "fissata prima).", ha="center", fontsize=8.3, style="italic")
    out = os.path.join(ROOT, "eda_output/consensus/consenso_generazioni.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
