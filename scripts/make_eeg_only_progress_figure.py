"""Figure (Italian): EEG-only progress on the 12 unseen validation subjects and its limit.

A: per subject, R-peak median error for no EEG (cfg 0), SubjectEncoder (cfg 1),
   pooled shared decoder (cfg 2, EEG only) and ECG-calibrated oracle (cfg 1).
B: error (pooled, cfg 2) vs quality of the condition (corr of the pooled yhat with
   the ECG): the method works where the condition is strong enough.

Inputs: eda_output/{pooled_stage2,cw5_sync_stage2,cw4b_sync}_peak_error/peak_error.json,
cluster_results/pooled_stage2/condition_log.json, data/split_sync.json.

Usage: python3 scripts/make_eeg_only_progress_figure.py
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(ROOT, p)))


def main():
    S = J("data/split_sync.json")
    P = J("eda_output/pooled_stage2_peak_error/peak_error.json")["by_subject"]
    E = J("eda_output/cw5_sync_stage2_peak_error/peak_error.json")["by_subject"]
    O = J("eda_output/cw4b_sync_peak_error/peak_error.json")["by_subject"]
    Cp = J("cluster_results/pooled_stage2/condition_log.json")
    med = lambda D, s, c: D[f"unseen-val|{s}|cfg{c}"]["median_abs_ms"]
    sids = sorted(S["val"], key=lambda s: med(P, s, "2.0"))
    floor = np.median([P[f"unseen-val|{s}|cfgtrue-ECG"]["median_abs_ms"] for s in sids])

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.7, 1]})
    fig.subplots_adjust(wspace=0.22)

    x = np.arange(len(sids))
    series = [("nessun EEG (caso)", P, "0.0", "#BBBBBB", "o", 40),
              ("rete SubjectEncoder", E, "1.0", "#CC79A7", "s", 34),
              ("oracle: taratura con ECG", O, "1.0", "#E69F00", "D", 30),
              ("decoder unico, SOLO EEG", P, "2.0", "#0072B2", "o", 70)]
    for i, (lab, D, c, col, mk, sz) in enumerate(series):
        y = [med(D, s, c) for s in sids]
        ax.scatter(x + (i - 1.5) * 0.12, y, s=sz, color=col, marker=mk, label=lab, zorder=3 + i,
                   edgecolor="white" if i < 3 else "black", linewidth=0.5)
    for i, s in enumerate(sids):
        ax.plot([i - 0.18, i + 0.18], [med(P, s, "0.0"), med(P, s, "2.0")], color="#0072B2", lw=0.6, alpha=0.4)
    ax.axhspan(2, 12, color="#009E73", alpha=0.10)
    ax.text(len(sids) - 0.5, 9.5, "limite della misura\n(stessa misura sull'ECG vero)", ha="right", va="top",
            fontsize=7.5, color="#009E73")
    ax.axhline(190, color="#999999", lw=0.8, ls=":")
    ax.text(-0.4, 205, "caso ≈ 190 ms", fontsize=7.5, color="#777777")
    ax.set_yscale("log")
    ax.set_ylim(2.5, 330)
    ax.set_yticks([4, 8, 15, 30, 60, 120, 240], ["4", "8", "15", "30", "60", "120", "240"])
    ax.set_xticks(x, [f"{s}\n{S['tier'][s]}" for s in sids], fontsize=8)
    ax.set_ylabel("errore sul picco R, mediana per soggetto (ms, scala log)")
    n_ok = sum(med(P, s, "2.0") <= 12 for s in sids)
    ax.set_title(f"A · Il miglioramento: {n_ok} soggetti mai visti su {len(sids)} al limite della misura con il solo EEG\n"
                 "(stesso generatore; cambia solo la stima ŷ che riceve)", loc="left", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.62))
    ax.axvline(n_ok - 0.5, color="black", lw=0.6, ls="--")
    ax.text(n_ok / 2 - 0.5, 290, "funziona", ha="center", fontsize=9, fontweight="bold", color="#0072B2")
    ax.text((n_ok + len(sids)) / 2 - 0.5, 290, "non ancora", ha="center", fontsize=9, fontweight="bold", color="#D55E00")

    c = np.array([Cp[s]["mean_window_corr"] for s in sids])
    e = np.array([med(P, s, "2.0") for s in sids])
    col = ["#0072B2" if v <= 12 else ("#E69F00" if v <= 60 else "#D55E00") for v in e]
    bx.scatter(c, e, s=60, color=col, edgecolor="black", lw=0.5, zorder=3)
    for s, ci, ei in zip(sids, c, e):
        off = {"P010": (-28, 6), "P065": (5, 6), "P067": (5, 5), "P014": (5, -9)}.get(s, (5, 3))
        bx.annotate(s, (ci, ei), xytext=off, textcoords="offset points", fontsize=7.5)
    bx.axhspan(2, 12, color="#009E73", alpha=0.10)
    bx.axvspan(0.28, 0.62, color="#0072B2", alpha=0.06)
    bx.text(0.45, 3.0, "stima ŷ abbastanza buona\n→ battiti al posto giusto", ha="center", fontsize=8, color="#0072B2")
    bx.text(0.17, 3.0, "stima debole\n→ vicino al caso", ha="center", fontsize=8, color="#D55E00")
    bx.set_yscale("log"); bx.set_ylim(2.5, 330)
    bx.set_yticks([4, 8, 15, 30, 60, 120, 240], ["4", "8", "15", "30", "60", "120", "240"])
    bx.set_xlim(0.05, 0.62)
    bx.set_xlabel("qualità della stima ŷ dal solo EEG\n(correlazione con l'ECG vero)")
    bx.set_ylabel("errore sul picco R (ms)")
    bx.set_title("B · Il limite: serve una stima ŷ con correlazione ≳ 0.3\n"
                 "sotto, il generatore non ha abbastanza informazione", loc="left", fontsize=10, fontweight="bold")

    fig.text(0.5, -0.04, f"12 soggetti di validazione mai visti in addestramento · decoder unico = una sola mappa EEG→ECG per tutti, "
             f"stimata sui soggetti di training · generatore CW-4b-sync (guida 2 per il decoder unico) · "
             f"limite della misura ≈ {floor:.0f} ms", ha="center", fontsize=8, style="italic")
    out = os.path.join(ROOT, "eda_output/pooled_stage2_peak_error/miglioramento_e_limite.png")
    fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
