"""Final summary figure (Italian): one number per model on TEST and per-subject detail.

A: primary metric on test — mean fraction of beats with |R-peak error| <= 50 ms, per model (+ chance),
   with the validation value as a marker (consistency check).
B: per test subject, median R-peak error (log scale) for chance, pooled linear, CW-7, CW-7 + rhythm tracker, oracle.

Inputs: eda_output/final_test/{val,test}_{oracle,pooled,cw7,tracker}/peak_error.json, cfg_choice.json,
data/split_sync.json. The tracker (test reopened once, declared) uses cfg 1, chosen on validation.
Usage: python3 scripts/make_final_test_figure.py
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(ROOT, p)))
COL = {"none": "#BBBBBB", "pooled": "#56B4E9", "cw7": "#0072B2", "tracker": "#009E73", "oracle": "#E69F00"}
TRACKER_CFG = "1.0"


def main():
    S = J("data/split_sync.json")
    ch = J("eda_output/final_test/cfg_choice.json")
    B = {(st, v): J(f"eda_output/final_test/{st}_{v}/peak_error.json")["by_subject"]
         for st in ("val", "test") for v in ("oracle", "pooled", "cw7", "tracker")}
    lab = {"val": "unseen-val", "test": "unseen-test"}

    def stat(st, v, cfg, key):
        return [B[(st, v)][f"{lab[st]}|{s}|cfg{cfg}"][key] for s in S[st]]

    models = [("nessun\nEEG", "none", "pooled", "0.0"),
              ("decoder\nlineare\n(solo EEG)", "pooled", "pooled", ch["pooled"]["cfg"]),
              ("CW-7\n(solo EEG) *", "cw7", "cw7", ch["cw7"]["cfg"]),
              ("CW-7 +\ninseguitore\n(solo EEG) †", "tracker", "tracker", TRACKER_CFG),
              ("oracle\n(taratura\ncon ECG)", "oracle", "oracle", ch["oracle"]["cfg"])]

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(15, 6.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 2], wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(models))
    for i, (name, c, v, cfg) in enumerate(models):
        t = np.mean(stat("test", v, cfg, "frac_within_50ms")) * 100
        va = np.mean(stat("val", v, cfg, "frac_within_50ms")) * 100
        mm = np.median(stat("test", v, cfg, "median_abs_ms"))
        ax.bar(i, t, color=COL[c], width=0.65)
        ax.plot(i, va, marker="D", color="black", ms=5, zorder=4, label="validazione" if i == 0 else None)
        ax.text(i, t + 2.5, f"{t:.0f}%\n{mm:.0f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x, [m[0] for m in models], fontsize=8.5)
    ax.set_ylim(0, 85)
    ax.set_ylabel("battiti con errore sul picco R ≤ 50 ms (%)\nmedia sui 12 soggetti di TEST")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("A · Un numero per modello (TEST)\n% battiti ≤ 50 ms · errore mediano", loc="left", fontsize=10.5, fontweight="bold")

    bx = fig.add_subplot(gs[0, 1])
    cw7m = dict(zip(S["test"], stat("test", "tracker", TRACKER_CFG, "median_abs_ms")))
    order = sorted(S["test"], key=lambda s: cw7m[s])
    xs = np.arange(len(order))
    for i, (name, c, v, cfg) in enumerate(models):
        d = dict(zip(S["test"], stat("test", v, cfg, "median_abs_ms")))
        bx.scatter(xs + (i - 2) * 0.13, [d[s] for s in order], s=70 if c == "tracker" else 34, color=COL[c],
                   marker={"none": "o", "pooled": "s", "cw7": "o", "tracker": "D", "oracle": "^"}[c],
                   edgecolor="black" if c == "tracker" else "white", lw=0.5, zorder=3 + i,
                   label=" ".join(name.split()))
    bx.axhspan(2, 12, color="#009E73", alpha=0.10)
    bx.text(len(order) - 0.5, 9.5, "limite della misura", ha="right", fontsize=8, color="#009E73")
    bx.set_yscale("log"); bx.set_ylim(2.5, 330)
    bx.set_yticks([4, 8, 15, 30, 60, 120, 240], ["4", "8", "15", "30", "60", "120", "240"])
    bx.set_xticks(xs, [f"{s}\n{S['tier'][s]}" for s in order], fontsize=8.5)
    bx.set_ylabel("errore sul picco R, mediana per soggetto (ms)")
    bx.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    bx.set_title("B · Errore sul picco R per soggetto di test\n(12 soggetti mai visti, ordinati per CW-7 + inseguitore)", loc="left", fontsize=10.5,
                 fontweight="bold")

    fig.text(0.5, -0.03, "Generatore CW-4b-sync; dati EEG–ECG risincronizzati; scala di guida (3 per oracle, lineare e CW-7; 1 per l'inseguitore) scelta sulla "
             "validazione con regola fissata; test valutato una sola volta.\n* CW-7 incluso nel test pur non avendo "
             "superato i suoi criteri pre-registrati (decisione dichiarata prima di aprire il test).\n† Inseguitore del ritmo: "
             "test riaperto una sola volta per questo modello (dichiarato); guida 1 scelta sulla validazione; selezionato "
             "dopo 4 tentativi sulla validazione, quindi il valore di validazione è lievemente ottimistico.",
             ha="center", fontsize=8.3, style="italic")
    out = os.path.join(ROOT, "eda_output/final_test/riassunto_finale_test.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
