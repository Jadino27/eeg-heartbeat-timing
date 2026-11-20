"""Figure (Italian): per-subject comparison on the 12 validation subjects and one number per model.

A: corr(yhat, ECG) per subject — pooled linear decoder vs CW-7 (mixture, K=4), oracle for reference.
B: R-peak median error per subject — no EEG, pooled linear (cfg 2), CW-7 (cfg 3), oracle (cfg 1).
C: one number per model on VALIDATION: median over subjects of the per-subject median R-peak error,
   and mean fraction of beats within 50 ms. (Test not opened yet.)

Inputs: eda_output/cw7/step1.json, eda_output/cw5_sync/diag/stage1_results.json (oracle corr),
eda_output/{cw7/stage2_peak_error,pooled_stage2_peak_error,cw4b_sync_peak_error,cw5_sync_stage2_peak_error}/peak_error.json.
Usage: python3 scripts/make_cw7_comparison_figure.py
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(ROOT, p)))
C_NONE, C_ENC, C_POOL, C_CW7, C_OR = "#BBBBBB", "#CC79A7", "#56B4E9", "#0072B2", "#E69F00"


def main():
    S = J("data/split_sync.json")
    val = S["val"]
    s1 = J("eda_output/cw7/step1.json")
    cw7_r, pool_r = s1["per_subject"]["val"], s1["pooled_reference_val"]
    orc = J("eda_output/cw5_sync/diag/stage1_results.json")["per_subject"]["val"]
    orc_r = {s: orc[s]["context"]["60"]["oracle"]["lag0"] for s in val}
    PE = {"cw7": J("eda_output/cw7/stage2_peak_error/peak_error.json")["by_subject"],
          "pool": J("eda_output/pooled_stage2_peak_error/peak_error.json")["by_subject"],
          "orc": J("eda_output/cw4b_sync_peak_error/peak_error.json")["by_subject"],
          "enc": J("eda_output/cw5_sync_stage2_peak_error/peak_error.json")["by_subject"]}
    med = lambda k, s, c: PE[k][f"unseen-val|{s}|cfg{c}"]["median_abs_ms"]
    f50 = lambda k, s, c: PE[k][f"unseen-val|{s}|cfg{c}"]["frac_within_50ms"]
    order = sorted(val, key=lambda s: med("cw7", s, "3.0"))
    x = np.arange(len(order))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], hspace=0.42, wspace=0.22)

    ax = fig.add_subplot(gs[0, 0])
    ax.bar(x - 0.2, [pool_r[s] for s in order], 0.4, color=C_POOL, label="decoder lineare unico")
    ax.bar(x + 0.2, [cw7_r[s] for s in order], 0.4, color=C_CW7, label="CW-7 (miscela, K = 4)")
    ax.scatter(x, [orc_r[s] for s in order], marker="_", s=260, color=C_OR, lw=2.2, zorder=4,
               label="oracle (taratura con ECG)")
    ax.axhline(0.30, color="#D55E00", lw=0.9, ls=":")
    ax.text(len(order) - 0.5, 0.31, "soglia ≈ 0.30", ha="right", fontsize=8, color="#D55E00")
    ax.set_xticks(x, [f"{s}\n{S['tier'][s]}" for s in order], fontsize=8)
    ax.set_ylabel("correlazione stima ŷ – ECG")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title(f"A · Qualità della stima ŷ dal solo EEG: media {np.mean(list(pool_r.values())):.3f} → "
                 f"{np.mean(list(cw7_r.values())):.3f}; CW-7 migliore in "
                 f"{sum(cw7_r[s] > pool_r[s] for s in val)}/12 soggetti", loc="left", fontsize=10, fontweight="bold")

    bx = fig.add_subplot(gs[1, 0])
    series = [("nessun EEG (caso)", "cw7", "0.0", C_NONE, "o", 30), ("decoder lineare (guida 2)", "pool", "2.0", C_POOL, "s", 34),
              ("oracle con ECG (guida 1)", "orc", "1.0", C_OR, "D", 30), ("CW-7 (guida 3)", "cw7", "3.0", C_CW7, "o", 70)]
    for i, (lab, k, c, col, mk, sz) in enumerate(series):
        bx.scatter(x + (i - 1.5) * 0.12, [med(k, s, c) for s in order], s=sz, color=col, marker=mk, label=lab,
                   zorder=3 + i, edgecolor="black" if k == "cw7" and c == "3.0" else "white", lw=0.5)
    bx.axhspan(2, 12, color="#009E73", alpha=0.10)
    bx.text(len(order) - 0.5, 9.5, "limite della misura", ha="right", fontsize=8, color="#009E73")
    bx.set_yscale("log"); bx.set_ylim(2.5, 330)
    bx.set_yticks([4, 8, 15, 30, 60, 120, 240], ["4", "8", "15", "30", "60", "120", "240"])
    bx.set_xticks(x, [f"{s}\n{S['tier'][s]}" for s in order], fontsize=8)
    bx.set_ylabel("errore sul picco R, mediana per soggetto (ms)")
    bx.legend(frameon=False, fontsize=8, loc="upper left")
    bx.set_title("B · Errore sul picco R per soggetto (validazione, 12 soggetti mai visti)", loc="left",
                 fontsize=10, fontweight="bold")

    cx = fig.add_subplot(gs[:, 1])
    models = [("nessun EEG", "cw7", "0.0", C_NONE), ("rete SubjectEncoder\n(guida 1)", "enc", "1.0", C_ENC),
              ("decoder lineare\nunico (guida 2)", "pool", "2.0", C_POOL), ("oracle con ECG\n(guida 1)", "orc", "1.0", C_OR),
              ("CW-7, solo EEG\n(guida 3)", "cw7", "3.0", C_CW7)]
    vals = [np.median([med(k, s, c) for s in val]) for _, k, c, _ in models]
    fr = [np.mean([f50(k, s, c) for s in val]) * 100 for _, k, c, _ in models]
    y = np.arange(len(models))
    cx.barh(y, vals, color=[m[3] for m in models], height=0.6)
    for yi, v, f in zip(y, vals, fr):
        cx.text(v + 3, yi, f"{v:.0f} ms\n{f:.0f}% battiti ≤ 50 ms", va="center", fontsize=8.5)
    cx.set_yticks(y, [m[0] for m in models], fontsize=8.5)
    cx.invert_yaxis()
    cx.set_xlim(0, 260)
    cx.set_xlabel("errore sul picco R (ms)\nmediana sui 12 soggetti delle mediane per soggetto")
    cx.set_title("C · Un numero per modello\n(VALIDAZIONE — il test non è ancora aperto)", loc="left",
                 fontsize=10, fontweight="bold")
    fig.text(0.5, 0.01, "Guida = scala di classifier-free guidance scelta sulla validazione con la regola fissata; "
             "il decoder lineare non è ancora stato provato con guida 3 (confronto da completare prima del test).",
             ha="center", fontsize=8, style="italic")
    out = os.path.join(ROOT, "eda_output/cw7/confronto_per_soggetto.png")
    fig.savefig(out, dpi=250, bbox_inches="tight", facecolor="white")
    print("saved", out)
    for (lab, *_), v, f in zip(models, vals, fr):
        print(f"{lab.replace(chr(10), ' '):<35} {v:6.1f} ms  {f:4.0f}% <=50ms")


if __name__ == "__main__":
    main()
