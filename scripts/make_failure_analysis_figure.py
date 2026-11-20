"""Figure (Italian): why some unseen subjects fail — one row per subject (12 validation + 12 test), post hoc.

Columns: case and R-peak error (oracle / pooled / CW-7); per-beat SNR of CW-7's ŷ; residual lag (best lag of
corr(ŷ, ECG) and latency of the R-locked ŷ average); cardiac field strength in the EEG (SNR); similarity of the
field map with the training template; group / set. Bottom: R-locked ŷ for a working (P047) and a failing (P010)
subject, average and single beats.

Inputs: cluster_results/failure_analysis/{failure_analysis.json, beat_snr.json, beat_examples.npz}.
Usage: python3 scripts/make_failure_analysis_figure.py
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "cluster_results/failure_analysis")
FS = 500
CASES = [("both", "funziona\n(oracle e decoder unico)", "#009E73"),
         ("shared_only", "solo decoder unico", "#56B4E9"),
         ("oracle_only", "solo oracle\n(con ECG)", "#E69F00"),
         ("neither", "nessuno dei due", "#D55E00")]
CCOL = {c: col for c, _, col in CASES}
MCOL = {"oracle": "#E69F00", "pooled": "#56B4E9", "cw7": "#0072B2"}


def main():
    fa = json.load(open(os.path.join(D, "failure_analysis.json")))
    R, S = fa["rows"], fa["summary"]
    bs = json.load(open(os.path.join(D, "beat_snr.json")))
    snr, bsum = bs["beat_snr"], bs["summary"]
    ex = np.load(os.path.join(D, "beat_examples.npz"))
    order = sorted(R, key=lambda s: ([c for c, _, _ in CASES].index(R[s]["case"]), R[s]["err_cw7_ms"]))
    y = np.arange(len(order))

    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(16, 13.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[3.2, 1], width_ratios=[1.6, 1.15, 1, 1, 1, 0.55],
                          hspace=0.24, wspace=0.16)
    axes = [fig.add_subplot(gs[0, i]) for i in range(6)]
    for ax in axes:
        ax.set_ylim(len(order) - 0.5, -0.5)
        for i, s in enumerate(order):
            ax.axhspan(i - 0.5, i + 0.5, color=CCOL[R[s]["case"]], alpha=0.07, lw=0)
        ax.grid(axis="x", color="#EEEEEE", lw=0.6)
    for ax in axes[1:]:
        ax.set_yticks([])

    a = axes[0]
    for k, (v, lab, mk) in enumerate([("oracle", "oracle (con ECG)", "D"), ("pooled", "decoder lineare", "s"),
                                       ("cw7", "CW-7", "o")]):
        a.scatter([R[s][f"err_{v}_ms"] for s in order], y + (k - 1) * 0.22, color=MCOL[v], marker=mk,
                  s=26 if v != "cw7" else 40, label=lab, zorder=3, edgecolor="black" if v == "cw7" else "white", lw=0.4)
    a.axvspan(2, 15, color="#009E73", alpha=0.10)
    a.axvline(50, color="#777777", ls=":", lw=0.8)
    a.set_xscale("log"); a.set_xlim(3, 300)
    a.set_xticks([4, 15, 50, 150], ["4", "15", "50", "150"])
    a.set_yticks(y, [f"{s}  ({'val' if R[s]['set'] == 'val' else 'test'})" for s in order])
    for t, s in zip(a.get_yticklabels(), order):
        t.set_color(CCOL[R[s]["case"]]); t.set_fontweight("bold")
    a.set_xlabel("errore sul picco R (ms, mediana)")
    a.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=7.5, loc="upper right")
    a.set_title("① caso ed errore", loc="left", fontweight="bold")

    b = axes[1]
    b.barh(y, [snr[s] for s in order], color=[CCOL[R[s]["case"]] for s in order], height=0.65)
    b.axvline(0.95, color="black", ls="--", lw=0.9)
    b.set_xlabel("SNR del singolo battito in ŷ (CW-7)")
    b.set_title(f"② il battito emerge?\nAUC {bsum['auc_works_vs_fails']:.2f} · ρ {bsum['spearman_rho_vs_cw7_err']:.2f}",
                loc="left", fontweight="bold")

    c = axes[2]
    c.scatter([R[s]["cond_cw7"]["lag_best_ms"] for s in order], y - 0.12, color="#0072B2", s=22,
              label="max corr.\nŷ–ECG")
    c.scatter([R[s]["cond_cw7"]["rlocked_peak_latency_ms"] for s in order], y + 0.12, color="#CC79A7", marker="^",
              s=22, label="picco della\nmedia di ŷ")
    c.axvspan(-10, 10, color="#999999", alpha=0.12)
    c.set_xlim(-60, 90)
    c.set_xlabel("ms rispetto al picco R")
    c.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.8, loc="upper right")
    c.set_title("③ sfasamento\nresiduo?", loc="left", fontweight="bold")

    d = axes[3]
    d.barh(y, [R[s]["field"]["field_snr"] for s in order], color=[CCOL[R[s]["case"]] for s in order], height=0.65)
    cv = S["covariates"]["field_snr"]
    d.set_xlabel("campo cardiaco\nnell'EEG (SNR)")
    d.set_title(f"④ quanto è forte?\nAUC {cv['auc_works_vs_fails']:.2f} · ρ {cv['spearman_rho_vs_cw7_err']:.2f}",
                loc="left", fontweight="bold")

    e = axes[4]
    e.scatter([R[s]["field"]["map_cos_template"] for s in order], y, color=[CCOL[R[s]["case"]] for s in order],
              s=30, edgecolor="black", lw=0.3)
    e.set_xlim(0.6, 1.0)
    cv = S["covariates"]["map_cos_template"]
    e.set_xlabel("similarità con la mappa\nmedia del training")
    e.set_title(f"⑤ dove sta?\nAUC {cv['auc_works_vs_fails']:.2f} · ρ {cv['spearman_rho_vs_cw7_err']:.2f}",
                loc="left", fontweight="bold")

    f = axes[5]
    f.set_xlim(0, 1); f.set_xticks([])
    for i, s in enumerate(order):
        g = R[s]["group"]
        f.text(0.05, i, "D" if g == "depressed" else "C", va="center", fontsize=8,
               color="#D55E00" if g == "depressed" else "#444444", fontweight="bold")
        f.text(0.4, i, f"{R[s]['field']['rel_alpha_post']:.2f}", va="center", fontsize=7.5, color="#555555")
    f.set_title("gruppo · alfa", loc="left", fontweight="bold")
    f.set_xlabel("D = depresso\nC = controllo")

    for k, (s, title) in enumerate([("P047", "P047 · funziona (errore 8 ms)"), ("P010", "P010 · fallisce (errore 145 ms)")]):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        t = (np.arange(ex[f"{s}/avg"].shape[0]) - (ex[f"{s}/avg"].shape[0] // 2)) / FS * 1000
        for bt in ex[f"{s}/beats"]:
            ax.plot(t, bt, color="#999999", lw=0.4, alpha=0.5)
        ax.axvline(0, color="#D55E00", ls=":", lw=1)
        ax.set_ylim(-6, 10); ax.set_xlim(-400, 400)
        ax.set_xlabel("ms rispetto al picco R vero")
        ax.set_ylabel("ŷ (unità standard)")
        avg = ex[f"{s}/avg"]
        k = 8.0 / np.abs(avg).max()
        ax.plot(t, avg * k, color="#0072B2", lw=1.8, label=f"media su tutti i battiti (× {k:.0f})")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        ax.set_title(f"{title} — SNR battito {snr[s]:.2f}\ngrigio = 40 battiti singoli; la media ha il picco sul "
                     f"battito in entrambi", loc="left", fontweight="bold", fontsize=9)

    tx = fig.add_subplot(gs[1, 4:]); tx.axis("off")
    cases = S["cases"]
    tx.text(0, 1.0, "Cosa dice", fontweight="bold", fontsize=10, va="top")
    lines = [f"• {len(cases['both'])}/24 funzionano, {len(cases['oracle_only'])} solo con l'oracle,",
             f"  {len(cases['neither'])} con nessuno, 1 solo col decoder unico (P046)",
             "• nessuno sfasamento residuo: in tutti i 24 soggetti",
             "  la componente cardiaca di ŷ è sul picco R (± 8 ms)",
             "• il segnale c'è in media anche in chi fallisce,",
             "  ma il singolo battito non emerge (SNR < 1)",
             "• la posizione sullo scalpo non conta; la forza sì,",
             "  ma solo in parte (sovrapposizioni)",
             "• gruppo, alfa, frequenza cardiaca: nessun effetto",
             "  chiaro (24 soggetti)"]
    for i, l in enumerate(lines):
        tx.text(0, 0.86 - i * 0.095, l, fontsize=8.3, va="top")

    fig.text(0.5, 0.06, "Analisi a posteriori su 12 soggetti di validazione + 12 di test (il test è solo descritto, "
             "nessuna scelta). «Funziona» = errore mediano ≤ 50 ms. Colonna ② definita dopo aver visto le altre "
             "(esplorativa).", ha="center", fontsize=8, style="italic")
    out = os.path.join(ROOT, "eda_output/failure_analysis/analisi_soggetti.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
