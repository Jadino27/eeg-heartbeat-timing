"""Rhythm tracker results (Italian figure + console): fit, rescued chance subjects, gain vs per-beat d′, examples.

Inputs: cluster_results/rhythm/{fit.json, step1.json, decision_tracker.json, examples.npz},
cluster_results/failure_analysis/beat_snr.json. If the run stopped at the fit (NO-GO), only panel A is drawn.
Usage: python3 scripts/rhythm_summary.py
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "cluster_results/rhythm")
CHANCE = ("P010", "P014", "P030", "P065", "P067")
FS = 500


def main():
    fit = json.load(open(os.path.join(D, "fit.json")))
    dec_path = os.path.join(D, "decision_tracker.json")
    has_gen = os.path.exists(dec_path)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(15, 9 if has_gen else 4.5))
    gs = fig.add_gridspec(2 if has_gen else 1, 3, hspace=0.45, wspace=0.28)

    a = fig.add_subplot(gs[0, 0])
    names = ["CW-7 (ŷ)", "pettine", "inseguitore"]
    vals = [fit["baseline_score"], fit["comb"]["final_score"], fit["tracker"]["final_score"]]
    a.bar(range(3), vals, color=["#0072B2", "#999999", "#009E73"])
    for i, (v, g) in enumerate(zip(vals, [None, fit["comb"]["cv_gain_pp"], fit["tracker"]["cv_gain_pp"]])):
        a.text(i, v + 0.8, f"{v:.1f} %" + ("" if g is None else f"\nCV {g:+.1f} pt"), ha="center", fontsize=8.5)
    a.set_xticks(range(3), names)
    a.set_ylabel("ŷ: battiti ≤ 50 ms (%)\n45 soggetti di training, ŷ in cross-fitting")
    t = fit["tracker"]["final"]
    a.set_title(f"A · Stima dei parametri\ns = {t['s']}, μ = {t['mu']}, ε = {t['eps']}", loc="left", fontweight="bold")
    print("fit:", json.dumps({k: fit[k]["cv_gain_pp"] for k in ("tracker", "comb")}), "final", t)

    if has_gen:
        dec = json.load(open(dec_path))
        new, ref = dec["step2"]["new"]["per_subject_median_ms"], dec["step2"]["cw7"]["per_subject_median_ms"]
        snr = json.load(open(os.path.join(ROOT, "cluster_results/failure_analysis/beat_snr.json")))["beat_snr"]
        sids = sorted(new, key=lambda s: ref[s])
        b = fig.add_subplot(gs[0, 1:])
        x = np.arange(len(sids))
        b.scatter(x - 0.1, [ref[s] for s in sids], color="#0072B2", label="CW-7", s=36)
        b.scatter(x + 0.1, [new[s] for s in sids], color="#009E73", marker="D", label="CW-7 + inseguitore", s=36)
        b.axhspan(2, 15, color="#009E73", alpha=0.1)
        b.set_yscale("log"); b.set_ylim(3, 300)
        b.set_xticks(x, [s + (" *" if s in CHANCE else "") for s in sids], fontsize=8)
        b.set_ylabel("errore sul picco R, mediana (ms)")
        b.legend(frameon=False, fontsize=8)
        rescued = [s for s in CHANCE if new[s] <= 50]
        st = dec["step2"]["new"]
        b.set_title(f"B · Validazione (guida {dec['decision']['cfg']}): {st['pct50']:.1f} % battiti ≤ 50 ms, "
                    f"{st['n_floor']}/12 ≤ 15 ms — adottato: {'sì' if dec['decision']['adopted'] else 'no'}\n"
                    f"* = al caso con CW-7; recuperati sotto 50 ms: {len(rescued)}/5 {', '.join(rescued) or '(nessuno)'}", loc="left", fontweight="bold")
        c = fig.add_subplot(gs[1, 0])
        gain = {s: np.log(ref[s]) - np.log(new[s]) for s in sids}
        c.scatter([snr[s] for s in sids], [gain[s] for s in sids], color="#009E73")
        for s in sids:
            c.annotate(s, (snr[s], gain[s]), fontsize=7, xytext=(3, 2), textcoords="offset points")
        c.axhline(0, color="#999999", lw=0.8)
        rho = spearmanr([snr[s] for s in sids], [gain[s] for s in sids])
        c.set_xlabel("SNR del singolo battito in ŷ (CW-7)")
        c.set_ylabel("guadagno = log(errore CW-7 / errore nuovo)")
        c.set_title(f"C · Chi ne beneficia? ρ = {rho.statistic:.2f}", loc="left", fontweight="bold")
        ex = np.load(os.path.join(D, "examples.npz"))
        for k, sid in enumerate(("P010", "P047")):
            ax = fig.add_subplot(gs[1, 1 + k])
            tt = np.arange(len(ex[f"cw7/{sid}/cond"])) / FS
            ax.plot(tt, ex[f"cw7/{sid}/cond"], color="#0072B2", lw=0.8, label="ŷ (CW-7)")
            ax.plot(tt, ex[f"tracker/{sid}/cond"] - 12, color="#009E73", lw=0.8, label="ŷ′ (inseguitore) − 12")
            for r in ex[f"{sid}/rpeaks"]:
                ax.axvline(r / FS, color="#D55E00", ls=":", lw=0.8)
            ax.set_yticks([]); ax.set_xlabel("tempo (s)")
            ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
            note = ("\nl'inseguitore tiene un battito sì e uno no (metà frequenza)" if sid == "P010" else
                    "\nbattiti forti: ŷ′ conserva i picchi e azzera il fondo")
            ax.set_title(f"{'D' if k == 0 else 'E'} · {sid}: errore {ref[sid]:.0f} → {new[sid]:.0f} ms{note}",
                         loc="left", fontweight="bold", pad=22, fontsize=9)
        print("rescued", rescued, "spearman gain vs d′", rho)
    out = os.path.join(ROOT, "eda_output/rhythm/inseguitore_ritmo.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
