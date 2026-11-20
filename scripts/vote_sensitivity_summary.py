"""Summary of the vote-threshold sensitivity (spec 2026-10-26): grid tables, break-even cost, nested (τ, k) selection
per cost ratio c, and two Italian figures. Reads <root>/{cw7,linear}/results.json (counts only), writes
<root>/summary.json and the figures.

Usage (local): python3 scripts/vote_sensitivity.py --stage summary
"""

import json
import math
import os
import warnings
from collections import Counter

import numpy as np
from scipy.stats import t as student_t, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from src.evaluation.vote_cost import break_even, cost, nested_select

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COSTS = (1.0, 1.5, 2.0, 3.0, 5.0)
C_FINE = np.round(np.arange(1.0, 5.01, 0.1), 2)
LABEL = {"cw7": "CW-7 + inseguitore (5 modelli della cross-validazione)",
         "linear": "decoder lineare + inseguitore (Leave-One-Subject-Out, 10 ripetizioni)"}
K_COL = {3: "#009E73", 4: "#E69F00", 5: "#CC79A7"}


def _ci(v):
    """Mean and 95 % Student-t confidence interval over subjects, ignoring non-finite values.

    Parameters
    ----------
    v : array-like
        One value per subject.

    Returns
    -------
    dict
        mean, ci95 ([low, high]) and n (finite values used); mean/ci95 are NaN when there are no finite values.
    """
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "n": 0}
    m = float(v.mean())
    h = float(student_t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
    return {"mean": m, "ci95": [m - h, m + h], "n": int(v.size)}


def _rate(cnt, what):
    """Rate from a counts dictionary.

    Parameters
    ----------
    cnt : dict
        Counts N, A, C, W, S.
    what : str
        "coverage" (A/N), "acc50" (C/A, NaN if A = 0), "correct_all" (C/N) or "error" ((W+S)/N).

    Returns
    -------
    float
    """
    if what == "coverage":
        return cnt["A"] / cnt["N"]
    if what == "acc50":
        return cnt["C"] / cnt["A"] if cnt["A"] else float("nan")
    if what == "correct_all":
        return cnt["C"] / cnt["N"]
    if what == "error":
        return (cnt["W"] + cnt["S"]) / cnt["N"]
    raise ValueError(what)


def _best(mean_cost, mean_cov, taus):
    """Index of the best configuration: lowest cost, then larger coverage, then smaller tau, then lower index.

    Same tie-break as src.evaluation.vote_cost.nested_select.

    Parameters
    ----------
    mean_cost, mean_cov, taus : array-like
        Per configuration.

    Returns
    -------
    int
    """
    taus = np.asarray(taus, dtype=float)
    order = np.lexsort((np.arange(len(taus)), taus, -np.asarray(mean_cov, dtype=float),
                        np.round(np.asarray(mean_cost, dtype=float), 12)))
    return int(order[0])


def _crossing(c, d):
    """Break-even cost ratio from the curve d(c) = cost(single) - cost(ensemble) (d > 0: ensemble cheaper).

    Parameters
    ----------
    c, d : array-like
        Increasing cost ratios and the difference at each.

    Returns
    -------
    dict
        value: first c where d goes from <= 0 to > 0 (linear interpolation), None if censored;
        censored: None, "le_min" (d > 0 already at the smallest c) or "none" (d is never > 0);
        all_crossings: interpolated c of every sign change of d > 0 (up or down).
    """
    c, d = np.asarray(c, dtype=float), np.asarray(d, dtype=float)
    pos = d > 0
    allc = [float(c[i] + (c[i + 1] - c[i]) * (-d[i]) / (d[i + 1] - d[i])) for i in np.where(pos[:-1] != pos[1:])[0]]
    if pos[0]:
        return {"value": None, "censored": "le_min", "all_crossings": allc}
    if not pos.any():
        return {"value": None, "censored": "none", "all_crossings": allc}
    i = int(np.where(~pos[:-1] & pos[1:])[0][0])
    return {"value": float(c[i] + (c[i + 1] - c[i]) * (-d[i]) / (d[i + 1] - d[i])), "censored": None,
            "all_crossings": allc}


def _break_even_subject_means(ens_cov, ens_err, ref_cov, ref_err):
    """Break-even c of the subject-mean rates (cost is linear in c, so the mean cost is a cost of the mean rates).

    Builds pseudo counts with N = 1, A = mean coverage, W = mean error rate (W+S)/N, C = S = 0, which give exactly
    the abstention rate 1 - coverage and the error rate that break_even uses.

    Parameters
    ----------
    ens_cov, ens_err, ref_cov, ref_err : float
        Mean coverage and mean (W+S)/N of the ensemble configuration and of the single model.

    Returns
    -------
    float
        As src.evaluation.vote_cost.break_even.
    """
    return break_even({"N": 1, "A": ens_cov, "C": 0, "W": ens_err, "S": 0},
                      {"N": 1, "A": ref_cov, "C": 0, "W": ref_err, "S": 0})


def subject_tables(res):
    """Per subject and configuration: mean over repetitions of rates, costs and break-even.

    Parameters
    ----------
    res : dict
        Content of a results.json (counts only).

    Returns
    -------
    tuple
        sids, cfgs ("tau|k" keys), taus, tab (subject -> dict of arrays over configurations: coverage, acc50,
        correct_all, error, cost_<c> for c in C_FINE, break_even (nanmedian over repetitions, NaN if all NaN), and
        "ref": the single-model rates and costs).
    """
    S = res["subjects"]
    sids = sorted(S)
    cfgs = list(S[sids[0]]["reps"][0])
    taus = [float(c.split("|")[0]) for c in cfgs]
    tab = {}
    for s in sids:
        reps = S[s]["reps"]
        t = {m: np.array([np.nanmean([_rate(r[c], m) for r in reps]) if m != "acc50"
                          or any(r[c]["A"] for r in reps) else np.nan for c in cfgs])
             for m in ("coverage", "acc50", "correct_all", "error")}
        for c in C_FINE:
            t[f"cost_{c:.1f}"] = np.array([np.mean([cost(r[cf], c) for r in reps]) for cf in cfgs])
        ref = S[s]["reference"]
        t["ref"] = {m: _rate(ref, m) for m in ("coverage", "acc50", "correct_all", "error")}
        t["ref"].update({f"cost_{c:.1f}": cost(ref, c) for c in C_FINE})
        be = np.array([[break_even(r[cf], ref) for r in reps] for cf in cfgs], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN row -> NaN, by design
            t["break_even"] = np.nanmedian(be, axis=1)
        tab[s] = t
    return sids, cfgs, taus, tab


def summarise_kind(res):
    """Grid tables, single-model reference, nested selection per cost ratio and nested break-even for one ensemble.

    Parameters
    ----------
    res : dict
        Content of a results.json.

    Returns
    -------
    dict
        See run_summary for the schema.
    """
    sids, cfgs, taus, tab = subject_tables(res)
    out = {"grid": {}, "reference": {}, "nested": {}, "nested_fine": {}}
    ref_cov = float(np.mean([tab[s]["ref"]["coverage"] for s in sids]))
    ref_err = float(np.mean([tab[s]["ref"]["error"] for s in sids]))
    for j, cf in enumerate(cfgs):
        g = {m: _ci([100 * tab[s][m][j] for s in sids]) for m in ("coverage", "acc50", "correct_all")}
        g.update({f"cost_{c:.1f}": _ci([tab[s][f"cost_{c:.1f}"][j] for s in sids]) for c in COSTS})
        be = np.array([tab[s]["break_even"][j] for s in sids])
        ok = be[~np.isnan(be)]
        g["break_even_median"] = float(np.median(ok)) if ok.size else float("nan")
        g["break_even_n_nan"] = int(np.isnan(be).sum())
        g["break_even_n_inf"] = int(np.isinf(be).sum())
        g["break_even_subject_means"] = float(_break_even_subject_means(
            float(np.mean([tab[s]["coverage"][j] for s in sids])), float(np.mean([tab[s]["error"][j] for s in sids])),
            ref_cov, ref_err))
        out["grid"][cf] = g
    out["reference"] = {m: _ci([100 * tab[s]["ref"][m] for s in sids]) for m in ("coverage", "acc50", "correct_all")}
    out["reference"].update({f"cost_{c:.1f}": _ci([tab[s]["ref"][f"cost_{c:.1f}"] for s in sids]) for c in COSTS})
    for c in C_FINE:
        key = f"cost_{c:.1f}"
        choice = nested_select({s: tab[s][key] for s in sids}, {s: tab[s]["coverage"] for s in sids}, taus)
        ens = np.array([tab[s][key][choice[s]] for s in sids])
        ref = np.array([tab[s]["ref"][key] for s in sids])
        opt = _best(np.mean([tab[s][key] for s in sids], 0), np.mean([tab[s]["coverage"] for s in sids], 0), taus)
        rec = {"ensemble": _ci(ens), "single": _ci(ref), "diff": _ci(ref - ens),
               "ensemble_better": int((ens < ref).sum()), "n": len(sids),
               "wilcoxon_p": float(wilcoxon(ref, ens).pvalue) if np.any(ref != ens) else 1.0,
               "selected": {k: int(v) for k, v in Counter(cfgs[choice[s]] for s in sids).items()},
               "optimistic_all_subjects": cfgs[opt]}
        out["nested_fine"][key[5:]] = {k: rec[k] for k in ("ensemble", "single")}
        if np.isclose(c, COSTS).any():
            out["nested"][f"{c:.1f}"] = rec
    d = np.array([out["nested_fine"][f"{c:.1f}"]["single"]["mean"] - out["nested_fine"][f"{c:.1f}"]["ensemble"]["mean"]
                  for c in C_FINE])
    out["break_even_nested"] = _crossing(C_FINE, d)
    return out


def _clean(o):
    """Recursively make a structure strict-JSON: inf -> "inf", -inf -> "-inf", NaN -> None."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None if math.isnan(o) else ("inf" if o > 0 else "-inf")
    return o


def _comma(ax):
    """Decimal commas on the tick labels of both axes."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)


def fig_coverage(S, fig_dir):
    """Figure 1: accuracy of the answers vs coverage for each k, tau along the curves, single model as a square.

    Parameters
    ----------
    S : dict
        Output of summarise_kind per kind ("cw7", "linear").
    fig_dir : str
        Output directory.

    Returns
    -------
    str
        Path of the PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, kind in zip(axes, ("cw7", "linear")):
        o = S[kind]
        ks = sorted({int(cf.split("|")[1]) for cf in o["grid"]})
        curves = {}
        for k in ks:
            cfs = sorted([cf for cf in o["grid"] if int(cf.split("|")[1]) == k], key=lambda x: float(x.split("|")[0]))
            x = [o["grid"][cf]["coverage"]["mean"] for cf in cfs]
            y = [o["grid"][cf]["acc50"]["mean"] for cf in cfs]
            curves[k] = (cfs, x, y)
            ax.plot(x, y, "-o", ms=3.5, color=K_COL.get(k, "#555555"), label=f"voto ≥ {k}/5", zorder=3)
        r = o["reference"]
        ax.scatter([r["coverage"]["mean"]], [r["acc50"]["mean"]], marker="s", s=60, color="#0072B2", edgecolor="black",
                   zorder=7, label="un solo modello, senza voto")
        ax.set_title(LABEL[kind], loc="left", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("copertura: battiti veri con una risposta (%)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        _comma(ax)
        ax.margins(0.08)
        ax.autoscale_view()
        placed = [ax.transData.transform((r["coverage"]["mean"], r["acc50"]["mean"]))]
        # tau labels on the k=3 curve (5, 20, 100, 200 ms); on the other curves only the endpoints, if free
        for k in ks:
            cfs, x, y = curves[k]
            if k == ks[0]:
                pick = [i for i, cf in enumerate(cfs) if float(cf.split("|")[0]) in (5, 20, 100, 200)]
            else:
                pick = [0, len(cfs) - 1]
            for i in pick:
                if not (np.isfinite(x[i]) and np.isfinite(y[i])):
                    continue
                xy = ax.transData.transform((x[i], y[i]))
                if any(np.hypot(*(xy - q)) < 30 for q in placed):
                    continue
                placed.append(xy)
                ax.annotate(f"{cfs[i].split('|')[0]} ms", (x[i], y[i]), xytext=(4, 3), textcoords="offset points",
                            fontsize=7, color=K_COL.get(k, "#555555"), zorder=6,
                            bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
    axes[0].set_ylabel("risposte entro 50 ms dal picco R (%)\nmedia sui soggetti")
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Sensibilità del voto alla soglia τ e al numero minimo di modelli concordi", x=0.01, ha="left",
                 fontweight="bold")
    path = os.path.join(fig_dir, "sensibilita_soglia_copertura.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def fig_cost(S, fig_dir):
    """Figure 2: nested cost per true beat vs cost ratio c, single model vs ensemble, with break-even.

    Parameters
    ----------
    S : dict
        Output of summarise_kind per kind.
    fig_dir : str
        Output directory.

    Returns
    -------
    str
        Path of the PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, kind in zip(axes, ("cw7", "linear")):
        o = S[kind]
        for who, col, lab in (("single", "#0072B2", "un solo modello"),
                              ("ensemble", "#009E73", "ensemble, (τ, k) scelti sugli altri soggetti")):
            m = np.array([o["nested_fine"][f"{c:.1f}"][who]["mean"] for c in C_FINE])
            lo = np.array([o["nested_fine"][f"{c:.1f}"][who]["ci95"][0] for c in C_FINE])
            hi = np.array([o["nested_fine"][f"{c:.1f}"][who]["ci95"][1] for c in C_FINE])
            ax.plot(C_FINE, m, color=col, label=lab)
            ax.fill_between(C_FINE, lo, hi, color=col, alpha=0.15)
        ax.margins(y=0.08)
        be = o["break_even_nested"]
        if be["censored"] is None:
            ax.axvline(be["value"], color="#555555", ls="--", lw=1)
            ax.text(be["value"], ax.get_ylim()[1] * 0.97, f" pareggio c ≈ {be['value']:.1f}".replace(".", ","),
                    fontsize=8, va="top")
        elif be["censored"] == "le_min":
            ax.text(0.02, 0.97, f"l'ensemble conviene già da c = {C_FINE[0]:g}".replace(".", ","), fontsize=8, va="top",
                    transform=ax.transAxes)
        for c in COSTS:
            sel = o["nested"][f"{c:.1f}"]["selected"]
            tau, k = max(sel, key=sel.get).split("|")
            y = o["nested"][f"{c:.1f}"]["ensemble"]["mean"]
            ax.annotate(f"τ {tau} ms, ≥{k}/5", (c, y), xytext=(0, -14), textcoords="offset points", fontsize=7,
                        ha="left" if c == COSTS[0] else "right" if c == COSTS[-1] else "center", color="#009E73",
                        bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
        ax.set_title(LABEL[kind], loc="left", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("c: quanto pesa una risposta sbagliata rispetto a un «non lo so»")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        _comma(ax)
    axes[0].set_ylabel("costo per battito vero (più basso = meglio)\nmedia sui soggetti, IC 95 %")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Soglia ottimale al variare del costo di un errore", x=0.01, ha="left", fontweight="bold")
    path = os.path.join(fig_dir, "sensibilita_soglia_costo.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def run_summary(root, fig_dir=None):
    """Read <root>/{cw7,linear}/results.json, write <root>/summary.json and the two figures, print a console summary.

    Parameters
    ----------
    root : str
        Directory with cw7/results.json and linear/results.json.
    fig_dir : str, optional
        Figure directory (default eda_output/vote_sensitivity).

    Returns
    -------
    dict
        {kind: summary}. summary.json holds the same content as strict JSON: inf -> the string "inf", NaN -> null.
        Per kind:
        grid["tau|k"]: coverage, acc50, correct_all (% over subjects: mean, ci95, n), cost_<c> for c in COSTS,
          break_even_median (median over subjects of the per-subject break-even, itself the nanmedian over
          repetitions; NaN subjects are dropped, inf kept; NaN/null if all are NaN), break_even_n_nan and
          break_even_n_inf (subjects), break_even_subject_means (break-even of the subject-mean rates).
          Break-even semantics: 0 = ensemble never costlier, inf = never cheaper, NaN = cheaper only for small c.
        reference: the same for the single model (no voting).
        nested["1.0".."5.0"]: ensemble (leave-one-subject-out selected configuration) and single cost, diff
          (= single - ensemble: positive means the ensemble is cheaper), ensemble_better (subjects), n, wilcoxon_p,
          selected (configuration -> number of subjects), optimistic_all_subjects (argmin on all subjects).
        nested_fine["1.0".."5.0" in steps of 0.1]: ensemble and single cost.
        break_even_nested: {value (null if censored), censored (null | "le_min" | "none"), all_crossings}.
    """
    fig_dir = fig_dir or os.path.join(ROOT, "eda_output", "vote_sensitivity")
    os.makedirs(fig_dir, exist_ok=True)
    S = {}
    for kind in ("cw7", "linear"):
        with open(os.path.join(root, kind, "results.json")) as f:
            S[kind] = summarise_kind(json.load(f))
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(_clean(S), f, indent=1, allow_nan=False)
    for kind, o in S.items():
        r = o["reference"]
        print(f"== {kind}: single model coverage {r['coverage']['mean']:.1f} %, acc50 {r['acc50']['mean']:.1f} %, "
              f"correct/all {r['correct_all']['mean']:.1f} %")
        for c, n in o["nested"].items():
            d = n["diff"]
            print(f"  c {c}: nested ensemble cost {n['ensemble']['mean']:.3f} vs single {n['single']['mean']:.3f} "
                  f"(single - ensemble {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]; "
                  f"ensemble better {n['ensemble_better']}/{n['n']}, Wilcoxon p {n['wilcoxon_p']:.1e}); "
                  f"selected {n['selected']}; optimistic {n['optimistic_all_subjects']}")
        be = o["break_even_nested"]
        print(f"  break-even c (nested, subject means): value {be['value']}, censored {be['censored']}, "
              f"all crossings {[round(v, 2) for v in be['all_crossings']]}")
    print("saved", fig_coverage(S, fig_dir), fig_cost(S, fig_dir))
    return S
