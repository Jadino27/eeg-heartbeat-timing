"""Local summary of the risk-coverage analysis: AURC statistics, cost and k points, Italian figure.

Reads <root>/{cw7,linear}/curves.json (written by scripts/risk_coverage.py --stage curves on the cluster) and writes
<root>/summary.json plus eda_output/risk_coverage/rischio_copertura.png
(spec docs/superpowers/specs/2026-10-26-risk-coverage-design.md, sections 3-5).
"""

import json
import os
import sys
import warnings

import numpy as np
from scipy.stats import wilcoxon
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.evaluation.risk_coverage import GRID, curve_on_grid, mean_risk  # noqa: E402
from src.evaluation.vote_cost import cost  # noqa: E402
from vote_sensitivity_summary import LABEL, _ci, _clean, _comma  # noqa: E402

KINDS = ("cw7", "linear")
TAUS = ("20", "50", "100")
PRIMARY_TAU = "50"
COSTS = (1, 2, 3, 5)
KS = (3, 4, 5)
LO = 0.05            # the range starts at 5 % coverage: the first answers make the curve noisy
MIN_RANGE = 0.10     # subjects with a shorter range are skipped
MIN_DEFINED = 0.90   # mean curve plotted where at least this fraction of subjects is defined
BLUE, GREEN = "#0072B2", "#009E73"
POINT_KEYS = ("m", "N", "A", "C", "W", "S")


def _dicts(points, keys=POINT_KEYS):
    """Turn a list of [m, N, A, C, W, S] rows into a list of dicts.

    Parameters
    ----------
    points : list of list
    keys : sequence of str
        Column names.

    Returns
    -------
    list of dict
    """
    return [dict(zip(keys, p)) for p in points]


def _load(root, kind):
    """Load <root>/<kind>/curves.json with the points converted to dicts.

    Parameters
    ----------
    root : str
    kind : str
        "cw7" or "linear".

    Returns
    -------
    dict
        {sid: {"single": [dict], "curves": {tau: [[dict] per repetition]}, "bounds": {tau: [dict] per rep}}}
    """
    with open(os.path.join(root, kind, "curves.json")) as f:
        d = json.load(f)
    keys = tuple(d.get("params", {}).get("point", POINT_KEYS))
    out = {}
    for sid, s in d["subjects"].items():
        out[sid] = {"single": _dicts(s["single"], keys),
                    "curves": {t: [_dicts(r, keys) for r in reps] for t, reps in s["curves"].items()},
                    "bounds": s["bounds"]}
    return out


def _risk(p):
    """Risk (W + S) / (A + S) of one point; NaN if no answer was given."""
    den = p["A"] + p["S"]
    return (p["W"] + p["S"]) / den if den > 0 else float("nan")


def _best_cost_point(points, c):
    """Prefix with minimal cost (first one on ties).

    Parameters
    ----------
    points : list of dict
    c : float

    Returns
    -------
    tuple of float
        coverage, risk, cost of the best prefix.
    """
    best = min(points, key=lambda p: cost(p, c))
    return best["A"] / best["N"], _risk(best), cost(best, c)


def _point_at(points, m):
    """Coverage and risk of the point with prefix size m (NaN, NaN if absent)."""
    for p in points:
        if p["m"] == m:
            return p["A"] / p["N"], _risk(p)
    return float("nan"), float("nan")


def _nanmean(v):
    """Mean ignoring NaN; NaN (no warning) when nothing is finite."""
    v = np.asarray(v, dtype=float)
    return float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")


def _subject_curves(s):
    """Grid curves of one subject.

    Parameters
    ----------
    s : dict
        One entry of _load.

    Returns
    -------
    tuple
        single (len(GRID),), ens {tau: (len(GRID),)} = plain mean over repetitions (NaN if any repetition is NaN).
    """
    single = curve_on_grid(s["single"])
    ens = {t: np.mean([curve_on_grid(r) for r in reps], axis=0) for t, reps in s["curves"].items()}
    return single, ens


def _max_cov(curve):
    """Largest grid coverage with a finite value (NaN if none)."""
    ok = np.isfinite(curve)
    return float(GRID[ok].max()) if ok.any() else float("nan")


def _aurc_primary(curves):
    """Paired AURC of single vs ensemble (tau 50 ms) over [0.05, u_s].

    Parameters
    ----------
    curves : dict
        {sid: (single, ens)}.

    Returns
    -------
    dict
        See run_summary ("aurc_primary").
    """
    sid_ok, single_v, ens_v = [], [], []
    n_skipped = 0
    for sid, (single, ens) in curves.items():
        both = np.isfinite(single) & np.isfinite(ens[PRIMARY_TAU])
        u = float(GRID[both].max()) if both.any() else float("nan")
        if not np.isfinite(u) or u < MIN_RANGE:
            n_skipped += 1
            continue
        a, b = mean_risk(single, LO, u), mean_risk(ens[PRIMARY_TAU], LO, u)
        if not (np.isfinite(a) and np.isfinite(b)):
            n_skipped += 1
            continue
        sid_ok.append(sid); single_v.append(a); ens_v.append(b)
    single_v, ens_v = np.array(single_v), np.array(ens_v)
    diff = single_v - ens_v
    if diff.size and np.any(diff != 0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = float(wilcoxon(diff).pvalue)
    else:
        p = 1.0
    return {"single": _ci(single_v), "ensemble": _ci(ens_v), "diff": _ci(diff),
            "ensemble_better": int((diff > 0).sum()), "wilcoxon_p": p, "n": int(diff.size),
            "n_skipped": n_skipped, "per_subject": dict(zip(sid_ok, [{"single": float(a), "ensemble": float(b)}
                                                                     for a, b in zip(single_v, ens_v)]))}


def _aurc_own(curves):
    """AURC of each system over [0.05, its own maximum coverage].

    Parameters
    ----------
    curves : dict
        {sid: (single, ens)}.

    Returns
    -------
    dict
        {"single": ci, "ensemble": {tau: ci}, "n_skipped": {system: int}}
    """
    systems = {"single": lambda c: c[0], **{t: (lambda c, t=t: c[1][t]) for t in TAUS}}
    res, skipped = {}, {}
    for name, get in systems.items():
        vals = []
        for single, ens in curves.values():
            cur = get((single, ens))
            u = _max_cov(cur)
            vals.append(mean_risk(cur, LO, u) if np.isfinite(u) and u >= MIN_RANGE else float("nan"))
        res[name] = _ci(vals)
        skipped[name] = int(np.sum(~np.isfinite(vals)))
    return {"single": res["single"], "ensemble": {t: res[t] for t in TAUS}, "n_skipped": skipped}


def _cost_points(data):
    """Descriptive cost-optimal prefixes, per subject then averaged over subjects.

    Parameters
    ----------
    data : dict
        _load output.

    Returns
    -------
    dict
        {"c": {"single"|"ensemble": {coverage, risk, cost}}} (means over subjects; ensemble: tau 50 ms, mean over
        repetitions within a subject).
    """
    out = {}
    for c in COSTS:
        row = {}
        for name in ("single", "ensemble"):
            per_subj = []
            for s in data.values():
                runs = [s["single"]] if name == "single" else s["curves"][PRIMARY_TAU]
                per_subj.append(np.array([_best_cost_point(r, c) for r in runs], dtype=float).mean(axis=0))
            m = np.array([[x if np.isfinite(x) else np.nan for x in p] for p in per_subj])
            row[name] = {"coverage": _nanmean(m[:, 0]), "risk": _nanmean(m[:, 1]), "cost": _nanmean(m[:, 2])}
        out[str(c)] = row
    return out


def _k_points(data):
    """Ensemble (tau 50 ms) points at the n >= k boundaries, mean over repetitions then over subjects.

    Parameters
    ----------
    data : dict

    Returns
    -------
    dict
        {"k": {coverage, risk}}
    """
    out = {}
    for k in KS:
        per_subj = []
        for s in data.values():
            pts = [_point_at(r, b[str(k)]) if str(k) in b else (float("nan"), float("nan"))
                   for r, b in zip(s["curves"][PRIMARY_TAU], s["bounds"][PRIMARY_TAU])]
            per_subj.append(np.mean(pts, axis=0))
        m = np.array(per_subj)
        out[str(k)] = {"coverage": _nanmean(m[:, 0]), "risk": _nanmean(m[:, 1])}
    return out


def _mean_curve(curve_list):
    """Mean over subjects at each grid value, kept only where at least 90 % of the subjects are defined.

    Parameters
    ----------
    curve_list : list of numpy.ndarray

    Returns
    -------
    list of float or None
        One per grid value; None where undefined.
    """
    a = np.array(curve_list)
    frac = np.isfinite(a).mean(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = np.nanmean(a, axis=0)
    return [float(v) if f >= MIN_DEFINED - 1e-12 and np.isfinite(v) else None for v, f in zip(m, frac)]


def summarise_kind(data):
    """Full summary of one decoder.

    Parameters
    ----------
    data : dict
        _load output.

    Returns
    -------
    dict
        See run_summary.
    """
    curves = {sid: _subject_curves(s) for sid, s in data.items()}
    mean_curves = {"single": _mean_curve([c[0] for c in curves.values()])}
    for t in TAUS:
        mean_curves[t] = _mean_curve([c[1][t] for c in curves.values()])
    return {"n_subjects": len(data), "aurc_primary": _aurc_primary(curves), "aurc_own_range": _aurc_own(curves),
            "cost_points": _cost_points(data), "k_points": _k_points(data), "mean_curves": mean_curves}


def _fmt(x, d=2):
    """Number with a decimal comma."""
    return f"{x:.{d}f}".replace(".", ",")


def _plot_kind(ax, kind, S):
    """Draw one panel (risk vs coverage, in %).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    kind : str
    S : dict
        summarise_kind output for this kind.
    """
    mc = S["mean_curves"]

    def xy(key):
        pts = [(100 * g, 100 * v) for g, v in zip(GRID, mc[key]) if v is not None]
        return np.array(pts).T if pts else (np.array([]), np.array([]))

    for t in ("20", "100"):
        x, y = xy(t)
        ax.plot(x, y, color=GREEN, lw=0.9, ls="--", alpha=0.85, label=f"voto, τ$_r$ = {t} ms")
        if len(x):
            ax.annotate(f"{t} ms", (x[-1], y[-1]), xytext=(3, 3), textcoords="offset points", fontsize=7,
                        color=GREEN, ha="right" if t == "20" else "left", va="bottom")
    x, y = xy(PRIMARY_TAU)
    ap = S["aurc_primary"]
    lo, hi = ap["ensemble"]["ci95"]
    ax.plot(x, y, color=GREEN, lw=2.2,
            label=f"voto, τ$_r$ = 50 ms: AURC {_fmt(ap['ensemble']['mean'])} [{_fmt(lo)}–{_fmt(hi)}]")
    x, y = xy("single")
    lo, hi = ap["single"]["ci95"]
    ax.plot(x, y, color=BLUE, lw=2.2,
            label=f"modello singolo: AURC {_fmt(ap['single']['mean'])} [{_fmt(lo)}–{_fmt(hi)}]")
    # n >= k points on the ensemble curve (labels just below the curve, on a white box)
    offs = {3: (-2, -15), 4: (-2, -15), 5: (-8, -15)}
    for k in KS:
        p = S["k_points"][str(k)]
        if np.isfinite(p["coverage"]) and np.isfinite(p["risk"]):
            ax.plot(100 * p["coverage"], 100 * p["risk"], "o", ms=6, mfc="white", mec=GREEN, mew=1.6, zorder=5)
            ax.annotate(f"≥{k}/5", (100 * p["coverage"], 100 * p["risk"]), xytext=offs[k],
                        textcoords="offset points", fontsize=7.5, color=GREEN, ha="center", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    # c-optimal points, both systems; ensemble labels to the lower right, single to the upper left
    for name, col, off, ha in (("ensemble", GREEN, (6, -11), "left"), ("single", BLUE, (-6, 7), "right")):
        for c in COSTS:
            p = S["cost_points"][str(c)][name]
            if np.isfinite(p["coverage"]) and np.isfinite(p["risk"]):
                ax.plot(100 * p["coverage"], 100 * p["risk"], "D", ms=4.5, color=col, zorder=5)
                ax.annotate(f"c={c}", (100 * p["coverage"], 100 * p["risk"]), xytext=off, textcoords="offset points",
                            fontsize=7, color=col, ha=ha, zorder=6)
    ax.plot([], [], "o", ms=6, mfc="white", mec=GREEN, mew=1.6, label="soglia di voto (≥k/5 modelli)")
    ax.plot([], [], "D", ms=4.5, color="0.35", label="punto di costo minimo (c = 1, 2, 3, 5)")
    ax.set_title(LABEL[kind], fontsize=10.5)
    ax.set_xlabel("copertura: battiti veri con una risposta (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    _comma(ax)
    ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.92, edgecolor="0.8")


def run_summary(root, fig_dir=None):
    """Read <root>/{cw7,linear}/curves.json, write <root>/summary.json and the figure, print a console summary.

    Parameters
    ----------
    root : str
        Directory with cw7/curves.json and linear/curves.json. A curves.json is
        {"params": {...}, "subjects": {sid: {"single": points, "curves": {tau: [points per repetition]},
        "bounds": {tau: [{"5": m, "4": m, "3": m, "2": m} per repetition]}}}}, points = rows [m, N, A, C, W, S]
        (column order from params["point"] if present).
    fig_dir : str, optional
        Figure directory (default eda_output/risk_coverage under the repository root).

    Returns
    -------
    dict
        {kind: summary}. summary.json holds the same content as strict JSON (allow_nan=False; NaN -> null,
        inf -> the string "inf"). Per kind:
        n_subjects.
        aurc_primary: paired AURC (mean risk, fractions in [0, 1]) over [0.05, u_s] with u_s the largest grid
          coverage where the single model and the ensemble (tau_r = 50 ms) are both defined; subjects with
          u_s < 0.10 are skipped (n_skipped). single, ensemble, diff: {mean, ci95, n} over subjects (95 %
          t-interval); diff = single - ensemble, so a positive value means the ensemble has the lower risk
          (is better). ensemble_better: number of subjects with diff > 0. wilcoxon_p: paired Wilcoxon on diff
          (1.0 if all diffs are zero). n: subjects used. per_subject: {sid: {single, ensemble}}.
        aurc_own_range: each system over [0.05, its own maximum coverage] (skipped below 0.10, see n_skipped):
          single {mean, ci95, n} and ensemble {"20"|"50"|"100": {mean, ci95, n}}.
        cost_points: {"1"|"2"|"3"|"5": {single|ensemble: {coverage, risk, cost}}}, the minimum-cost prefix per
          subject (ensemble: tau 50 ms, per repetition, then averaged over repetitions), averaged over subjects.
        k_points: {"3"|"4"|"5": {coverage, risk}}, ensemble (tau 50 ms) at the n >= k boundary, mean over
          repetitions then subjects.
        mean_curves: {"single"|"20"|"50"|"100": list over GRID of mean risk over the subjects defined there,
          null where fewer than 90 % of the subjects are defined}.
    """
    fig_dir = fig_dir or os.path.join(ROOT, "eda_output", "risk_coverage")
    os.makedirs(fig_dir, exist_ok=True)
    S = {kind: summarise_kind(_load(root, kind)) for kind in KINDS}

    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(_clean({**S, "grid": [float(g) for g in GRID]}), f, indent=1, allow_nan=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    for ax, kind in zip(axes, KINDS):
        _plot_kind(ax, kind, S[kind])
    axes[0].set_ylabel("rischio: risposte sbagliate o inventate (%)")
    fig.suptitle("Curve rischio–copertura: quanto bene il sistema sa quando fidarsi", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(fig_dir, "rischio_copertura.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    for kind in KINDS:
        a = S[kind]["aurc_primary"]
        print(f"[{kind}] AURC primary (n={a['n']}, skipped {a['n_skipped']}): "
              f"single {a['single']['mean']:.3f} {a['single']['ci95']}, ensemble {a['ensemble']['mean']:.3f} "
              f"{a['ensemble']['ci95']}, diff {a['diff']['mean']:+.3f} {a['diff']['ci95']}, "
              f"Wilcoxon p={a['wilcoxon_p']:.2g}, ensemble better {a['ensemble_better']}/{a['n']}")
    return S


if __name__ == "__main__":
    run_summary(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "cluster_results", "risk_coverage"))
