"""Cost of a voting configuration and its leave-one-subject-out selection (spec 2026-10-26, vote-threshold
sensitivity).

Per true beat: a correct answer (<= 50 ms) costs 0, an abstention 1, a wrong (> 50 ms) or spurious answer c.
"""

import math

import numpy as np


def counts_from_score(sc):
    """Integer counts from a score_subject dictionary (src/models/beat_vote.py).

    Parameters
    ----------
    sc : dict
        n_beats, n_answered, acc50, n_answers, spurious.

    Returns
    -------
    dict
        N true beats, A answered, C correct, W wrong (= A - C), S spurious answers.
    """
    N, A = int(sc["n_beats"]), int(sc["n_answered"])
    C = int(round(sc["acc50"] * A)) if A else 0
    S = int(round(sc["spurious"] * sc["n_answers"])) if sc["n_answers"] else 0
    return {"N": N, "A": A, "C": C, "W": A - C, "S": S}


def cost(cnt, c):
    """Cost per true beat: (abstentions + c · (wrong + spurious)) / N.

    Parameters
    ----------
    cnt : dict
        Counts from counts_from_score.
    c : float
        Cost of a wrong or spurious answer relative to an abstention.

    Notes
    -----
    N must be > 0.

    Returns
    -------
    float
    """
    assert cnt["N"] > 0, f"cost needs N > 0 true beats, got N={cnt['N']}"
    return ((cnt["N"] - cnt["A"]) + c * (cnt["W"] + cnt["S"])) / cnt["N"]


def break_even(ens, single):
    """Smallest c above which the ensemble costs less than the single model.

    Parameters
    ----------
    ens, single : dict
        Counts of the two systems on the same beats.

    Returns
    -------
    float
        0.0 if the ensemble is cheaper for every c >= 0 (fewer errors and not more abstentions, or same errors
        and fewer abstentions), inf if it is never strictly cheaper (identical costs included), NaN if it is
        cheaper only for small c (fewer abstentions but more errors).
    """
    ab_e, ab_s = (ens["N"] - ens["A"]) / ens["N"], (single["N"] - single["A"]) / single["N"]
    er_e, er_s = (ens["W"] + ens["S"]) / ens["N"], (single["W"] + single["S"]) / single["N"]
    d_ab, d_er = ab_e - ab_s, er_s - er_e        # ensemble cost - single cost = d_ab - c · d_er
    if d_er > 0:
        return max(d_ab / d_er, 0.0)
    if d_ab < 0 and d_er == 0:
        return 0.0
    if d_ab >= 0:
        return math.inf
    return float("nan")


def nested_select(cost_tab, cov_tab, taus):
    """Leave-one-subject-out choice of the configuration with the lowest mean cost over the OTHER subjects.

    Needs at least 2 subjects and finite costs and coverages (asserted).

    Ties: larger mean coverage over the other subjects, then smaller τ, then lower index.

    Parameters
    ----------
    cost_tab, cov_tab : dict
        Subject -> numpy.ndarray (n_configs,) of cost and coverage.
    taus : sequence of float
        τ of each configuration (tie-break).

    Returns
    -------
    dict
        Subject -> index of the selected configuration.
    """
    sids = sorted(cost_tab)
    assert len(sids) >= 2, f"nested_select needs at least 2 subjects, got {len(sids)}"
    C = np.array([cost_tab[s] for s in sids], dtype=float)
    V = np.array([cov_tab[s] for s in sids], dtype=float)
    assert np.isfinite(C).all(), "nested_select: non-finite value in cost_tab"
    assert np.isfinite(V).all(), "nested_select: non-finite value in cov_tab"
    taus = np.asarray(taus, dtype=float)
    out = {}
    for i, s in enumerate(sids):
        keep = np.arange(len(sids)) != i
        mc, mv = C[keep].mean(0), V[keep].mean(0)
        order = np.lexsort((np.arange(len(taus)), taus, -mv, np.round(mc, 12)))
        out[s] = int(order[0])
    return out
