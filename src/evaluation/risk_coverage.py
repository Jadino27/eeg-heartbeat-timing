"""Risk–coverage curves of beat answers ranked by confidence (spec docs/superpowers/specs/2026-10-26-risk-coverage-design.md).

coverage = A / N (true beats with an answer); risk = (W + S) / (A + S) (answers wrong by > 50 ms or spurious).
"""

import numpy as np

from src.evaluation.vote_cost import counts_from_score
from src.models.beat_vote import score_subject

_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # np.trapz was removed in NumPy 2.x, trapezoid is new in 2.0

GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def rank_answers(answers, conf):
    """Order of the answers by decreasing confidence.

    Parameters
    ----------
    answers : numpy.ndarray of int
    conf : numpy.ndarray, shape (M,) or (M, d)
        Larger = more confident; with d columns the comparison is lexicographic (column 0 first).

    Returns
    -------
    numpy.ndarray of int
        Indices into answers; ties -> earlier time first.
    """
    answers = np.asarray(answers)
    conf = np.asarray(conf, dtype=float)
    if conf.ndim == 1:
        conf = conf[:, None]
    keys = (answers,) + tuple(-conf[:, j] for j in reversed(range(conf.shape[1])))
    return np.lexsort(keys)


def prefix_points(answers, conf, loc, n_q=51, extra=()):
    """Counts of the m most confident answers, rescored from scratch for each prefix.

    Parameters
    ----------
    answers : numpy.ndarray of int
    conf : numpy.ndarray
        See rank_answers.
    loc : numpy.ndarray of int
        True R-peaks (same time origin).
    n_q : int
        Number of equally spaced prefix fractions in [0, 1].
    extra : sequence of int
        Additional prefix sizes (e.g. the n >= k boundaries).

    Returns
    -------
    list of dict
        One per prefix size m (sorted, unique): m, N, A, C, W, S.
    """
    answers = np.asarray(answers, dtype=int)
    order = rank_answers(answers, conf)
    M = len(answers)
    ms = sorted(set(np.round(np.linspace(0, M, n_q)).astype(int).tolist()) | {int(m) for m in extra})
    return [dict(m=m, **counts_from_score(score_subject(answers[order[:m]], loc))) for m in ms]


def curve_on_grid(points, grid=GRID):
    """Risk at each grid coverage (linear interpolation; flat below the first answered prefix; NaN beyond the maximum).

    Parameters
    ----------
    points : list of dict
        From prefix_points.

    Returns
    -------
    numpy.ndarray, shape (len(grid),)
    """
    den = np.array([p["A"] + p["S"] for p in points], dtype=float)
    keep = den > 0
    if not keep.any():
        return np.full(len(grid), np.nan)
    cov = np.array([p["A"] / p["N"] for p in points])[keep]
    risk = np.array([(p["W"] + p["S"]) for p in points], dtype=float)[keep] / den[keep]
    last = len(cov) - 1 - np.unique(cov[::-1], return_index=True)[1]   # last point of each coverage value
    last = np.sort(last)
    cov, risk = cov[last], risk[last]
    out = np.interp(grid, cov, risk, left=risk[0])
    out[grid > cov.max() + 1e-12] = np.nan
    return out


def mean_risk(curve, lo, hi, grid=GRID):
    """Mean risk over the coverage range [lo, hi] (trapezoid on the grid / (hi − lo)); NaN if undefined anywhere.

    Parameters
    ----------
    curve : numpy.ndarray
        From curve_on_grid.
    lo, hi : float

    Returns
    -------
    float
    """
    m = (grid >= lo - 1e-9) & (grid <= hi + 1e-9)
    v = curve[m]
    if hi <= lo or m.sum() < 2 or not np.isfinite(v).all():
        return float("nan")
    return float(_trapezoid(v, grid[m]) / (hi - lo))
