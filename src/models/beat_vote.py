"""
Beat-level ensemble for the LOSO activity (spec docs/superpowers/specs/2026-10-25-loso-ensemble-design.md).

detect_beats: beat positions of one model from its tracker gate g; vote: majority vote of N models with an
"indeterminate" outcome (EEG only); score_subject: coverage / accuracy / spurious answers against the true R-peaks.
"""

import numpy as np

FS = 500
MIN_SEP = int(0.33 * FS)        # tracker minimum RR (165 samples)
REFINE = int(0.03 * FS)         # ±30 ms refinement on ŷ


def detect_beats(y, g, thr=0.5, min_sep=MIN_SEP, refine=REFINE, return_conf=False):
    """Beat positions from the tracker gate.

    Samples with g >= thr are taken in decreasing g (stable order) with non-maximum suppression of radius min_sep;
    each kept sample is refined to the argmax of y within ±refine.

    Parameters
    ----------
    y : numpy.ndarray, shape (n,)
        ŷ of the evaluated segment.
    g : numpy.ndarray, shape (n,)
        Tracker gate over the same segment.
    return_conf : bool
        Also return, per beat, the gate value of the candidate(s) refined to it (max).

    Returns
    -------
    numpy.ndarray of int, sorted
        With return_conf, a tuple (beats, conf) with conf a float array of the same length.
    """
    y = np.asarray(y, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    cand = np.where(g >= thr)[0]
    if cand.size == 0:
        if return_conf:
            return np.zeros(0, dtype=int), np.zeros(0)
        return np.zeros(0, dtype=int)
    blocked = np.zeros(len(g), dtype=bool)
    kept = []
    for i in cand[np.argsort(-g[cand], kind="stable")]:
        if blocked[i]:
            continue
        kept.append(i)
        blocked[max(0, i - min_sep + 1):i + min_sep] = True
    out = {}
    for i in kept:
        lo, hi = max(0, i - refine), min(len(y), i + refine + 1)
        p = lo + int(np.argmax(y[lo:hi]))
        out[p] = max(out.get(p, -np.inf), float(g[i]))
    beats = np.array(sorted(out), dtype=int)
    if return_conf:
        return beats, np.array([out[b] for b in beats], dtype=np.float64)
    return beats


def _vote_clusters(beats_per_model, tau):
    """Single-linkage clusters of the pooled positions and, for each, the largest agreeing set of distinct models.

    Returns
    -------
    list of tuple
        (answer, n_models, span, cluster_median) per cluster, in time order. answer = rounded median of the largest
        set of distinct models within a window of width tau (ties -> tighter span); cluster_median = rounded median of
        all positions in the cluster.
    """
    pts = sorted((int(t), m) for m, b in enumerate(beats_per_model) for t in b)
    if not pts:
        return []
    clusters = [[pts[0]]]
    for p in pts[1:]:
        if p[0] - clusters[-1][-1][0] <= tau:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    out = []
    for c in clusters:
        best = None                                                   # largest set of distinct models within tau
        for i, (t0, _) in enumerate(c):
            win = [(t, m) for t, m in c[i:] if t - t0 <= tau]
            wmed = np.median([t for t, _ in win])
            keep = {}
            for t, m in win:
                if m not in keep or abs(t - wmed) < abs(keep[m] - wmed):
                    keep[m] = t
            ts = np.array(list(keep.values()), dtype=float)
            key = (len(keep), -(ts.max() - ts.min()))                 # more models first, then tighter
            if best is None or key > best[0]:
                best = (key, ts)
        ts = best[1]
        out.append((int(round(float(np.median(ts)))), len(ts), float(ts.max() - ts.min()),
                    int(round(float(np.median([t for t, _ in c]))))))
    return out


def vote(beats_per_model, tau, min_votes=3):
    """Majority vote over beat positions of several models.

    All positions are pooled, sorted and linked when consecutive ones are <= tau apart (single linkage). In each
    cluster, the largest set of distinct models whose positions fit in a window of width tau is found (sliding
    window; one position per model, the one closest to the window median; ties -> tighter span). The cluster is
    determinate if that set has at least min_votes models; answer = median of its positions (rounded). This makes
    the vote monotone: adding a model can never turn an agreeing majority into an indeterminate cluster.

    Parameters
    ----------
    beats_per_model : list of numpy.ndarray of int
    tau : float
        Threshold in samples.
    min_votes : int

    Returns
    -------
    determinate, indeterminate : numpy.ndarray of int
    """
    cl = _vote_clusters(beats_per_model, tau)
    det = [a for a, n, _, _ in cl if n >= min_votes]
    ind = [cm for _, n, _, cm in cl if n < min_votes]
    return np.array(det, dtype=int), np.array(ind, dtype=int)


def vote_support(beats_per_model, tau):
    """Every cluster's answer with its support, for ranking answers by agreement (risk–coverage analysis).

    Parameters
    ----------
    beats_per_model : list of numpy.ndarray of int
    tau : float
        Threshold in samples.

    Returns
    -------
    answers : numpy.ndarray of int
    n_models : numpy.ndarray of int
        Size of the largest agreeing set; answers with n_models >= k are exactly vote(..., min_votes=k)[0].
    span : numpy.ndarray of float
        Width (samples) of that set.
    """
    cl = _vote_clusters(beats_per_model, tau)
    return (np.array([a for a, _, _, _ in cl], dtype=int), np.array([n for _, n, _, _ in cl], dtype=int),
            np.array([s for _, _, s, _ in cl], dtype=float))


def score_subject(answers, rpeaks, tol_ms=50.0):
    """Coverage, accuracy and spurious answers on the interior beats (beat intervals of the R-peak timing metric).

    Parameters
    ----------
    answers : numpy.ndarray of int
        Determinate answers (same time origin as rpeaks).
    rpeaks : numpy.ndarray of int
    tol_ms : float

    Returns
    -------
    dict
        n_beats, n_answered, coverage, acc50, median_ms, n_answers (answers inside the scored range), spurious.
    """
    r = np.sort(np.asarray(rpeaks, dtype=int))
    a = np.sort(np.asarray(answers, dtype=int))
    n_int = max(len(r) - 2, 0)
    errs, used = [], set()
    for j in range(1, len(r) - 1):
        lo, hi = (r[j - 1] + r[j]) // 2, (r[j] + r[j + 1]) // 2
        inside = a[(a >= lo) & (a < hi)]
        if inside.size:
            k = int(inside[np.argmin(np.abs(inside - r[j]))])
            used.add(k)
            errs.append((k - r[j]) / FS * 1000.0)
    e = np.abs(np.array(errs))
    in_range = a[(a >= (r[0] + r[1]) // 2) & (a < (r[-2] + r[-1]) // 2)] if len(r) >= 3 else a[:0]
    return {"n_beats": int(n_int), "n_answered": int(len(errs)),
            "coverage": float(len(errs) / n_int) if n_int else float("nan"),
            "acc50": float(np.mean(e <= tol_ms)) if e.size else float("nan"),
            "median_ms": float(np.median(e)) if e.size else float("nan"),
            "n_answers": int(in_range.size),
            "spurious": float((in_range.size - len(used)) / in_range.size) if in_range.size else float("nan")}
