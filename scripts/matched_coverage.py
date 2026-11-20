"""Vote vs single model at matched coverage (POST HOC, 2026-10-30; answers an external review).

The CW-7 vote of Activity 2b (τ = 20 ms, k ≥ 3 of 5) abstains, the single model (final CW-7 + tracker) answers at
its operating point (gate g ≥ 0.5). Higher accuracy at lower coverage is expected by construction, so here the single
model also abstains, on its own confidence (gate value at the detected beat, src/models/beat_vote.detect_beats with
return_conf), until it answers the SAME number of true beats as the vote, per subject. Compared per subject:
accuracy of the answers (≤ 50 ms) and spurious answers per true beat.

Data (local, no recomputation):
- cluster_results/risk_coverage/cw7/curves.json: per subject, the prefix counts [m, N, A, C, W, S] of the single model
  ranked by gate value (51 equally spaced prefix sizes m, recomputed beats checked equal to the cache), and of the
  vote at τ = 20 ms with the n ≥ k boundaries (the k ≥ 3 boundary is the vote's answer set).
- cluster_results/cv5_vote/results.json: Activity 2b per-subject scores (consistency check of both end points).
- cluster_results/cv5_vote69/results.json: the 69-subject vote; it stores scores only, no single-model confidences,
  so the 15 excluded subjects cannot be matched from local data (recorded in the output).

Matching. A (answered true beats) grows monotonically with the prefix size. The matched point is the first crossing
of A = A_vote: if a stored prefix hits it exactly, that prefix; otherwise C and S are linearly interpolated in A
between the two bracketing prefixes (at most 6 answered beats apart). Sensitivity: the same comparison with the
lower bracket (single coverage ≤ vote coverage, favours the single model) and the upper bracket.

Usage: python3 scripts/matched_coverage.py [--out cluster_results/matched_coverage/summary.json]
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CURVES = "cluster_results/risk_coverage/cw7/curves.json"
VOTE = "cluster_results/cv5_vote/results.json"
VOTE69 = "cluster_results/cv5_vote69/results.json"
TAU, K = "20", "3"
TIE_TOL = 1e-9   # as scripts/thesis/make_numbers.py


def matched_point(points, a_target):
    """Single-model counts at the first prefix answering a_target true beats.

    Parameters
    ----------
    points : list of list
        Prefix counts [m, N, A, C, W, S], sorted by m, A non-decreasing.
    a_target : int
        Number of answered true beats to match.

    Returns
    -------
    dict or None
        None if the single model never answers a_target beats. Otherwise "match" (interpolated N, A, C, S),
        "lower" and "upper" (bracketing stored prefixes, equal to "match" on an exact hit).
    """
    P = np.asarray(points, dtype=float)
    A = P[:, 2]
    if A[-1] < a_target:
        return None
    i = int(np.argmax(A >= a_target))
    up = dict(zip("mNACWS", P[i]))
    if A[i] == a_target or i == 0:
        return {"match": up, "lower": up, "upper": up}
    lo = dict(zip("mNACWS", P[i - 1]))
    t = (a_target - lo["A"]) / (up["A"] - lo["A"])
    match = {x: lo[x] + t * (up[x] - lo[x]) for x in "mNACWS"}
    match["A"] = float(a_target)
    return {"match": match, "lower": lo, "upper": up}


def rates(p):
    """Coverage, accuracy of answers (≤ 50 ms) and spurious answers per true beat, in %, from counts."""
    return {"coverage": 100 * p["A"] / p["N"],
            "acc50": 100 * p["C"] / p["A"] if p["A"] else float("nan"),
            "spurious_per_beat": 100 * p["S"] / p["N"]}


def paired(x, y, larger_better=True):
    """Paired comparison x (vote) vs y (single) over subjects, ties (|diff| <= TIE_TOL) dropped from the Wilcoxon.

    Returns
    -------
    dict
        mean_x, mean_y, mean_diff (x − y), x_better, y_better, ties, n, wilcoxon_p.
    """
    from scipy.stats import wilcoxon
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    d = (x - y) if larger_better else (y - x)
    tie = np.abs(d) <= TIE_TOL
    p = float(wilcoxon(d[~tie]).pvalue) if (~tie).sum() else float("nan")
    return {"mean_x": float(x.mean()), "mean_y": float(y.mean()), "mean_diff": float((x - y).mean()),
            "x_better": int((d > TIE_TOL).sum()), "y_better": int((d < -TIE_TOL).sum()), "ties": int(tie.sum()),
            "n": int(len(d)), "wilcoxon_p": p}


def compare(curves, vote_results=None):
    """Per-subject matched comparison and summary.

    Parameters
    ----------
    curves : dict
        curves.json "subjects".
    vote_results : dict, optional
        Activity 2b results.json "subjects"; if given, both end points are checked against it.

    Returns
    -------
    dict
        "per_subject", "unreachable" (subjects whose single model never reaches the vote's coverage), and per
        variant (match / lower / upper) the paired acc50 and spurious comparisons.
    """
    from src.evaluation.vote_cost import counts_from_score
    per, unreachable = {}, []
    for sid in sorted(curves):
        c = curves[sid]
        m = c["bounds"][TAU][0][K]
        vp = dict(zip("mNACWS", [p for p in c["curves"][TAU][0] if p[0] == m][0]))
        if vote_results is not None:
            ref = counts_from_score(vote_results[sid]["reps"][0][TAU])
            assert [vp[x] for x in "NACWS"] == [ref[x] for x in "NACWS"], (sid, vp, ref)
            ref = counts_from_score(vote_results[sid]["reference"])
            assert c["single"][-1][1:] == [ref[x] for x in "NACWS"], (sid, c["single"][-1], ref)
        mp = matched_point(c["single"], vp["A"])
        if mp is None:
            unreachable.append(sid)
            continue
        per[sid] = {"vote": rates(vp), "single_full": rates(dict(zip("mNACWS", c["single"][-1])))}
        for v in ("match", "lower", "upper"):
            per[sid][f"single_{v}"] = rates(mp[v])
    out = {"per_subject": per, "unreachable": unreachable, "n": len(per)}
    sids = sorted(per)
    for v in ("match", "lower", "upper"):
        g = lambda who, q: [per[s][who][q] for s in sids]  # noqa: E731
        out[v] = {"acc50": paired(g("vote", "acc50"), g(f"single_{v}", "acc50")),
                  "spurious_per_beat": paired(g("vote", "spurious_per_beat"), g(f"single_{v}", "spurious_per_beat"),
                                              larger_better=False),
                  "coverage_gap_pp": {"max_abs": float(np.max(np.abs(np.subtract(g(f"single_{v}", "coverage"),
                                                                                   g("vote", "coverage")))))}}
    out["vote_coverage_mean"] = float(np.mean([per[s]["vote"]["coverage"] for s in sids]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=os.path.join(ROOT, "cluster_results/matched_coverage/summary.json"))
    a = p.parse_args()
    load = lambda rel: json.load(open(os.path.join(ROOT, rel)))  # noqa: E731
    res = {"post_hoc": True,
           "description": "POST HOC (2026-10-30). CW-7 vote (5 inner CV models, tau 20 ms, k >= 3) vs the single final "
                          "CW-7 + tracker abstaining on its gate value, at the same number of answered true beats per "
                          "subject. acc50 = % answers within 50 ms; spurious_per_beat = spurious answers per true beat "
                          "(%). 'match' = linear interpolation between the bracketing stored prefixes; 'lower'/'upper' "
                          "= the bracketing prefixes themselves. x = vote, y = single.",
           "sources": {"curves": CURVES, "vote": VOTE}, "tau_ms": int(TAU), "min_votes": int(K)}
    res["included54"] = compare(load(CURVES)["subjects"], load(VOTE)["subjects"])
    v69 = load(VOTE69)["subjects"]
    has_conf = any("single_conf" in v or "curves" in v for v in v69.values())
    res["all69"] = {"available": has_conf,
                    "reason": None if has_conf else
                    f"{VOTE69} stores per-subject scores only (no single-model gate confidences or prefix counts); "
                    "the 15 excluded subjects need the stored ŷ on the cluster (../dati/cv5_vote69/yhat)."}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    r = res["included54"]
    print(f"POST HOC matched coverage, 54 included (unreachable: {r['unreachable'] or 'none'})")
    for v in ("match", "lower", "upper"):
        q, s = r[v]["acc50"], r[v]["spurious_per_beat"]
        print(f"  {v:5s} acc50 vote {q['mean_x']:.1f} single {q['mean_y']:.1f} | vote better {q['x_better']}, "
              f"single better {q['y_better']}, ties {q['ties']}, p {q['wilcoxon_p']:.1e} | spurious/beat vote "
              f"{s['mean_x']:.2f} single {s['mean_y']:.2f} (vote lower {s['x_better']}, ties {s['ties']}, "
              f"p {s['wilcoxon_p']:.1e}) | max cov gap {r[v]['coverage_gap_pp']['max_abs']:.2f} pp")
    print("  69:", "available" if has_conf else "NOT available -- " + res["all69"]["reason"])
    print("saved", a.out)


if __name__ == "__main__":
    main()
