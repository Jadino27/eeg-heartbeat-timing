"""scripts/matched_coverage.py: matching of the single model to the vote's coverage (post hoc, 2026-10-30)."""

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from matched_coverage import CURVES, VOTE, compare, matched_point, paired, rates  # noqa: E402

# prefix counts [m, N, A, C, W, S] of a toy single model (N = 100 true beats)
PTS = [[0, 100, 0, 0, 0, 0], [10, 100, 10, 9, 1, 0], [20, 100, 18, 15, 3, 2], [30, 100, 26, 20, 6, 4]]


def test_exact_hit_uses_stored_prefix():
    r = matched_point(PTS, 18)
    assert r["match"]["C"] == 15 and r["match"]["S"] == 2 and r["lower"] == r["upper"] == r["match"]


def test_interpolates_between_brackets():
    r = matched_point(PTS, 14)                       # halfway between A = 10 and A = 18
    assert r["match"]["A"] == 14 and r["match"]["C"] == pytest.approx(12.0) and r["match"]["S"] == pytest.approx(1.0)
    assert r["lower"]["A"] == 10 and r["upper"]["A"] == 18


def test_first_crossing_on_a_plateau():
    pts = PTS[:2] + [[15, 100, 10, 8, 2, 3]] + PTS[2:]   # coverage flat between m = 10 and m = 15
    assert matched_point(pts, 10)["match"]["m"] == 10   # the smallest prefix reaching the coverage


def test_unreachable_returns_none():
    assert matched_point(PTS, 27) is None


def test_rates():
    r = rates({"N": 100, "A": 20, "C": 15, "S": 2})
    assert r == {"coverage": 20.0, "acc50": 75.0, "spurious_per_beat": 2.0}


def test_paired_ties_and_direction():
    q = paired([1.0, 2.0, 3.0, 5.0, 6.0, 7.0], [1.0, 1.0, 1.0, 1.0, 1.0, 9.0])
    assert (q["x_better"], q["y_better"], q["ties"], q["n"]) == (4, 1, 1, 6)
    s = paired([1.0, 0.0, 2.0], [2.0, 0.0, 1.0], larger_better=False)   # spurious: lower is better
    assert (s["x_better"], s["y_better"], s["ties"]) == (1, 1, 1)


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, CURVES)), reason="risk-coverage curves not available")
def test_real_data_end_points_and_matched_coverage():
    load = lambda rel: json.load(open(os.path.join(ROOT, rel)))["subjects"]  # noqa: E731
    r = compare(load(CURVES), load(VOTE))              # asserts both end points equal the Activity 2b results
    assert r["n"] == 54 and r["unreachable"] == []
    for s in r["per_subject"].values():
        assert s["single_match"]["coverage"] == pytest.approx(s["vote"]["coverage"])
        assert s["single_lower"]["coverage"] <= s["vote"]["coverage"] + 1e-9 <= s["single_upper"]["coverage"] + 2e-9
    vote_acc = np.mean([s["vote"]["acc50"] for s in r["per_subject"].values()])
    assert round(vote_acc, 1) == 82.4                  # Activity 2b, tau 20 ms
