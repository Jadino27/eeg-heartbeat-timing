"""Tests for the vote-threshold sensitivity (spec 2026-10-26): cost, break-even, nested selection, beat helpers."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from src.evaluation.vote_cost import break_even, cost, counts_from_score, nested_select  # noqa: E402


def test_counts_from_score():
    sc = {"n_beats": 100, "n_answered": 80, "acc50": 0.75, "n_answers": 82, "spurious": 2 / 82}
    assert counts_from_score(sc) == {"N": 100, "A": 80, "C": 60, "W": 20, "S": 2}


def test_counts_from_score_no_answers():
    sc = {"n_beats": 50, "n_answered": 0, "acc50": float("nan"), "n_answers": 0, "spurious": float("nan")}
    assert counts_from_score(sc) == {"N": 50, "A": 0, "C": 0, "W": 0, "S": 0}


def test_cost():
    cnt = {"N": 100, "A": 80, "C": 60, "W": 20, "S": 2}
    assert cost(cnt, 1.0) == pytest.approx((20 + 22) / 100)
    assert cost(cnt, 3.0) == pytest.approx((20 + 66) / 100)


def test_break_even():
    single = {"N": 100, "A": 95, "C": 65, "W": 30, "S": 0}    # abstain 0.05, errors 0.30
    ens = {"N": 100, "A": 70, "C": 60, "W": 10, "S": 0}       # abstain 0.30, errors 0.10
    c = break_even(ens, single)
    assert c == pytest.approx(0.25 / 0.20)
    assert cost(ens, c) == pytest.approx(cost(single, c))
    assert cost(ens, c + 0.1) < cost(single, c + 0.1)


def test_break_even_edge_cases():
    single = {"N": 100, "A": 90, "C": 60, "W": 30, "S": 0}
    always = {"N": 100, "A": 95, "C": 80, "W": 15, "S": 0}    # fewer abstentions and fewer errors
    never = {"N": 100, "A": 80, "C": 40, "W": 40, "S": 0}     # more abstentions and more errors
    assert break_even(always, single) == 0.0
    assert break_even(never, single) == math.inf
    same_err = {"N": 100, "A": 95, "C": 65, "W": 30, "S": 0}   # same errors, fewer abstentions
    assert break_even(same_err, single) == 0.0


def test_nested_select_excludes_the_held_out_subject():
    # config 0 is best for subjects a,b; config 1 is best for c only, by a huge margin. Pooled over all three,
    # config 1 would win; but c must be decided by a and b only (config 0), and a, b by the other two.
    cost_tab = {"a": np.array([0.1, 0.3]), "b": np.array([0.1, 0.3]), "c": np.array([0.9, 0.0])}
    cov_tab = {s: np.array([0.5, 0.5]) for s in cost_tab}
    taus = [10, 20]
    choice = nested_select(cost_tab, cov_tab, taus)
    assert choice["c"] == 0
    assert choice["a"] == 1 and choice["b"] == 1          # others = {b, c} / {a, c}: mean 0.5 vs 0.15


def test_nested_select_tie_break():
    cost_tab = {"a": np.array([0.2, 0.2, 0.2]), "b": np.array([0.2, 0.2, 0.2])}
    cov_tab = {"a": np.array([0.5, 0.7, 0.7]), "b": np.array([0.5, 0.7, 0.7])}
    taus = [10, 30, 20]                                     # equal cost; larger coverage; then smaller tau
    assert nested_select(cost_tab, cov_tab, taus) == {"a": 2, "b": 2}


def _pulses(n_s=40.0, rr=0.8, amp=4.0, seed=0):
    from src.models.rhythm_tracker import FS
    rng = np.random.default_rng(seed)
    n = int(n_s * FS)
    y = rng.normal(0, 1, n)
    t = np.arange(n)
    for b in np.arange(int(0.3 * FS), n - 50, int(rr * FS)):
        y += amp * np.exp(-0.5 * ((t - b) / 3.0) ** 2)
    return y


def test_yext_beats_matches_inline_pipeline():
    from cv5_cw7_vote import yext_beats
    from loso_ensemble import TRACKER
    from src.models.beat_vote import detect_beats
    from src.models.rhythm_tracker import CONTEXT, gate_series
    y_ext = _pulses()
    n = len(y_ext) - CONTEXT
    b, yp = yext_beats(y_ext, n)
    g = gate_series(y_ext, CONTEXT, TRACKER)
    np.testing.assert_array_equal(b, detect_beats(y_ext[CONTEXT:], g))
    np.testing.assert_allclose(yp, y_ext[CONTEXT:] * g)
    with pytest.raises(AssertionError):
        yext_beats(y_ext, n + 1)


def test_linear_beats_uses_pooled_condition():
    from loso_ensemble import linear_beats
    from pooled_decoder import LAGS
    from src.evaluation.make_encoder_condition import pooled_condition
    from src.models.rhythm_tracker import CONTEXT, FS
    rng = np.random.default_rng(1)
    eeg = rng.normal(0, 1, (128, 120 * FS))
    w = rng.normal(0, 1e-3, 128 * len(LAGS))
    start, ctx = 80 * FS, 60 * FS
    b, yp = linear_beats(w, eeg, start, ctx)
    y_ext = pooled_condition(w.reshape(128, len(LAGS)), LAGS, eeg, start - CONTEXT, ctx)
    assert yp.shape == (len(y_ext) - CONTEXT,)
    assert b.dtype.kind == "i"
    from loso_ensemble import TRACKER
    from src.models.beat_vote import detect_beats
    from src.models.rhythm_tracker import gate_series
    g = gate_series(y_ext, CONTEXT, TRACKER)
    np.testing.assert_allclose(yp, y_ext[CONTEXT:] * g)
    np.testing.assert_array_equal(b, detect_beats(y_ext[CONTEXT:], g))


def test_sweep_subject_counts_and_reference():
    from vote_sensitivity import sweep_subject
    from src.models.beat_vote import score_subject, vote
    loc = np.arange(10) * 400 + 200
    exact = loc.copy()
    beats = [exact, exact + 2, exact - 2, exact + 100, np.array([50, 1200])]   # 3 models within 4 samples (8 ms); 1200 is between beats (1000 would be a 4th vote)
    cache = {"loc": loc, "ref": exact + 5, "reps": [beats]}
    out = sweep_subject(cache, taus_ms=(10, 20), ks=(3, 4))
    assert set(out["reps"][0]) == {"10|3", "10|4", "20|3", "20|4"}
    det, ind = vote(beats, 10 * 500 / 1000.0, 3)
    sc = score_subject(det, loc)
    assert out["reps"][0]["10|3"]["A"] == sc["n_answered"]
    assert out["reps"][0]["10|3"]["n_indeterminate"] == int(ind.size)
    assert out["reps"][0]["10|4"]["A"] == 0                  # only 3 models agree within 10 ms
    assert out["reference"]["C"] == out["reference"]["A"]   # reference 5 samples (10 ms) off: all correct
    assert len(out["raw"]["reps"][0]["single_models"]) == 5
    assert out["raw"]["reps"][0]["single_models"][0]["n_beats"] == len(loc) - 2   # interior beats only


def test_summary_on_fake_results(tmp_path):
    import json as _json
    from vote_sensitivity_summary import run_summary
    rng = np.random.default_rng(0)
    for kind, n_reps in (("cw7", 1), ("linear", 2)):
        subj = {}
        for i in range(6):
            reps = []
            for _ in range(n_reps):
                rep = {}
                for tau in (10, 20):
                    for k in (3, 4):
                        A = int(rng.integers(40, 80)); C = int(rng.integers(20, A))
                        rep[f"{tau}|{k}"] = {"N": 100, "A": A, "C": C, "W": A - C, "S": 1, "n_indeterminate": 5}
                reps.append(rep)
            subj[f"P{i:03d}"] = {"reference": {"N": 100, "A": 95, "C": 65, "W": 30, "S": 2}, "reps": reps}
        (tmp_path / kind).mkdir()
        _json.dump({"params": {"taus_ms": [10, 20], "ks": [3, 4]}, "subjects": subj},
                   open(tmp_path / kind / "results.json", "w"))
    out = run_summary(str(tmp_path), fig_dir=str(tmp_path / "fig"))
    for kind in ("cw7", "linear"):
        s = out[kind]
        assert set(s["grid"]) == {"10|3", "10|4", "20|3", "20|4"}
        assert set(s["nested"]) == {"1.0", "1.5", "2.0", "3.0", "5.0"}
        n = s["nested"]["2.0"]
        assert sum(n["selected"].values()) == 6
        assert n["n"] == 6 and 0 <= n["ensemble_better"] <= 6
    assert (tmp_path / "fig" / "sensibilita_soglia_copertura.png").exists()
    assert (tmp_path / "fig" / "sensibilita_soglia_costo.png").exists()
    assert (tmp_path / "summary.json").exists()


def test_crossing_cases():
    from vote_sensitivity_summary import _crossing
    c = np.array([1.0, 2.0, 3.0, 4.0])
    one = _crossing(c, np.array([-1.0, -0.5, 0.5, 1.0]))
    assert one["censored"] is None and one["value"] == pytest.approx(2.5) and one["all_crossings"] == [pytest.approx(2.5)]
    none = _crossing(c, np.array([-1.0, -0.5, -0.2, 0.0]))
    assert none["censored"] == "none" and none["value"] is None and none["all_crossings"] == []
    le = _crossing(c, np.array([0.5, 0.5, 0.5, 0.5]))
    assert le["censored"] == "le_min" and le["value"] is None
    multi = _crossing(c, np.array([-1.0, 1.0, -1.0, 1.0]))
    assert multi["value"] == pytest.approx(1.5) and multi["all_crossings"] == pytest.approx([1.5, 2.5, 3.5])


def test_break_even_subject_means_known_numbers():
    from vote_sensitivity_summary import _break_even_subject_means
    # ensemble: coverage 0.6 (abstention 0.4), error 0.1; single: coverage 0.9 (abstention 0.1), error 0.4
    # cost_e - cost_s = (0.4 - 0.1) - c (0.4 - 0.1) -> equal at c = 1
    assert _break_even_subject_means(0.6, 0.1, 0.9, 0.4) == pytest.approx(1.0)
    # same errors and more abstentions -> never cheaper
    assert _break_even_subject_means(0.6, 0.4, 0.9, 0.4) == math.inf
    # ensemble: abstention 0.5, error 0.05; single: abstention 0.1, error 0.25 -> 0.4 / 0.2 = 2
    assert _break_even_subject_means(0.5, 0.05, 0.9, 0.25) == pytest.approx(2.0)
