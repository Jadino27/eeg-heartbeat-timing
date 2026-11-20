"""Tests for the audit follow-ups (scripts/cv5_linear.py, scripts/cv5_vote69.py, scripts/followups_summary.py)."""

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import cv5_linear as CL  # noqa: E402
import cv5_vote69 as V69  # noqa: E402
import followups_summary as FS  # noqa: E402
from src.evaluation.make_encoder_condition import pooled_condition  # noqa: E402
from src.models.rhythm_tracker import CONTEXT, enhance_series  # noqa: E402

LAGS = np.arange(-50, 51, 2)
TRK = {"kind": "tracker", "s": 0.03, "mu": 3.0, "eps": 0.0}


def _eeg(T=20000, C=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    beat = np.zeros(T)
    beat[(t % 450) == 0] = 1.0
    beat = np.convolve(beat, np.hanning(21), mode="same")
    return rng.standard_normal((C, T)) * 0.5 + beat[None], rng.standard_normal((C, len(LAGS)))


# ------------------------------------------------------------------ cv5_linear
def test_yhat_train_is_pooled_condition_on_first70():
    eeg, W = _eeg()
    T = eeg.shape[1]
    y = CL.yhat_train(W, LAGS, eeg)
    assert len(y) == int(0.7 * T)
    np.testing.assert_array_equal(y, pooled_condition(W, LAGS, eeg, 0, CL.ctx_len(T))[:int(0.7 * T)])


def test_ctx_len_caps_at_first70():
    assert CL.ctx_len(100000) == 30000          # 60 s at 500 Hz
    assert CL.ctx_len(20000) == 14000           # short recording: 0.7·T


def test_condition_without_tracker_equals_make_encoder_condition_pooled():
    eeg, W = _eeg()
    T = eeg.shape[1]
    y, y_plain = CL.condition(W, LAGS, eeg)
    ref = pooled_condition(W, LAGS, eeg, int(0.7 * T), CL.ctx_len(T))
    np.testing.assert_array_equal(y, ref)
    assert y is y_plain


def test_condition_with_tracker_is_enhanced_extended_yhat():
    eeg, W = _eeg()
    T = eeg.shape[1]
    start = int(0.7 * T)
    y, y_plain = CL.condition(W, LAGS, eeg, TRK)
    # the extended ŷ restricted to the scored segment equals the no-tracker condition (scaling independent of start)
    np.testing.assert_array_equal(y_plain, CL.condition(W, LAGS, eeg)[0])
    y_ext = pooled_condition(W, LAGS, eeg, start - CONTEXT, CL.ctx_len(T))
    np.testing.assert_array_equal(y, enhance_series(y_ext, CONTEXT, TRK))
    assert len(y) == T - start and not np.array_equal(y, y_plain)


# ------------------------------------------------------------------ cv5_vote69
def test_excluded_folds():
    folds = [{"test_all": ["P1", "P2", "P3"], "test_A": ["P1", "P3"], "train_A": ["X"]},
             {"test_all": ["P4", "P5"], "test_A": ["P4", "P5"], "train_A": ["Y"]}]
    ex = V69.excluded_folds(folds)
    assert [f["test_A"] for f in ex] == [["P2"], []]
    assert ex[0]["train_A"] == ["X"] and folds[0]["test_A"] == ["P1", "P3"]      # input untouched


def test_link_stored_yhat_never_overwrites(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(); new.mkdir()
    np.savez(old / "P1.npz", a=np.ones(3))
    np.savez(new / "P2.npz", a=np.zeros(3))
    V69.link_stored_yhat(["P1"], str(old), str(new))
    assert os.path.islink(new / "P1.npz") and np.load(new / "P1.npz")["a"].sum() == 3
    V69.link_stored_yhat(["P1"], str(old), str(new))                                # idempotent
    with pytest.raises(AssertionError):
        V69.link_stored_yhat(["P9"], str(old), str(new))


def test_compare_results_exact_and_nan():
    old = {"P1": {"a": float("nan"), "b": 0.1}, "P2": {"a": 1.0}}
    assert V69.compare_results(json.loads(json.dumps(old)), old) == []
    assert V69.compare_results({"P1": old["P1"], "P2": {"a": 1.0 + 1e-15}}, old) == ["P2"]
    assert V69.compare_results({"P1": old["P1"]}, old) == ["P2"]


# ------------------------------------------------------------------ followups_summary
def test_paired_counts_ties_and_direction():
    r = FS.paired([3, 2, 5, np.nan, 1], [1, 2, 4, 0, 2])
    assert (r["x_better"], r["y_better"], r["ties"], r["n"]) == (2, 1, 1, 4)
    assert r["mean_diff"] == pytest.approx(0.5)


def test_spurious_per_beat():
    assert FS.spurious_per_beat({"n_beats": 100, "n_answers": 50, "spurious": 0.1}) == pytest.approx(0.05)
    assert FS.spurious_per_beat({"n_beats": 100, "n_answers": 0, "spurious": float("nan")}) == 0.0
    assert np.isnan(FS.spurious_per_beat({"n_beats": 0, "n_answers": 0, "spurious": float("nan")}))


def _row(cov, acc, nb=100, nans=None, spur=0.0):
    na = int(round(cov * nb))
    return {"n_beats": nb, "n_answered": na, "coverage": cov, "acc50": acc if na else float("nan"),
            "median_ms": 10.0 if na else float("nan"), "n_answers": na if nans is None else nans,
            "spurious": spur if (na if nans is None else nans) else float("nan")}


def test_summarise_vote_groups_and_spurious():
    S = {"P1": {"fold": 0, "reference": _row(0.9, 0.7, nans=100, spur=0.1), "reps": [{"20": _row(0.6, 0.9)}]},
         "P2": {"fold": 0, "reference": _row(0.9, 0.5, nans=100, spur=0.1), "reps": [{"20": _row(0.0, 0.0)}]},
         "P3": {"fold": 1, "reference": _row(0.8, 0.6, nans=80, spur=0.0), "reps": [{"20": _row(0.5, 0.8)}]}}
    res = {"params": {"included": ["P1", "P3"], "excluded": ["P2"], "taus_ms": [20], "min_votes": 3}, "subjects": S}
    out = FS.summarise_vote(res)
    g = out["groups"]
    assert g["all"]["n"] == 3 and g["excluded"]["n"] == 1
    e = g["all"]["tau20"]["ensemble"]
    assert e["coverage"]["mean"] == pytest.approx(100 * 1.1 / 3)
    assert e["acc50"]["mean"] == pytest.approx(85.0) and e["acc50"]["n"] == 2        # P2 has no answers
    assert e["n_subjects_without_answers"] == 1
    assert g["all"]["tau20"]["single"]["spurious_per_beat"]["mean"] == pytest.approx(100 * (0.1 + 0.1 + 0) / 3)
    assert e["acc50_beat_pooled"] == pytest.approx(100 * (0.9 * 60 + 0.8 * 50) / 110)
    pa = g["included"]["tau20"]["paired_acc50_ensemble_vs_single_pp"]
    assert pa["x_better"] == 2 and pa["mean_diff"] == pytest.approx(20.0)
    assert out["per_subject"]["P2"]["excluded"] is True


def _peak(sids, frac, med):
    return {"by_subject": {f"cv-test|{s}|cfg{c}": {"frac_within_50ms": frac[s] * (0.3 if c == "0.0" else 1),
                                                    "median_abs_ms": med[s]} for s in sids for c in FS.CFGS}}


def test_summarise_linear_fake_tree(tmp_path):
    folds = [{"test_all": ["P1", "P2"]}, {"test_all": ["P3", "P4"]}]
    excluded = {"P2"}
    fit = {"tracker": {"final": {"kind": "tracker", "s": 0.03, "mu": 3.0, "eps": 0.0}, "cv_gain_pp": 5.0,
                       "cv_gain_per_fold": [5.0] * 5, "go": True}}
    lin = {"P1": 0.5, "P2": 0.2, "P3": 0.6, "P4": 0.4}
    cw = {"P1": 0.6, "P2": 0.2, "P3": 0.7, "P4": 0.5}
    med = {"P1": 10.0, "P2": 100.0, "P3": 12.0, "P4": 30.0}
    for root, variants, frac in (("lin", ("lin", "lintrk"), lin), ("cv", ("cw7", "trk"), cw)):
        for k, f in enumerate(folds):
            for v in variants:
                d = tmp_path / root / f"fold{k}" / "B" / v
                d.mkdir(parents=True)
                json.dump(_peak(f["test_all"], frac, med), open(d / "peak_error.json", "w"))
            json.dump(fit, open(tmp_path / root / f"fold{k}" / "B" / "fit.json", "w"))
    out = FS.summarise_linear({"linear": str(tmp_path / "lin"), "cv5": str(tmp_path / "cv")}, folds, excluded)
    a = out["models"]["lintrk|all|cfg1.0"]
    assert a["per_fold_pct50"] == pytest.approx([35.0, 50.0]) and a["n"] == 4 and a["n15"] == 2
    assert out["models"]["lintrk|included|cfg1.0"]["per_fold_pct50"] == pytest.approx([50.0, 50.0])
    assert out["models"]["lintrk|all|cfg0.0"]["pct50_mean"] == pytest.approx(0.3 * 42.5)
    p = out["paired"]["lintrk_vs_trk|all"]
    assert (p["x_better"], p["y_better"], p["ties"]) == (0, 3, 1) and p["mean_diff"] == pytest.approx(-7.5)
    assert out["paired"]["lintrk_vs_trk|included"]["n"] == 3
    assert out["tracker_fits"]["fold1"]["linear"]["final"] == {"s": 0.03, "mu": 3.0, "eps": 0.0}
    assert out["per_subject"]["P2"]["excluded"] is True
