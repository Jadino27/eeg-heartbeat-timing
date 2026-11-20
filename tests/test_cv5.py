"""Tests for the subject-wise CV helpers (scripts/cv5_*.py)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from cv5_folds import make_folds  # noqa: E402


def _subjects(n=69, n_exc=15, seed=0):
    rng = np.random.default_rng(seed)
    sids = [f"P{i:03d}" for i in range(1, n + 1)]
    groups = {s: int(rng.integers(2)) for s in sids}
    excluded = sorted(rng.choice(sids, n_exc, replace=False).tolist())
    return sids, groups, excluded


def test_folds_partition_and_arms():
    sids, groups, excluded = _subjects()
    out = make_folds(sids, groups, excluded, n_folds=5, heldout_frac=0.15, seed=2026)
    folds = out["folds"]
    assert len(folds) == 5
    tests = [set(f["test_all"]) for f in folds]
    assert set().union(*tests) == set(sids) and sum(len(t) for t in tests) == len(sids)       # partition
    inc = set(sids) - set(excluded)
    for f in folds:
        t, ho = set(f["test_all"]), set(f["heldout"])
        assert set(f["test_A"]) == t & inc
        assert ho <= inc and not ho & t                                                      # held-out: included, not test
        assert set(f["train_A"]) == (inc - t) - ho
        assert set(f["train_B"]) == (set(sids) - t) - ho
        assert not set(f["train_B"]) & set(f["heldout"]) and not set(f["train_B"]) & t
        assert len(f["train_A"]) >= 32                                                       # generator batch constraint
    sizes = [len(t) for t in tests]
    assert max(sizes) - min(sizes) <= 1
    exc_per_fold = [len(set(f["test_all"]) & set(excluded)) for f in folds]
    assert max(exc_per_fold) - min(exc_per_fold) <= 1                                        # stratified by inclusion


def test_folds_deterministic_and_group_balanced():
    sids, groups, excluded = _subjects(seed=3)
    a = make_folds(sids, groups, excluded, seed=7)
    b = make_folds(sids, groups, excluded, seed=7)
    assert a == b
    for g in (0, 1):
        n = [sum(groups[s] == g for s in f["test_all"]) for f in a["folds"]]
        assert max(n) - min(n) <= 2


def _toy_dataset(lengths, sids):
    import torch  # noqa: F401
    class DS:
        pass
    ds = DS()
    ds.subjects = list(sids)
    ds.recordings = [{"length": L, "eeg": np.zeros((1, L), np.float32), "ecg": np.zeros(L, np.float32)} for L in lengths]
    ds.rpeaks = [np.arange(100, L, 400) for L in lengths]
    return ds


def test_window_seed_sid_mode_is_position_independent():
    from src.main_eval_diffusion import sample_deterministic_windows
    a = _toy_dataset([60000, 70000, 80000], ["P010", "P020", "P030"])
    b = _toy_dataset([80000, 60000], ["P030", "P010"])
    wa = sample_deterministic_windows(a, 2, 20, 42, sid_seed=True)
    wb = sample_deterministic_windows(b, 0, 20, 42, sid_seed=True)
    assert [w[3] for w in wa] == [w[3] for w in wb]
    # default (index) mode unchanged: position-dependent
    assert [w[3] for w in sample_deterministic_windows(a, 2, 20, 42)] == \
           [w[3] for w in sample_deterministic_windows(a, 2, 20, 42, sid_seed=False)]


def test_sid_seed_value():
    from src.main_eval_diffusion import subject_seed_offset
    assert subject_seed_offset("P047", 5, sid_seed=True) == 47
    assert subject_seed_offset("P047", 5, sid_seed=False) == 5


def test_crossfit_layout_on_synthetic_data(tmp_path):
    import json as _json
    from cv5_crossfit import build_crossfit
    rng = np.random.default_rng(0)
    sids = [f"P{i:03d}" for i in range(1, 11)]
    for s in sids:
        T = 6000
        np.save(tmp_path / f"{s}_eeg.npy", rng.standard_normal((128, T)).astype(np.float32))
        np.save(tmp_path / f"{s}_ecg.npy", rng.standard_normal(T).astype(np.float32))
    out = build_crossfit(str(tmp_path), sids, alpha=0.1)
    folds = _json.loads(out["folds"])
    assert folds == [sorted(sids)[i::5] for i in range(5)]
    assert out["W_k"].shape == (5, 128, 51) and out["W_all"].shape == (128, 51)
    assert np.isfinite(out["W_k"]).all() and not np.allclose(out["W_k"][0], out["W_k"][1])

def test_summary_arm_stats():
    from cv5_summary import arm_stats
    P = {"cv-test|P001|cfg3.0": {"median_abs_ms": 10.0, "frac_within_50ms": 0.8},
         "cv-test|P002|cfg3.0": {"median_abs_ms": 150.0, "frac_within_50ms": 0.2}}
    s = arm_stats(P, ["P001", "P002"], "3.0")
    assert s["pct50"] == pytest.approx(50.0) and s["n15"] == 1 and s["mom"] == pytest.approx(80.0)
    s1 = arm_stats(P, ["P001"], "3.0")
    assert s1["pct50"] == pytest.approx(80.0)


def test_accumulate_torch_equals_numpy():
    import torch
    from cv5_crossfit import accumulate_torch
    from pooled_decoder import accumulate
    rng = np.random.default_rng(1)
    eeg = rng.standard_normal((128, 7000))
    ecg = rng.standard_normal(7000)
    a = accumulate(eeg, ecg, 4900)
    b = accumulate_torch(eeg, ecg, 4900, torch.device("cpu"))
    assert a["n"] == b["n"]
    for k in ("XtX", "Xty", "sx"):
        assert np.allclose(a[k], b[k], rtol=1e-10, atol=1e-8), k
    assert np.isclose(a["sy"], b["sy"]) and np.isclose(a["syy"], b["syy"])


def test_summary_main_on_fake_tree(tmp_path):
    import json as _json
    import subprocess
    rng = np.random.default_rng(5)
    sids = [f"P{i:03d}" for i in range(1, 21)]
    excluded = sids[:4]
    folds = {"folds": [{"test_all": sids[k::5], "test_A": [s for s in sids[k::5] if s not in excluded]} for k in range(5)]}
    _json.dump(folds, open(tmp_path / "folds.json", "w"))
    root = tmp_path / "cv5"
    for k in range(5):
        for arm in ("A", "B"):
            test = folds["folds"][k]["test_A" if arm == "A" else "test_all"]
            os.makedirs(root / f"fold{k}" / arm, exist_ok=True)
            _json.dump({"tracker": {"final": {"s": 0.03, "mu": 3.0, "eps": 0.0}, "cv_gain_pp": 5.0}},
                       open(root / f"fold{k}" / arm / "fit.json", "w"))
            for v in ("cw7", "trk"):
                d = root / f"fold{k}" / arm / v
                os.makedirs(d, exist_ok=True)
                by = {f"cv-test|{s}|cfg{c}": {"median_abs_ms": float(rng.uniform(5, 200)), "frac_within_50ms": float(rng.uniform())}
                      for s in test for c in ("0.0", "1.0", "2.0", "3.0")}
                _json.dump({"by_subject": by}, open(d / "peak_error.json", "w"))
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "cv5_summary.py")
    r = subprocess.run([sys.executable, script, "--root", str(root), "--folds", str(tmp_path / "folds.json"),
                        "--fig", str(tmp_path / "fig.png")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = _json.load(open(root / "cv5_summary.json"))
    for key in ("A|cw7|included|cfg3.0", "B|cw7|all|cfg3.0", "B|cw7|included|cfg3.0", "A|trk|included|cfg1.0",
                "B|trk|included|cfg1.0", "A|cw7|included|cfg0.0"):
        assert key in out and len(out[key]["per_fold_pct50"]) == 5
    assert out["A|cw7|included|cfg3.0"]["n"] == 16 and out["B|cw7|all|cfg3.0"]["n"] == 20
    assert set(out["B|cw7|included|cfg3.0"]["per_subject_median_ms"]) == set(out["A|cw7|included|cfg3.0"]["per_subject_median_ms"])
    assert (tmp_path / "fig.png").exists() and len(out["tracker_fits"]) == 10
