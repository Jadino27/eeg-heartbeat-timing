"""Tests for scripts/consensus_samples.py."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from consensus_samples import combine, consensus  # noqa: E402


def _write(path, gen3, start=(0, 2500)):
    n = len(start)
    np.savez(path, **{"P001/gen_3.0": gen3, "P001/gen_0.0": gen3 * 0, "P001/ecg": np.ones((n, 4), np.float32),
                      "P001/cond": np.zeros((n, 1, 4), np.float32), "P001/start": np.asarray(start),
                      "P001/rpeaks": np.asarray([1, 2]), "P001/rpeaks_n": np.asarray([1, 1])})
    return str(path)


def test_consensus_mean_and_median():
    stack = np.array([[[0., 1.]], [[0., 2.]], [[3., 9.]]])
    np.testing.assert_allclose(consensus(stack, "mean"), [[1., 4.]])
    np.testing.assert_allclose(consensus(stack, "median"), [[0., 2.]])
    with pytest.raises(ValueError):
        consensus(stack, "max")


def test_single_run_is_identity(tmp_path):
    g = np.random.default_rng(0).normal(size=(2, 4)).astype(np.float32)
    out = combine([_write(tmp_path / "a.npz", g)], "median", ["3.0"])
    np.testing.assert_array_equal(out["P001/gen_3.0"], g)
    np.testing.assert_array_equal(out["P001/start"], [0, 2500])


def test_median_ignores_one_outlier_peak(tmp_path):
    base = np.zeros((2, 4), np.float32); base[:, 1] = 1
    outlier = np.zeros((2, 4), np.float32); outlier[:, 3] = 5
    paths = [_write(tmp_path / f"{i}.npz", base) for i in range(2)] + [_write(tmp_path / "o.npz", outlier)]
    out = combine(paths, "median", ["3.0"])
    assert (out["P001/gen_3.0"].argmax(axis=1) == 1).all()


def test_different_windows_rejected(tmp_path):
    g = np.zeros((2, 4), np.float32)
    a = _write(tmp_path / "a.npz", g, start=(0, 2500))
    b = _write(tmp_path / "b.npz", g, start=(10, 2500))
    with pytest.raises(ValueError, match="different windows"):
        combine([a, b], "mean", ["3.0"])
