"""Tests for the R-peak localisation loss and ŷ peak score (CW-7 improvement 1)."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from cw4b_peak_error import beat_errors  # noqa: E402
from src.training.peak_loss import JMAX, PeakLocalisationLoss, beat_errors_ms, beat_table, peak_score  # noqa: E402

L = 2500


def _signal(peaks, shift=0, width=4.0):
    t = np.arange(L)
    return sum(np.exp(-0.5 * ((t - p - shift) / width) ** 2) for p in peaks).astype(np.float32)


def test_beat_table_matches_metric_intervals():
    rp = np.array([120, 530, 940, 1360, 1770, 2190])
    tab = beat_table(rp)
    assert tab.shape == (JMAX, 3)
    assert (tab[:4] == [[325, 735, 530], [735, 1150, 940], [1150, 1565, 1360], [1565, 1980, 1770]]).all()
    assert (tab[4:] == -1).all()
    assert (beat_table([100, 500]) == -1).all()
    with pytest.raises(ValueError):
        beat_table(np.arange(0, 2500, 50), jmax=JMAX)


def test_beat_errors_equal_to_metric_script():
    rng = np.random.default_rng(0)
    for _ in range(5):
        rp = np.sort(rng.choice(np.arange(50, 2450), 7, replace=False))
        s = rng.standard_normal(L)
        assert np.allclose(beat_errors_ms(s, rp), beat_errors(s, rp))


def test_beat_errors_skip_invalid_intervals_and_peak_score():
    rp = np.array([100, 500, 900, 1300])
    s = _signal(rp, shift=10)
    assert beat_errors_ms(s, rp) == [20.0, 20.0]
    valid = np.ones(L, bool); valid[600:700] = False
    assert beat_errors_ms(s, rp, valid) == [20.0]
    assert peak_score([s], [rp]) == 1.0
    assert peak_score([_signal(rp, shift=40)], [rp]) == 0.0
    assert np.isnan(peak_score([s], [rp[:2]]))


def test_loss_lower_when_peaks_aligned_and_scale_invariant():
    rp = np.array([200, 600, 1000, 1400, 1800, 2200])
    beats = torch.as_tensor(beat_table(rp))[None]
    f = PeakLocalisationLoss()
    good = torch.as_tensor(_signal(rp))[None]
    bad = torch.as_tensor(_signal(rp, shift=60))[None]
    lg, lb = f(good, beats).item(), f(bad, beats).item()
    assert 0 <= lg < lb
    assert abs(f(5 * good + 3, beats).item() - lg) < 1e-4


def test_loss_is_kl_zero_for_exact_target_shape():
    rp = np.array([200, 600, 1000, 1400])
    beats = torch.as_tensor(beat_table(rp))[None]
    f = PeakLocalisationLoss(sigma=5, tau_init=1.0)
    # p == q exactly when z/tau equals the target log-density up to a constant inside each interval
    t = np.arange(L)
    logq = np.full(L, -50.0)
    for lo, hi, r in beat_table(rp)[:2]:
        logq[lo:hi] = -0.5 * ((t[lo:hi] - r) / 5.0) ** 2
    y = torch.tensor(logq, dtype=torch.float32)[None]
    # z/tau = (y - mean) / (std * tau) equals y up to a constant when tau = 1 / std
    with torch.no_grad():
        f.log_tau.fill_(float(-torch.log(y.std())))
    assert f(y, beats).item() < 1e-3


def test_loss_gradients_padding_and_invalid():
    rp = np.array([200, 600, 1000, 1400, 1800])
    beats = torch.stack([torch.as_tensor(beat_table(rp)), torch.full((JMAX, 3), -1)])
    y = torch.randn(2, L, requires_grad=True)
    f = PeakLocalisationLoss()
    loss = f(y, beats)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(y.grad).all() and y.grad[0].abs().sum() > 0
    assert y.grad[1].abs().sum() == 0 and f.log_tau.grad is not None
    valid = torch.zeros(2, L, dtype=torch.bool)
    z = f(torch.randn(2, L, requires_grad=True), beats, valid)
    assert z.item() == 0.0 and z.requires_grad


def test_dataset_returns_beat_table(tmp_path):
    from src.data.decoder_window_dataset import DecoderWindowDataset
    C, T = 4, 60000
    rng = np.random.default_rng(0)
    rp = np.arange(100, T, 400).astype(np.int32)
    np.save(tmp_path / "P001_eeg.npy", rng.standard_normal((C, T)).astype(np.float32))
    np.save(tmp_path / "P001_ecg.npy", rng.standard_normal(T).astype(np.float32))
    np.save(tmp_path / "P001_rpeaks.npy", rp)
    ds = DecoderWindowDataset(str(tmp_path), ["P001"], n_items=5, seed=0)
    for i in range(5):
        _, _, start, _, beats = ds[i]
        local = rp[(rp >= start) & (rp < start + L)] - start
        assert (beats == beat_table(local)).all()


def test_training_with_peak_loss_and_peak_selection(tmp_path):
    from src.data.decoder_window_dataset import DecoderWindowDataset
    from src.data.subject_context_dataset import build_eval_item, load_recording
    from src.models.mixture_decoder import LAGS, MixtureDecoder
    from src.training.mixture_decoder_train import evaluate_peaks, train_mixture_decoder
    C, T = 128, 60000
    rng = np.random.default_rng(0)
    for s in ("P001", "P002", "P003"):
        np.save(tmp_path / f"{s}_eeg.npy", rng.standard_normal((C, T)).astype(np.float32))
        np.save(tmp_path / f"{s}_ecg.npy", rng.standard_normal(T).astype(np.float32))
        np.save(tmp_path / f"{s}_rpeaks.npy", np.arange(100, T, 400).astype(np.int32))
    m = MixtureDecoder(K=2)
    m.init_from(rng.standard_normal((C, len(LAGS))) * 0.01, rng.standard_normal((1, C, len(LAGS))))
    ds = DecoderWindowDataset(str(tmp_path), ["P001", "P002"], n_items=4 * 6, seed=1)
    rec = load_recording(str(tmp_path), "P003")
    starts = [40000, 34000]
    it = build_eval_item(rec, starts, context_sec=60)
    it["rpeaks"] = [rec["rpeaks"][(rec["rpeaks"] >= w) & (rec["rpeaks"] < w + L)] - w for w in starts]
    args = SimpleNamespace(batch_size=4, steps=6, eval_every=3, patience=8, lr_filters=3e-4, lr_selector=1e-3,
                           weight_decay=1e-2, l2sp=0.1, spectral_weight=0.0, peak_weight=0.5, select_by="peak",
                           warmup_steps=2, workers=0, checkpoint_dir=str(tmp_path / "ck"),
                           logdir=str(tmp_path / "tb"), seed=0)
    best = train_mixture_decoder(m, ds, {"P003": it}, args, torch.device("cpu"))
    assert 0.0 <= best <= 1.0
    ck = torch.load(tmp_path / "ck" / "best_mixture_decoder.pth", weights_only=False)
    assert "peak_loss" in ck and ck["tau"] > 0 and ck["tau"] != pytest.approx(0.3, abs=1e-9)
    per = evaluate_peaks(m, {"P003": it}, torch.device("cpu"))
    assert per["P003"] == pytest.approx(best)
    with pytest.raises(ValueError, match="rpeaks"):
        del it["rpeaks"]
        train_mixture_decoder(m, ds, {"P003": it}, args, torch.device("cpu"))
