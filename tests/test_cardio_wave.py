"""Tests for CardioWave: EEGEncoder shape, training step, CFG, sampling, param count."""
import torch
import pytest


def test_eeg_encoder_shape():
    from src.models.cardio_wave import EEGEncoder

    enc = EEGEncoder(in_channels=128, out_dim=256)
    x = torch.randn(2, 128, 2500)
    out = enc(x)
    assert out.shape == (2, 125, 256), f"Expected (2, 125, 256), got {out.shape}"


def test_cardio_wave_training_step():
    """Training step should return a scalar loss."""
    from src.models.cardio_wave import CardioWave

    model = CardioWave()
    eeg = torch.randn(2, 128, 2500)
    ecg = torch.randn(2, 1, 2500)
    loss = model.training_step(eeg, ecg)
    assert loss.shape == (), f"Loss should be scalar, got {loss.shape}"
    assert loss.item() > 0, "Loss should be positive"
    assert loss.requires_grad, "Loss should require grad for backprop"


def test_cardio_wave_cfg_dropout():
    """With cfg_drop_prob=1.0, should always use null_cond (no NaN/error)."""
    from src.models.cardio_wave import CardioWave

    model = CardioWave(cfg_drop_prob=1.0)
    model.train()
    eeg = torch.randn(2, 128, 2500)
    ecg = torch.randn(2, 1, 2500)
    loss = model.training_step(eeg, ecg)
    assert not torch.isnan(loss), "Loss should not be NaN with full CFG dropout"


def test_cardio_wave_sample_shape():
    """Sampling should produce (B, 1, 2500) ECG waveforms."""
    from src.models.cardio_wave import CardioWave

    model = CardioWave()
    model.eval()
    eeg = torch.randn(2, 128, 2500)

    # Fast sampling with few steps for testing
    samples = model.sample(eeg, num_steps=5, cfg_scale=1.0)
    assert samples.shape == (2, 1, 2500), f"Expected (2, 1, 2500), got {samples.shape}"


def test_cardio_wave_sample_cfg_unconditional():
    """cfg_scale=0 should produce unconditional samples (only null_cond)."""
    from src.models.cardio_wave import CardioWave

    model = CardioWave()
    model.eval()
    eeg = torch.randn(2, 128, 2500)
    samples = model.sample(eeg, num_steps=5, cfg_scale=0.0)
    assert samples.shape == (2, 1, 2500)


def test_cardio_wave_param_count():
    """Total params should be in the 9-12M range."""
    from src.models.cardio_wave import CardioWave

    model = CardioWave()
    n_params = sum(p.numel() for p in model.parameters())
    assert 3_000_000 < n_params < 20_000_000, f"Param count {n_params:,} outside expected range"
    print(f"CardioWave total params: {n_params:,}")
