"""Tests for diffusion training loop (EMA, train_diffusion)."""
import os
import tempfile
import torch
import pytest


class FakeDataset(torch.utils.data.Dataset):
    """Minimal dataset returning (eeg, ecg, subject_idx) tuples."""

    def __init__(self, n=16):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        eeg = torch.randn(128, 2500)
        ecg = torch.randn(1, 2500)
        return eeg, ecg, idx


def test_ema_update():
    """EMA should track model weights with exponential decay."""
    from src.training.diffusion_train import EMA

    model = torch.nn.Linear(10, 10)
    ema = EMA(model, decay=0.9)

    # After one update, EMA should differ from model
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema.update(model)
    # EMA = 0.9 * initial + 0.1 * 1.0 -- should be between initial and 1.0
    assert not torch.allclose(ema.shadow["weight"], model.weight)


def test_ema_apply_and_restore():
    """EMA apply/restore should swap weights without permanent change."""
    from src.training.diffusion_train import EMA

    model = torch.nn.Linear(10, 10)
    original_weight = model.weight.data.clone()
    ema = EMA(model, decay=0.5)

    with torch.no_grad():
        model.weight.fill_(99.0)
    ema.update(model)  # shadow = 0.5 * original + 0.5 * 99

    ema.apply(model)
    assert not torch.allclose(model.weight.data, torch.full_like(model.weight, 99.0))

    ema.restore(model)
    assert torch.allclose(model.weight.data, torch.full_like(model.weight, 99.0))


def test_training_smoke():
    """Training loop should run 2 epochs without error on fake data."""
    from src.training.diffusion_train import train_diffusion
    from src.models.cardio_wave import CardioWave

    model = CardioWave(
        unet_channels=(32, 32, 64, 64),  # tiny for speed
        T=100,
    )

    dataset = FakeDataset(n=8)
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, drop_last=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        args = type("Args", (), {
            "lr": 1e-4,
            "weight_decay": 1e-2,
            "epochs": 2,
            "patience": 5,
            "warmup_steps": 0,
            "ema_decay": 0.999,
            "logdir": os.path.join(tmpdir, "runs"),
            "ddim_steps": 5,
            "cfg_scale": 1.0,
            "val_samples": 2,
        })()

        save_dir = os.path.join(tmpdir, "checkpoints")
        best_epoch = train_diffusion(
            args, model, loader, loader, save_dir, device=torch.device("cpu"),
        )
        assert best_epoch >= 1
        assert os.path.exists(os.path.join(save_dir, "best_diffusion.pth"))
