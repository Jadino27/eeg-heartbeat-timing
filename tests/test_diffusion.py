"""Tests for GaussianDiffusion: cosine schedule, forward process, DDIM sampling."""
import torch
import pytest


def test_cosine_schedule_shape_and_bounds():
    """alpha_bar should be (T+1,), monotonically decreasing, in (0, 1)."""
    from src.models.diffusion import cosine_schedule

    alpha_bar = cosine_schedule(T=1000, s=0.008)
    assert alpha_bar.shape == (1001,)
    assert alpha_bar[0] > 0.999, "alpha_bar[0] should be ~1 (no noise)"
    assert alpha_bar[-1] < 0.01, "alpha_bar[T] should be ~0 (pure noise)"
    # Monotonically decreasing
    diffs = alpha_bar[1:] - alpha_bar[:-1]
    assert (diffs <= 0).all(), "alpha_bar must be monotonically decreasing"


def test_q_sample_adds_noise():
    """Forward process should mix signal and noise according to schedule."""
    from src.models.diffusion import GaussianDiffusion

    diff = GaussianDiffusion(T=1000)
    x_0 = torch.randn(4, 1, 2500)

    # At t=0, x_t should be very close to x_0
    noise = torch.randn_like(x_0)
    t = torch.zeros(4, dtype=torch.long)
    x_t = diff.q_sample(x_0, t, noise)
    assert torch.allclose(x_t, x_0, atol=0.05), "t=0 should barely add noise"

    # At t=T-1, x_t should be mostly noise
    t_max = torch.full((4,), 999, dtype=torch.long)
    x_t_max = diff.q_sample(x_0, t_max, noise)
    # The signal component should be nearly zero
    alpha_bar_T = diff.alpha_bar[999]
    signal_scale = alpha_bar_T.sqrt()
    assert signal_scale < 0.1, f"At t=999, signal scale should be tiny, got {signal_scale}"


def test_q_sample_shape():
    """q_sample output should match input shape."""
    from src.models.diffusion import GaussianDiffusion

    diff = GaussianDiffusion(T=100)
    x_0 = torch.randn(8, 1, 2500)
    t = torch.randint(0, 100, (8,))
    noise = torch.randn_like(x_0)
    x_t = diff.q_sample(x_0, t, noise)
    assert x_t.shape == x_0.shape


def test_loss_computation():
    """Training loss should be a scalar >= 0."""
    from src.models.diffusion import GaussianDiffusion

    diff = GaussianDiffusion(T=100)
    # Fake a perfect noise predictor (returns the actual noise)
    noise = torch.randn(4, 1, 2500)
    predicted_noise = noise.clone()
    loss = diff.training_loss(predicted_noise, noise)
    assert loss.shape == ()
    assert loss.item() < 1e-6, "Perfect prediction should give ~0 loss"

    # Bad predictor should give positive loss
    bad_pred = torch.randn(4, 1, 2500)
    loss_bad = diff.training_loss(bad_pred, noise)
    assert loss_bad.item() > 0.1


def test_ddim_sample_shape():
    """DDIM sampling should produce the correct output shape."""
    from src.models.diffusion import GaussianDiffusion

    diff = GaussianDiffusion(T=100)

    # Dummy denoise function: just returns zeros (bad but shape-correct)
    def dummy_denoise_fn(x_t, t_batch):
        return torch.zeros_like(x_t)

    result = diff.ddim_sample(
        denoise_fn=dummy_denoise_fn,
        shape=(2, 1, 2500),
        num_steps=10,
        device=torch.device("cpu"),
    )
    assert result.shape == (2, 1, 2500)
