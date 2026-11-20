"""Tests for CardioDetect model and components."""
import torch
import pytest


def test_cardio_detect_forward_shapes():
    """CardioDetect produces correct output shapes."""
    from src.models.cardio_detect import CardioDetect
    model = CardioDetect(in_channels=128, d_model=256, n_heads=8, n_layers=4)
    x = torch.randn(4, 128, 2500)
    heatmap, embedding, features = model(x)
    assert heatmap.shape == (4, 1, 2500), f"heatmap shape: {heatmap.shape}"
    assert embedding.shape == (4, 128), f"embedding shape: {embedding.shape}"
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0


def test_cardio_detect_heatmap_gradient_flows():
    """Gradient flows from heatmap loss to all conv layers."""
    from src.models.cardio_detect import CardioDetect
    model = CardioDetect(in_channels=128, d_model=256, n_heads=8, n_layers=4)
    x = torch.randn(2, 128, 2500)
    heatmap, _, _ = model(x)
    loss = heatmap.mean()
    loss.backward()
    assert model.temporal_conv[0].weight.grad is not None
    assert model.spatial_conv[0].weight.grad is not None


def test_cardio_detect_embedding_l2_normalized():
    """Contrastive embeddings are L2-normalized."""
    from src.models.cardio_detect import CardioDetect
    model = CardioDetect(in_channels=128, d_model=256, n_heads=8, n_layers=4)
    x = torch.randn(4, 128, 2500)
    _, embedding, _ = model(x)
    norms = torch.norm(embedding, dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)


def test_binary_dann_forward():
    """BinaryDANN predicts same/different subject from embedding pairs."""
    from src.models.dann import BinaryDANN
    dann = BinaryDANN(embed_dim=128, hidden_dim=64)
    emb_a = torch.randn(4, 128)
    emb_b = torch.randn(4, 128)
    prob = dann(emb_a, emb_b, lam=1.0)
    assert prob.shape == (4, 1), f"DANN output shape: {prob.shape}"
    assert prob.min() >= 0.0 and prob.max() <= 1.0


def test_binary_dann_gradient_reversal():
    """GRL reverses gradient direction."""
    from src.models.dann import BinaryDANN
    dann = BinaryDANN(embed_dim=128, hidden_dim=64)
    emb = torch.randn(2, 128, requires_grad=True)
    prob = dann(emb, emb, lam=1.0)
    loss = prob.sum()
    loss.backward()
    assert emb.grad is not None
    assert emb.grad.abs().sum() > 0


def test_weighted_mse_loss():
    """WeightedMSE upweights R-peak samples."""
    from src.training.cardiodetect_train import WeightedMSELoss
    loss_fn = WeightedMSELoss(alpha=5.0)
    pred = torch.zeros(2, 1, 100)
    target = torch.zeros(2, 1, 100)
    target[0, 0, 50] = 1.0
    loss = loss_fn(pred, target)
    assert loss.item() > 0
    loss_perfect = loss_fn(target, target)
    assert loss_perfect.item() < 1e-6


def test_make_rpeak_heatmap():
    """Gaussian heatmap generation from R-peak indices."""
    from src.training.cardiodetect_train import make_rpeak_heatmap
    peaks = [500, 1000, 1500]
    heatmap = make_rpeak_heatmap(peaks, length=2500, sigma=10)
    assert heatmap.shape == (2500,)
    assert heatmap.max() <= 1.0
    assert heatmap.min() >= 0.0
    assert heatmap[500] > 0.9
    assert heatmap[1000] > 0.9
    assert heatmap[250] < 0.01


def test_extract_peaks_from_heatmap():
    """Peak extraction from predicted heatmap."""
    from src.training.cardiodetect_train import make_rpeak_heatmap, extract_peaks
    true_peaks = [500, 1000, 1500]
    heatmap = make_rpeak_heatmap(true_peaks, length=2500, sigma=10)
    detected = extract_peaks(heatmap, threshold=0.3, min_distance=200)
    assert len(detected) == 3
    for tp, dp in zip(true_peaks, sorted(detected)):
        assert abs(tp - dp) < 5


def test_rpeak_f1_perfect():
    """Perfect detection gives F1 = 1.0."""
    from src.training.cardiodetect_train import rpeak_f1
    pred = [500, 1000, 1500]
    true = [500, 1000, 1500]
    result = rpeak_f1(pred, true, tolerance=13)
    assert result["f1"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0


def test_rpeak_f1_with_errors():
    """F1 handles false positives and false negatives."""
    from src.training.cardiodetect_train import rpeak_f1
    pred = [500, 800, 1000]  # 800 is FP
    true = [500, 1000, 1500]  # 1500 is FN
    result = rpeak_f1(pred, true, tolerance=13)
    assert result["n_tp"] == 2
    assert result["n_fp"] == 1
    assert result["n_fn"] == 1
    assert 0 < result["f1"] < 1.0


def test_augmentation_amplitude_scaling():
    """Amplitude scaling changes magnitude but preserves shape."""
    from src.training.cardiodetect_train import augment_eeg
    torch.manual_seed(42)
    x = torch.randn(2, 128, 2500)
    x_aug = augment_eeg(x, amp_scale=(0.8, 1.2), jitter_samples=0, channel_drop_p=0.0)
    assert x_aug.shape == x.shape
    assert not torch.equal(x, x_aug)
    r = torch.corrcoef(torch.stack([x[0, 0], x_aug[0, 0]]))[0, 1]
    assert r > 0.99


def test_augmentation_channel_dropout():
    """Channel dropout zeros entire channels."""
    from src.training.cardiodetect_train import augment_eeg
    torch.manual_seed(0)
    x = torch.ones(2, 128, 2500)
    x_aug = augment_eeg(x, amp_scale=None, jitter_samples=0, channel_drop_p=0.5)
    zero_channels = (x_aug[0].abs().sum(dim=1) == 0).sum().item()
    assert zero_channels > 0, "No channels were dropped"
    assert zero_channels < 128, "All channels were dropped"
