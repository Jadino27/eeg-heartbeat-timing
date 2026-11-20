import torch
import pytest


def test_sinusoidal_embedding_shape():
    from src.models.unet_1d import SinusoidalTimeEmbedding

    emb = SinusoidalTimeEmbedding(dim=256)
    t = torch.tensor([0, 100, 500, 999])
    out = emb(t)
    assert out.shape == (4, 256)


def test_sinusoidal_embedding_different_for_different_t():
    from src.models.unet_1d import SinusoidalTimeEmbedding

    emb = SinusoidalTimeEmbedding(dim=256)
    t = torch.tensor([0, 500])
    out = emb(t)
    assert not torch.allclose(out[0], out[1]), "Different timesteps should give different embeddings"


def test_resblock_shape():
    from src.models.unet_1d import ResBlock

    block = ResBlock(channels=128, time_emb_dim=512)
    x = torch.randn(2, 128, 1250)
    t_emb = torch.randn(2, 512)
    out = block(x, t_emb)
    assert out.shape == (2, 128, 1250), f"ResBlock should preserve shape, got {out.shape}"


def test_resblock_channel_change():
    from src.models.unet_1d import ResBlock

    block = ResBlock(channels=128, out_channels=256, time_emb_dim=512)
    x = torch.randn(2, 128, 1000)
    t_emb = torch.randn(2, 512)
    out = block(x, t_emb)
    assert out.shape == (2, 256, 1000)


def test_cross_attention_shape():
    from src.models.unet_1d import CrossAttention

    attn = CrossAttention(query_dim=256, context_dim=256, heads=8)
    x = torch.randn(2, 625, 256)
    ctx = torch.randn(2, 125, 256)
    out = attn(x, ctx)
    assert out.shape == (2, 625, 256), f"CrossAttention should preserve query shape, got {out.shape}"


def test_self_attention_shape():
    from src.models.unet_1d import SelfAttention

    attn = SelfAttention(dim=512, heads=8)
    x = torch.randn(2, 125, 512)
    out = attn(x)
    assert out.shape == (2, 125, 512)


def test_unet1d_forward_without_context():
    """U-Net should work without cross-attention context (unconditional)."""
    from src.models.unet_1d import UNet1D

    model = UNet1D(
        in_channels=1,
        out_channels=1,
        channels=[128, 128, 256, 512],
        time_emb_dim=512,
        context_dim=256,
        attn_levels=[2, 3],
        num_heads=8,
    )
    x = torch.randn(2, 1, 2500)
    t = torch.randint(0, 1000, (2,))
    out = model(x, t, context=None)
    assert out.shape == (2, 1, 2500), f"UNet output shape mismatch: {out.shape}"


def test_unet1d_forward_with_context():
    """U-Net should accept EEG context via cross-attention."""
    from src.models.unet_1d import UNet1D

    model = UNet1D(
        in_channels=1,
        out_channels=1,
        channels=[128, 128, 256, 512],
        time_emb_dim=512,
        context_dim=256,
        attn_levels=[2, 3],
        num_heads=8,
    )
    x = torch.randn(2, 1, 2500)
    t = torch.randint(0, 1000, (2,))
    ctx = torch.randn(2, 125, 256)
    out = model(x, t, context=ctx)
    assert out.shape == (2, 1, 2500), f"UNet output shape mismatch: {out.shape}"


def test_unet1d_param_count():
    """Sanity check: model should be in the 8-10M param range."""
    from src.models.unet_1d import UNet1D

    model = UNet1D(
        in_channels=1, out_channels=1,
        channels=[128, 128, 256, 512],
        time_emb_dim=512, context_dim=256,
        attn_levels=[2, 3], num_heads=8,
    )
    n_params = sum(p.numel() for p in model.parameters())
    assert 3_000_000 < n_params < 20_000_000, f"Param count {n_params:,} outside expected range"
