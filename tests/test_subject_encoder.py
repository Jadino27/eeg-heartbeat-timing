"""Tests for CW-5 condition ops and SubjectEncoder."""
import numpy as np
import torch


def _np_apply_kernel(z, w):
    """Reference: identical to src.data.make_virtual_channel.apply_kernel."""
    lags = np.arange(-50, 51, 2)
    T = len(z)
    out = np.zeros(T)
    t = np.arange(50, T - 50)
    out[t] = z[t[:, None] + lags[None, :]] @ w
    return out


def test_apply_kernel_torch_matches_numpy_with_edges():
    from src.models.subject_encoder import apply_kernel_torch
    rng = np.random.RandomState(0)
    z = rng.randn(3000)
    w = rng.randn(51)
    ref = _np_apply_kernel(z, w)
    out = apply_kernel_torch(torch.tensor(z)[None], torch.tensor(w)[None], pad_edges=True)[0].numpy()
    np.testing.assert_allclose(out, ref, atol=1e-9)


def test_apply_kernel_torch_valid_length():
    from src.models.subject_encoder import apply_kernel_torch
    z = torch.randn(2, 2600, dtype=torch.float64)
    k = torch.randn(2, 51, dtype=torch.float64)
    assert apply_kernel_torch(z, k).shape == (2, 2500)


def test_robust_stats_match_numpy():
    from src.models.subject_encoder import robust_stats
    x = np.random.RandomState(1).randn(4, 1001)
    med, iqr = robust_stats(torch.tensor(x))
    np.testing.assert_allclose(med.numpy(), np.median(x, axis=1), atol=1e-12)
    np.testing.assert_allclose(iqr.numpy(), np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1), atol=1e-12)


def test_apply_condition_reproduces_oracle_pipeline():
    """Whole recording as context + window cut with margins == numpy oracle pipeline sliced."""
    from src.models.subject_encoder import apply_condition
    rng = np.random.RandomState(2)
    C, T = 8, 12000
    x = rng.randn(C, T)
    s = rng.randn(C); s /= np.linalg.norm(s)
    w = rng.randn(51)
    # numpy oracle pipeline (make_virtual_channel)
    z = s @ x
    z = np.clip((z - np.median(z)) / (np.percentile(z, 75) - np.percentile(z, 25)), -10, 10)
    y = _np_apply_kernel(z, w)
    y = np.clip((y - np.median(y)) / (np.percentile(y, 75) - np.percentile(y, 25)), -10, 10)
    start = 6000
    win = x[:, start - 50:start + 2500 + 50]
    out = apply_condition(torch.tensor(s)[None], torch.tensor(w)[None],
                          torch.tensor(win)[None, None], torch.tensor(x)[None],
                          ctx_is_recording=True)[0, 0].numpy()
    np.testing.assert_allclose(out, y[start:start + 2500], atol=1e-8)


def test_apply_condition_recording_end_mask():
    """Window touching the end: invalid samples become the scaled value of 0, as in the oracle."""
    from src.models.subject_encoder import apply_condition
    rng = np.random.RandomState(3)
    C, T = 4, 8000
    x = rng.randn(C, T)
    s = rng.randn(C); s /= np.linalg.norm(s)
    w = rng.randn(51)
    z = s @ x
    z = np.clip((z - np.median(z)) / (np.percentile(z, 75) - np.percentile(z, 25)), -10, 10)
    y = _np_apply_kernel(z, w)
    y = np.clip((y - np.median(y)) / (np.percentile(y, 75) - np.percentile(y, 25)), -10, 10)
    start = T - 2500
    win = np.concatenate([x[:, start - 50:], np.zeros((C, 50))], axis=1)   # right margin beyond the end
    valid = np.ones(2500, dtype=bool); valid[2500 - 50:] = False           # t >= T-50 invalid
    out = apply_condition(torch.tensor(s)[None], torch.tensor(w)[None],
                          torch.tensor(win)[None, None], torch.tensor(x)[None],
                          valid=torch.tensor(valid)[None, None],
                          ctx_is_recording=True)[0, 0].numpy()
    np.testing.assert_allclose(out, y[start:], atol=1e-8)


def test_apply_condition_precomputed_stats():
    """Whole-recording stats computed in NumPy (as --params-only) == context stats of the recording."""
    from src.models.subject_encoder import apply_condition
    rng = np.random.RandomState(4)
    x = rng.randn(4, 6000); s = rng.randn(4); s /= np.linalg.norm(s); w = rng.randn(51)
    z_raw = s @ x
    z_med = np.median(z_raw)
    z_iqr = np.percentile(z_raw, 75) - np.percentile(z_raw, 25)
    z = np.clip((z_raw - z_med) / z_iqr, -10, 10)
    y_raw = _np_apply_kernel(z, w)
    y_med = np.median(y_raw)
    y_iqr = np.percentile(y_raw, 75) - np.percentile(y_raw, 25)
    stats = tuple(torch.tensor([v]) for v in (z_med, z_iqr, y_med, y_iqr))
    win = torch.tensor(x[:, 1000 - 50:3500 + 50])[None, None]
    st, wt = torch.tensor(s)[None], torch.tensor(w)[None]
    a = apply_condition(st, wt, win, torch.tensor(x)[None], ctx_is_recording=True)
    b = apply_condition(st, wt, win, None, stats=stats)
    torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-8)


def test_subject_encoder_shapes_and_norm():
    from src.models.subject_encoder import SubjectEncoder
    m = SubjectEncoder()
    x = torch.randn(2, 128, 30000)
    s, k = m(x)
    assert s.shape == (2, 128) and k.shape == (2, 51)
    torch.testing.assert_close(s.norm(dim=1), torch.ones(2), atol=1e-5, rtol=0)


def test_spatial_head_is_permutation_equivariant():
    """No electrode identity: permuting input channels permutes s identically."""
    from src.models.subject_encoder import SubjectEncoder
    torch.manual_seed(0)
    m = SubjectEncoder().eval()
    x = torch.randn(1, 128, 6000)
    perm = torch.randperm(128)
    with torch.no_grad():
        s, k = m(x)
        s_p, k_p = m(x[:, perm])
    torch.testing.assert_close(s_p[0], s[0][perm], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(k_p, k, atol=1e-5, rtol=1e-4)


def test_subject_encoder_accepts_other_context_lengths():
    from src.models.subject_encoder import SubjectEncoder
    m = SubjectEncoder().eval()
    with torch.no_grad():
        for L in (15000, 60000):
            s, k = m(torch.randn(1, 128, L))
            assert s.shape == (1, 128) and k.shape == (1, 51)


def test_subject_encoder_param_count():
    from src.models.subject_encoder import SubjectEncoder
    n = sum(p.numel() for p in SubjectEncoder().parameters())
    assert 2e5 < n < 1.5e6, n


def _np_pipeline(x, s, w):
    """NumPy oracle pipeline on a whole recording (two-step robust scaling)."""
    z = s @ x
    z = np.clip((z - np.median(z)) / (np.percentile(z, 75) - np.percentile(z, 25)), -10, 10)
    y = _np_apply_kernel(z, w)
    return np.clip((y - np.median(y)) / (np.percentile(y, 75) - np.percentile(y, 25)), -10, 10)


def test_batched_condition_matches_per_element_loop():
    from src.models.subject_encoder import apply_condition, raw_condition
    rng = np.random.RandomState(5)
    B, W, C, T = 3, 2, 6, 9000
    xs = rng.randn(B, C, T)
    S = rng.randn(B, C); S /= np.linalg.norm(S, axis=1, keepdims=True)
    K = rng.randn(B, 51)
    starts = [[100, 5000], [60, 6400], [3000, 6450]]
    x_win = np.stack([np.stack([xs[b][:, st - 50:st + 2500 + 50] for st in starts[b]]) for b in range(B)])
    s_t, k_t = torch.tensor(S), torch.tensor(K)
    raw = raw_condition(s_t, k_t, torch.tensor(x_win)).numpy()
    cond = apply_condition(s_t, k_t, torch.tensor(x_win), torch.tensor(xs), ctx_is_recording=True).numpy()
    for b in range(B):
        y_full = _np_pipeline(xs[b], S[b], K[b])
        for w_i, st in enumerate(starts[b]):
            z = S[b] @ x_win[b, w_i]
            ref_raw = _np_apply_kernel(z, K[b])[50:-50]
            np.testing.assert_allclose(raw[b, w_i], ref_raw, atol=1e-8)
            np.testing.assert_allclose(cond[b, w_i], y_full[st:st + 2500], atol=1e-8)


def test_apply_condition_recording_start_mask():
    """Window starting at sample 0: left margin zero-padded, first 50 outputs invalid (oracle zeros)."""
    from src.models.subject_encoder import apply_condition
    rng = np.random.RandomState(6)
    C, T = 4, 8000
    x = rng.randn(C, T)
    s = rng.randn(C); s /= np.linalg.norm(s)
    w = rng.randn(51)
    y = _np_pipeline(x, s, w)
    win = np.concatenate([np.zeros((C, 50)), x[:, :2500 + 50]], axis=1)
    valid = np.ones(2500, dtype=bool); valid[:50] = False
    out = apply_condition(torch.tensor(s)[None], torch.tensor(w)[None],
                          torch.tensor(win)[None, None], torch.tensor(x)[None],
                          valid=torch.tensor(valid)[None, None],
                          ctx_is_recording=True)[0, 0].numpy()
    np.testing.assert_allclose(out, y[:2500], atol=1e-8)


def test_gradients_reach_both_heads():
    from src.models.subject_encoder import SubjectEncoder, raw_condition
    torch.manual_seed(0)
    m = SubjectEncoder()
    ctx = torch.randn(2, 128, 6000)
    wins = torch.randn(2, 2, 128, 2600)
    s, k = m(ctx)
    out = raw_condition(s, k, wins)
    loss = (out * torch.randn_like(out)).mean()
    loss.backward()
    for head in (m.spatial, m.temporal):
        total = 0.0
        for name, p in head.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name
            total += p.grad.norm().item() ** 2
        assert total ** 0.5 > 0
