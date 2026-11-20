"""Tests for CW-5 training utilities."""
import numpy as np
import torch


def test_corr_loss_properties():
    from src.training.subject_encoder_train import corr_loss
    torch.manual_seed(0)
    ecg = torch.randn(2, 3, 2500)
    assert corr_loss(ecg, ecg).item() < 1e-6
    assert abs(corr_loss(3.0 * ecg + 1.0, ecg).item()) < 1e-6        # affine invariant (positive scale)
    assert abs(corr_loss(torch.randn(2, 3, 2500), ecg).item() - 1.0) < 0.05
    assert abs(corr_loss(-ecg, ecg).item() - 2.0) < 1e-6              # sign matters


def test_one_training_step_reduces_loss_on_toy_problem():
    """Encoder + raw_condition + corr_loss is differentiable end to end."""
    from src.models.subject_encoder import SubjectEncoder, raw_condition, MARGIN, WIN
    from src.training.subject_encoder_train import corr_loss
    torch.manual_seed(0)
    m = SubjectEncoder()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ctx = torch.randn(2, 128, 6000)
    win = torch.randn(2, 2, 128, WIN + 2 * MARGIN)
    ecg = win[:, :, 0, MARGIN:MARGIN + WIN]                            # target = channel 0
    losses = []
    for _ in range(30):
        s, k = m(ctx)
        loss = corr_loss(raw_condition(s, k, win), ecg)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def _smoke_args(tmp_path, steps, resume=False):
    import argparse
    return argparse.Namespace(
        logdir=str(tmp_path / "runs"), checkpoint_dir=str(tmp_path / "ckpt"), context_sec=8.0,
        batch_size=2, steps=steps, lr=1e-3, weight_decay=1e-2, warmup_steps=2, eval_every=1,
        patience=100, workers=0, seed=0, resume=resume)


def test_training_smoke_and_true_resume(tmp_path):
    """3 steps on synthetic data write both checkpoints; resume continues from step 3."""
    import os
    from src.data.subject_context_dataset import SubjectContextDataset, load_recording, selection_window_starts
    from src.models.subject_encoder import SubjectEncoder
    from src.training.subject_encoder_train import train_subject_encoder
    data = tmp_path / "data"; data.mkdir()
    for i, sid in enumerate(("A", "B")):
        r = np.random.RandomState(i)
        np.save(data / f"{sid}_eeg.npy", r.randn(128, 40000).astype(np.float32))
        np.save(data / f"{sid}_ecg.npy", r.randn(40000).astype(np.float32))
        np.save(data / f"{sid}_rpeaks.npy", np.arange(250, 40000, 400).astype(np.int32))
    ds = SubjectContextDataset(str(data), ["A", "B"], context_samples=4000, n_windows=2, frac=0.7, seed=0)
    rec = load_recording(str(data), "B", mmap=True)
    val_recs = {"B": rec}
    val_win = {"B": selection_window_starts(rec["T"], context_samples=4000, n=3)}
    assert len(val_win["B"]) == 3
    dev = torch.device("cpu")

    torch.manual_seed(0)
    train_subject_encoder(SubjectEncoder(), ds, val_recs, val_win, _smoke_args(tmp_path, 3), dev)
    best_p = tmp_path / "ckpt" / "best_subject_encoder.pth"
    last_p = tmp_path / "ckpt" / "last_subject_encoder.pth"
    assert best_p.exists() and last_p.exists()
    last = torch.load(last_p, weights_only=False)
    assert last["step"] == 3
    for key in ("model", "optimizer", "scheduler", "best_val", "bad", "rng_state", "val_per_subject"):
        assert key in last
    rng_after_3 = last["rng_state"]

    torch.manual_seed(1)
    train_subject_encoder(SubjectEncoder(), ds, val_recs, val_win, _smoke_args(tmp_path, 4, resume=True), dev)
    last4 = torch.load(last_p, weights_only=False)
    assert last4["step"] == 4
    assert last4["scheduler"]["last_epoch"] == 4         # scheduler continued, not restarted
    assert not np.array_equal(last4["rng_state"][1], rng_after_3[1])   # augmentation RNG advanced from the restored state


def test_resume_after_crash_matches_uninterrupted_run(tmp_path):
    """Crash during step 4, resume from last checkpoint: identical weights to a 4-step run."""
    import pytest
    from src.data.subject_context_dataset import SubjectContextDataset, load_recording, selection_window_starts
    from src.models.subject_encoder import SubjectEncoder
    from src.training.subject_encoder_train import train_subject_encoder
    data = tmp_path / "data"; data.mkdir()
    for i, sid in enumerate(("A", "B")):
        r = np.random.RandomState(i)
        np.save(data / f"{sid}_eeg.npy", r.randn(128, 40000).astype(np.float32))
        np.save(data / f"{sid}_ecg.npy", r.randn(40000).astype(np.float32))
        np.save(data / f"{sid}_rpeaks.npy", np.arange(250, 40000, 400).astype(np.int32))

    class Crashing(SubjectContextDataset):
        crash_at = None

        def __getitem__(self, i):
            if self.crash_at is not None and i >= self.crash_at:
                raise KeyboardInterrupt
            return super().__getitem__(i)

    ds = Crashing(str(data), ["A", "B"], context_samples=4000, n_windows=2, frac=0.7, seed=0)
    rec = load_recording(str(data), "B", mmap=True)
    vr, vw = {"B": rec}, {"B": selection_window_starts(rec["T"], context_samples=4000, n=3)}
    dev = torch.device("cpu")

    torch.manual_seed(0); m_ref = SubjectEncoder()
    train_subject_encoder(m_ref, ds, vr, vw, _smoke_args(tmp_path / "ref", 4), dev)
    torch.manual_seed(0)
    ds.crash_at = 3 * 2                                        # first item of step 4 (batch size 2)
    with pytest.raises(KeyboardInterrupt):
        train_subject_encoder(SubjectEncoder(), ds, vr, vw, _smoke_args(tmp_path / "res", 4), dev)
    ds.crash_at = None
    m_res = SubjectEncoder()
    train_subject_encoder(m_res, ds, vr, vw, _smoke_args(tmp_path / "res", 4, resume=True), dev)
    for p, q in zip(m_ref.parameters(), m_res.parameters()):
        assert torch.equal(p, q)
