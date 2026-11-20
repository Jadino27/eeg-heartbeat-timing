"""Tests for CW-5 data: non-overlap, margins, evaluation items."""
import os

import numpy as np
import pytest


def _write_subject(tmp, sid, T=60000, C=6):
    rng = np.random.RandomState(sum(map(ord, sid)))
    np.save(os.path.join(tmp, f"{sid}_eeg.npy"), rng.randn(C, T).astype(np.float32))
    np.save(os.path.join(tmp, f"{sid}_ecg.npy"), rng.randn(T).astype(np.float32))
    np.save(os.path.join(tmp, f"{sid}_rpeaks.npy"), np.arange(250, T, 400).astype(np.int32))


def test_training_items_never_overlap(tmp_path):
    from src.data.subject_context_dataset import SubjectContextDataset
    from src.models.subject_encoder import MARGIN, WIN
    for sid in ("A", "B"):
        _write_subject(str(tmp_path), sid)
    ds = SubjectContextDataset(str(tmp_path), ["A", "B"], context_samples=20000, n_windows=4, frac=0.7, seed=0)
    for i in range(200):
        item = ds[i]
        c0, c1 = item["ctx_start"], item["ctx_start"] + 20000
        limit = int(0.7 * 60000)
        assert 0 <= c0 and c1 <= limit
        for w0 in item["win_starts"]:
            a, b = w0 - MARGIN, w0 + WIN + MARGIN
            assert a >= 0 and b <= limit
            assert b <= c0 or a >= c1, "window (with margins) overlaps the context"
        assert item["ctx"].shape == (6, 20000)
        assert item["win"].shape == (4, 6, WIN + 2 * MARGIN)
        assert item["ecg"].shape == (4, WIN)


def test_tight_recording_always_has_a_window(tmp_path):
    """Context almost as long as the usable range: sampling must never fail."""
    from src.data.subject_context_dataset import SubjectContextDataset
    from src.models.subject_encoder import MARGIN, WIN
    _write_subject(str(tmp_path), "A", T=int((30000 + WIN + 2 * MARGIN + 10) / 0.7) + 1)
    ds = SubjectContextDataset(str(tmp_path), ["A"], context_samples=30000, n_windows=3, frac=0.7, seed=0)
    for i in range(300):
        assert len(ds[i]["win_starts"]) == 3


def test_training_window_content_matches_recording(tmp_path):
    from src.data.subject_context_dataset import SubjectContextDataset
    from src.models.subject_encoder import MARGIN, WIN
    _write_subject(str(tmp_path), "A")
    eeg = np.load(os.path.join(tmp_path, "A_eeg.npy")); ecg = np.load(os.path.join(tmp_path, "A_ecg.npy"))
    ds = SubjectContextDataset(str(tmp_path), ["A"], context_samples=20000, n_windows=2, frac=0.7, seed=1)
    item = ds[0]
    w0 = item["win_starts"][0]
    np.testing.assert_array_equal(item["win"][0], eeg[:, w0 - MARGIN:w0 + WIN + MARGIN])
    np.testing.assert_array_equal(item["ecg"][0], ecg[w0:w0 + WIN])


def test_eval_item_margins_and_end_mask(tmp_path):
    from src.data.subject_context_dataset import load_recording, build_eval_item
    from src.models.subject_encoder import MARGIN, WIN
    _write_subject(str(tmp_path), "A", T=60000)
    rec = load_recording(str(tmp_path), "A", mmap=True)
    starts = [45000, 60000 - WIN]                       # second window touches the end
    item = build_eval_item(rec, starts, context_sec=60)
    assert item["ctx"].shape == (6, 30000)              # 60 s = 30000 samples < 0.7*T = 84 s: no cap
    capped = build_eval_item(rec, starts, context_sec=100)
    assert capped["ctx"].shape == (6, int(0.7 * 60000))  # 100 s > 84 s -> capped
    assert item["win"].shape == (2, 6, WIN + 2 * MARGIN)
    assert item["valid"][0].all()
    assert not item["valid"][1][-MARGIN:].any() and item["valid"][1][:-MARGIN].all()
    np.testing.assert_array_equal(item["win"][1][:, -MARGIN:], 0.0)


def test_load_recording_frac_truncates_everything(tmp_path):
    from src.data.subject_context_dataset import load_recording
    T = 60000
    _write_subject(str(tmp_path), "A", T=T)
    rec = load_recording(str(tmp_path), "A", mmap=False, frac=0.7)
    n = int(0.7 * T)
    assert rec["T"] == T
    assert rec["eeg"].shape[1] == n and isinstance(rec["eeg"], np.ndarray) and not isinstance(rec["eeg"], np.memmap)
    assert len(rec["ecg"]) == n and not isinstance(rec["ecg"], np.memmap)
    assert (rec["rpeaks"] < n).all() and len(rec["rpeaks"]) > 0
    full = np.load(os.path.join(tmp_path, "A_eeg.npy"))
    np.testing.assert_array_equal(rec["eeg"], full[:, :n])


def _check_selection(starts, T, ctx):
    from src.models.subject_encoder import MARGIN, WIN
    lo, hi = min(ctx, int(0.7 * T)), int(0.7 * T)
    for w in starts:
        assert w - MARGIN >= lo, "selection window overlaps the context"
        assert w + WIN + MARGIN <= hi, "selection window reaches the evaluated last 30 %"
    assert list(starts) == sorted(starts)


def test_selection_window_starts_typical_recording():
    from src.data.subject_context_dataset import selection_window_starts
    from src.models.subject_encoder import FS, MARGIN, WIN
    T = 450 * FS                                       # 7.5 min
    starts = selection_window_starts(T, context_samples=60 * FS, n=20)
    assert len(starts) == 20
    _check_selection(starts, T, 60 * FS)
    assert np.diff(starts).min() >= WIN + 2 * MARGIN   # non-overlapping, margins included
    assert starts[0] == 60 * FS + MARGIN and starts[-1] == int(0.7 * T) - WIN - MARGIN


def test_selection_window_starts_limited_room_and_short_recordings():
    from src.data.subject_context_dataset import selection_window_starts
    from src.models.subject_encoder import FS, MARGIN, WIN
    need = WIN + 2 * MARGIN
    ctx = 60 * FS
    T = int((ctx + 3 * need + 10) / 0.7) + 1           # room for exactly 3 windows
    starts = selection_window_starts(T, context_samples=ctx, n=20)
    assert len(starts) == 3
    _check_selection(starts, T, ctx)
    T1 = int((ctx + need) / 0.7) + 2                    # exactly one window
    s1 = selection_window_starts(T1, context_samples=ctx, n=20)
    assert len(s1) == 1
    _check_selection(s1, T1, ctx)
    assert selection_window_starts(int((ctx + need - 1) / 0.7), context_samples=ctx, n=20) == []
    assert selection_window_starts(ctx, context_samples=ctx, n=20) == []   # context capped at 0.7T: no room
