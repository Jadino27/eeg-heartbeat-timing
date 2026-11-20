# tests/test_mixture_decoder.py
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.decoder_window_dataset import DecoderWindowDataset
from src.data.subject_context_dataset import build_eval_item, load_recording
from src.evaluation.eval_mixture_decoder import FLOOR_SUBJECTS, gate1

from src.models.mixture_decoder import (LAGS, MARGIN, MixtureDecoder, deviation_pcs, masked_corr,
                                        spectral_loss)
from src.training.mixture_decoder_train import evaluate_items, train_mixture_decoder
from src.training.subject_encoder_train import corr_loss

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import mixture_decoder_cv as cvm  # noqa: E402
from mixture_decoder_cv import choose  # noqa: E402

C, L = 128, 2500


def _pooled_reference(W, x):
    """y[t] = sum_c sum_l W[c, l] x[c, MARGIN + t + LAGS[l]] (explicit loop, the pooled decoder definition)."""
    y = np.zeros(L)
    for j, lag in enumerate(LAGS):
        y += W[:, j] @ x[:, MARGIN + lag:MARGIN + lag + L]
    return y


def test_shapes():
    m = MixtureDecoder(K=4)
    x = torch.randn(3, C, L + 2 * MARGIN)
    y, g = m(x)
    assert y.shape == (3, L) and g.shape == (3, 4, L)
    assert torch.allclose(g.sum(1), torch.ones(3, L), atol=1e-5)


def test_k1_equals_pooled_linear_decoder():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((C, len(LAGS)))
    x = rng.standard_normal((C, L + 2 * MARGIN))
    m = MixtureDecoder(K=1).double()
    m.init_from(W, np.zeros((0, C, len(LAGS))))
    y, g = m(torch.tensor(x)[None])
    assert torch.all(g == 1.0)
    np.testing.assert_allclose(y[0].detach().numpy(), _pooled_reference(W, x), rtol=1e-9, atol=1e-9)


def test_init_puts_weight_on_filter_one_for_any_input():
    rng = np.random.default_rng(1)
    m = MixtureDecoder(K=4)
    m.init_from(rng.standard_normal((C, len(LAGS))), rng.standard_normal((3, C, len(LAGS))))
    _, g = m(torch.randn(2, C, L + 2 * MARGIN) * 5)
    assert float(g[:, 0].min()) >= float(np.exp(5) / (np.exp(5) + 3)) - 1e-4


def test_init_scales_extra_filters_to_first_norm_and_l2sp_zero():
    rng = np.random.default_rng(2)
    W = rng.standard_normal((C, len(LAGS)))
    m = MixtureDecoder(K=3)
    m.init_from(W, rng.standard_normal((2, C, len(LAGS))) * 7)
    n = m.filters.detach().flatten(1).norm(dim=1)
    assert torch.allclose(n, n[0].expand(3), rtol=1e-5)
    assert float(m.l2sp()) == 0.0


def test_corr_and_masked_corr():
    t = torch.linspace(0, 6.28, L)[None]
    assert float(corr_loss(torch.sin(t), torch.sin(t))) < 1e-6
    assert abs(float(corr_loss(-torch.sin(t), torch.sin(t))) - 2.0) < 1e-6
    valid = torch.ones(1, L, dtype=torch.bool)
    valid[0, :100] = False
    y = torch.sin(t).clone()
    y[0, :100] = 1e6
    assert float(masked_corr(y, torch.sin(t), valid)) > 0.999


def test_spectral_loss_zero_for_identical_and_amplitude_invariant():
    t = torch.arange(L) / 500.0
    ecg = torch.sin(2 * np.pi * 1.2 * t)[None]
    assert float(spectral_loss(ecg, ecg)) < 1e-8
    assert float(spectral_loss(3.0 * ecg, ecg)) < 1e-8
    assert float(spectral_loss(torch.sin(2 * np.pi * 2.0 * t)[None], ecg)) > 0.1


def test_gradients_reach_filters_and_selector():
    m = MixtureDecoder(K=2)
    rng = np.random.default_rng(3)
    m.init_from(rng.standard_normal((C, len(LAGS))), rng.standard_normal((1, C, len(LAGS))))
    x = torch.randn(2, C, L + 2 * MARGIN)
    y, _ = m(x)
    corr_loss(y, torch.randn(2, L)).backward()
    assert m.filters.grad.abs().sum() > 0
    assert m.sel_out.weight.grad.abs().sum() > 0


def test_length_not_multiple_of_pool():
    m = MixtureDecoder(K=3)
    x = torch.randn(2, C, 2512 + 2 * MARGIN)
    y, g = m(x)
    assert y.shape == (2, 2512) and g.shape == (2, 3, 2512)
    assert torch.allclose(g.sum(1), torch.ones(2, 2512), atol=1e-5)


def test_deviation_pcs(tmp_path):
    rng = np.random.default_rng(4)
    sids = [f"S{i}" for i in range(6)]
    for s in sids:
        np.savez(tmp_path / f"{s}.npz", ridge_w=rng.standard_normal((C, len(LAGS))))
    pcs = deviation_pcs(str(tmp_path), sids, 3)
    assert pcs.shape == (3, C, len(LAGS))
    flat = pcs.reshape(3, -1)
    np.testing.assert_allclose(flat @ flat.T, np.eye(3), atol=1e-9)
    assert np.all(flat[np.arange(3), np.abs(flat).argmax(1)] > 0)
    assert deviation_pcs(str(tmp_path), sids, 0).shape == (0, C, len(LAGS))
    with pytest.raises(AssertionError):
        deviation_pcs(str(tmp_path), sids, 6)


def test_masked_corr_matches_corr_loss_and_is_nan_safe():
    torch.manual_seed(0)
    y, tgt = torch.randn(3, L), torch.randn(3, L)
    valid = torch.ones(3, L, dtype=torch.bool)
    ref = torch.stack([1 - corr_loss(y[i:i + 1], tgt[i:i + 1]) for i in range(3)])
    assert torch.allclose(masked_corr(y, tgt, valid), ref, atol=1e-5)
    valid[1] = False
    assert float(masked_corr(y, tgt, valid)[1]) == 0.0
    y2 = y.clone()
    y2[0, :50] = float("nan")
    y2[2, :50] = float("inf")
    valid[0, :50] = False
    valid[2, :50] = False
    out = masked_corr(y2, tgt, valid)
    assert torch.isfinite(out).all()


def test_l2sp():
    rng = np.random.default_rng(5)
    m = MixtureDecoder(K=2)
    with pytest.raises(RuntimeError):
        m.l2sp()
    m.init_from(rng.standard_normal((C, len(LAGS))), rng.standard_normal((1, C, len(LAGS))))
    with torch.no_grad():
        m.filters += 0.1
    assert float(m.l2sp()) > 0.0


def test_selector_gets_gradient_after_optimizer_step():
    rng = np.random.default_rng(6)
    m = MixtureDecoder(K=2)
    m.init_from(rng.standard_normal((C, len(LAGS))), rng.standard_normal((1, C, len(LAGS))))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    x = torch.randn(2, C, L + 2 * MARGIN)
    tgt = torch.randn(2, L)
    corr_loss(m(x)[0], tgt).backward()
    opt.step()
    opt.zero_grad()
    corr_loss(m(x)[0], tgt).backward()
    assert m.sel_in.weight.grad.abs().sum() > 0



def _fake_dir(tmp_path, sids, T=60000, flat=(), flat_first_half=()):
    rng = np.random.default_rng(0)
    for s in sids:
        ecg = rng.standard_normal(T).astype(np.float32)
        if s in flat:
            ecg[:] = 0
        if s in flat_first_half:
            ecg[:T // 3] = 0
        np.save(os.path.join(tmp_path, f"{s}_eeg.npy"), rng.standard_normal((C, T)).astype(np.float32))
        np.save(os.path.join(tmp_path, f"{s}_ecg.npy"), ecg)
        np.save(os.path.join(tmp_path, f"{s}_rpeaks.npy"), np.arange(100, T, 400).astype(np.int32))
    return str(tmp_path)


def test_window_dataset_shapes_range_and_determinism(tmp_path):
    d = _fake_dir(tmp_path, ["P001", "P002"])
    ds = DecoderWindowDataset(d, ["P001", "P002"], n_items=50, seed=7)
    seen, starts = set(), set()
    for i in range(len(ds)):
        x, y, start, sid, _ = ds[i]
        assert x.shape == (C, 2500 + 2 * MARGIN) and y.shape == (2500,)
        assert x.dtype == np.float32 and y.dtype == np.float32 and x.flags["C_CONTIGUOUS"]
        assert MARGIN <= start and start + 2500 + MARGIN <= int(0.7 * 60000)
        eeg = np.load(os.path.join(d, f"{sid}_eeg.npy"))
        ecg = np.load(os.path.join(d, f"{sid}_ecg.npy"))
        assert np.array_equal(x, eeg[:, start - MARGIN:start + 2500 + MARGIN])
        assert np.array_equal(y, ecg[start:start + 2500])
        seen.add(sid)
        starts.add((sid, start))
    assert seen == {"P001", "P002"} and len(starts) > 40
    x, y, start, sid, _ = ds[3]
    x2, _, start2, sid2, _ = ds[3]
    assert start2 == start and sid2 == sid and np.array_equal(x, x2)
    assert not np.shares_memory(x, ds.recs[0]["eeg"]) and not np.shares_memory(x, ds.recs[1]["eeg"])
    assert not np.shares_memory(y, ds.recs[0]["ecg"]) and not np.shares_memory(y, ds.recs[1]["ecg"])


def test_window_dataset_flat_subject_raises_and_partial_flat_ok(tmp_path):
    d = _fake_dir(tmp_path, ["P001", "P002"], flat=("P001",), flat_first_half=("P002",))
    with pytest.raises(RuntimeError):
        DecoderWindowDataset(d, ["P001"], n_items=3, seed=0)[0]
    ds = DecoderWindowDataset(d, ["P002"], n_items=30, seed=1)
    for i in range(len(ds)):
        _, y, _, _, _ = ds[i]
        assert y.std() >= 1e-6


def test_window_dataset_too_short_raises(tmp_path):
    d = _fake_dir(tmp_path, ["P001"], T=3000)
    with pytest.raises(ValueError, match="P001"):
        DecoderWindowDataset(d, ["P001"], n_items=3)


def test_window_dataset_dataloader_workers_deterministic(tmp_path):
    d = _fake_dir(tmp_path, ["P001", "P002"])
    ds = DecoderWindowDataset(d, ["P001", "P002"], n_items=8, seed=3)
    a = list(DataLoader(ds, batch_size=4, num_workers=0))
    b = list(DataLoader(ds, batch_size=4, num_workers=2))
    for (xa, ya, sa, ida, ba), (xb, yb, sb, idb, bb) in zip(a, b):
        assert torch.equal(xa, xb) and torch.equal(ya, yb) and torch.equal(sa, sb) and ida == idb
        assert torch.equal(ba, bb)


def test_training_runs_and_keeps_best_checkpoint(tmp_path):
    d = _fake_dir(tmp_path, ["P001", "P002", "P003"])
    rng = np.random.default_rng(0)
    m = MixtureDecoder(K=2)
    m.init_from(rng.standard_normal((C, len(LAGS))) * 0.01, rng.standard_normal((1, C, len(LAGS))))
    ds = DecoderWindowDataset(d, ["P001", "P002"], n_items=4 * 6, seed=1)
    rec = load_recording(d, "P003")
    items = {"P003": build_eval_item(rec, [40000, 34000], context_sec=60)}
    args = SimpleNamespace(batch_size=4, steps=6, eval_every=3, patience=8, lr_filters=3e-4, lr_selector=1e-3,
                           weight_decay=1e-2, l2sp=0.1, spectral_weight=0.5, warmup_steps=2, workers=0,
                           checkpoint_dir=str(tmp_path / "ck"), logdir=str(tmp_path / "tb"), seed=0)
    best = train_mixture_decoder(m, ds, items, args, torch.device("cpu"))
    assert np.isfinite(best)
    ck = torch.load(tmp_path / "ck" / "best_mixture_decoder.pth", weights_only=False)
    assert set(["model", "step", "best", "config"]) <= set(ck)
    per = evaluate_items(m, items, torch.device("cpu"))
    assert set(per) == {"P003"} and -1.0 <= per["P003"] <= 1.0


def _train_setup(tmp_path, steps, eval_every, patience=8, n_items=None):
    d = _fake_dir(tmp_path, ["P001", "P002", "P003"])
    rng = np.random.default_rng(0)
    m = MixtureDecoder(K=2)
    m.init_from(rng.standard_normal((C, len(LAGS))) * 0.01, rng.standard_normal((1, C, len(LAGS))))
    ds = DecoderWindowDataset(d, ["P001", "P002"], n_items=n_items or 4 * steps, seed=1)
    items = {"P003": build_eval_item(load_recording(d, "P003"), [40000, 34000], context_sec=60)}
    args = SimpleNamespace(batch_size=4, steps=steps, eval_every=eval_every, patience=patience, lr_filters=3e-4,
                           lr_selector=1e-3, weight_decay=1e-2, l2sp=0.1, spectral_weight=0.5, warmup_steps=2,
                           workers=0, checkpoint_dir=str(tmp_path / "ck"), logdir=str(tmp_path / "tb"), seed=0,
                           fold=None)
    return m, ds, items, args


def test_checkpoint_contents(tmp_path):
    m, ds, items, args = _train_setup(tmp_path, 6, 3)
    from src.training import mixture_decoder_train as mdt
    mdt.train_mixture_decoder(m, ds, items, args, torch.device("cpu"))
    for name in ("best", "last"):
        ck = torch.load(tmp_path / "ck" / f"{name}_mixture_decoder.pth", weights_only=False)
        assert "optimizer" in ck and set(ck["sel_per_subject"]) == {"P003"}
        assert ck["config"]["fold"] is None and ck["config"]["n_channels"] == C and ck["config"]["K"] == 2
        assert "hidden" in ck["config"] and "torch_version" in ck["config"]


def test_best_reload_is_first_best(tmp_path, monkeypatch):
    from src.training import mixture_decoder_train as mdt
    m, ds, items, args = _train_setup(tmp_path, 9, 3)
    scores = iter([0.5, 0.4, 0.3])
    monkeypatch.setattr(mdt, "evaluate_items", lambda *a, **k: {"P003": next(scores)})
    best = mdt.train_mixture_decoder(m, ds, items, args, torch.device("cpu"))
    assert best == 0.5
    ck = torch.load(tmp_path / "ck" / "best_mixture_decoder.pth", weights_only=False)
    last = torch.load(tmp_path / "ck" / "last_mixture_decoder.pth", weights_only=False)
    assert ck["step"] == 3 and last["step"] == 9
    assert torch.equal(m.filters, ck["model"]["filters"])
    assert not torch.equal(m.filters, last["model"]["filters"])


def test_early_stopping(tmp_path, monkeypatch):
    from src.training import mixture_decoder_train as mdt
    m, ds, items, args = _train_setup(tmp_path, 30, 3, patience=2)
    monkeypatch.setattr(mdt, "evaluate_items", lambda *a, **k: {"P003": 0.1})
    mdt.train_mixture_decoder(m, ds, items, args, torch.device("cpu"))
    last = torch.load(tmp_path / "ck" / "last_mixture_decoder.pth", weights_only=False)
    assert last["step"] == 9


def test_fallback_final_eval_when_steps_lt_eval_every(tmp_path):
    from src.training import mixture_decoder_train as mdt
    m, ds, items, args = _train_setup(tmp_path, 2, 10)
    mdt.train_mixture_decoder(m, ds, items, args, torch.device("cpu"))
    ck = torch.load(tmp_path / "ck" / "best_mixture_decoder.pth", weights_only=False)
    assert ck["step"] == 2


def test_too_short_dataset_asserts(tmp_path):
    from src.training import mixture_decoder_train as mdt
    m, ds, items, args = _train_setup(tmp_path, 6, 3, n_items=8)
    with pytest.raises(AssertionError, match="n_items"):
        mdt.train_mixture_decoder(m, ds, items, args, torch.device("cpu"))


def test_non_finite_selection_input_raises(tmp_path):
    from src.training import mixture_decoder_train as mdt
    m, ds, items, args = _train_setup(tmp_path, 6, 3)
    items["P003"]["win"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="P003"):
        mdt.train_mixture_decoder(m, ds, items, args, torch.device("cpu"))


def _s(K, sw, cv):
    return {"K": K, "spectral_weight": sw, "cv_mean": cv}


def test_choose_clear_winner():
    assert choose([_s(1, 0.0, 0.10), _s(4, 0.0, 0.20), _s(8, 0.0, 0.12)])["K"] == 4


def test_choose_tie_prefers_smaller_k():
    assert choose([_s(8, 0.0, 0.200), _s(2, 0.0, 0.196), _s(1, 0.0, 0.10)])["K"] == 2


def test_choose_tie_same_k_prefers_smaller_spectral():
    c = choose([_s(4, 0.5, 0.200), _s(4, 0.0, 0.197)])
    assert c["K"] == 4 and c["spectral_weight"] == 0.0


def test_choose_rejects_nan():
    with pytest.raises(ValueError):
        choose([_s(1, 0.0, float("nan")), _s(2, 0.0, 0.1)])


def _fake_result(root, K, sw, fold, mean, steps=cvm.EXPECTED_STEPS):
    import json
    d = cvm.run_dir(K, sw, fold, root=str(root))
    os.makedirs(d, exist_ok=True)
    r = {"K": K, "fold": fold, "spectral_weight": sw, "best_sel_corr": 0.1, "heldout_mean": mean,
         "heldout": {f"S{fold}a": mean, f"S{fold}b": mean}, "dropped_heldout_subjects": [],
         "args": {"steps": steps, "l2sp": cvm.EXPECTED_L2SP, "crossfit": cvm.EXPECTED_CROSSFIT}}
    with open(os.path.join(d, "heldout.json"), "w") as fh:
        json.dump(r, fh)
    return d


def test_cv_aggregation_and_stale_check(tmp_path):
    rows = []
    for f in range(5):
        d = _fake_result(tmp_path, 2, 0.0, f, 0.1 * f)
        r = cvm.load_result(d, 2, 0.0, f)
        rows.append({"K": 2, "spectral_weight": 0.0, "fold": f, "heldout_mean": r["heldout_mean"],
                     "heldout": r["heldout"]})
    s = cvm.aggregate(rows)
    assert len(s) == 1 and s[0]["folds"] == [0, 1, 2, 3, 4]
    assert s[0]["cv_mean"] == pytest.approx(0.2)
    assert len(s[0]["per_subject_mean"]) == 10 and s[0]["per_subject_mean"]["S3a"] == pytest.approx(0.3)
    d = _fake_result(tmp_path, 2, 0.0, 0, 0.0, steps=5)
    with pytest.raises(RuntimeError, match="stale"):
        cvm.load_result(d, 2, 0.0, 0)
    with pytest.raises(RuntimeError, match="stale"):
        cvm.load_result(d, 4, 0.0, 0)


def _gate_inputs():
    sids = [f"S{i:02d}" for i in range(12 - len(FLOOR_SUBJECTS))] + list(FLOOR_SUBJECTS)
    ref = {s: 0.25 for s in sids}
    for s in sids[:5]:
        ref[s] = 0.35
    new = {s: ref[s] + 0.10 for s in sids}
    return new, ref


def test_gate1_pass_and_each_criterion_fails():
    new, ref = _gate_inputs()
    g = gate1(new, ref)
    assert g["GO"] and all(g["criteria"].values())
    assert g["n_ge_0.30_pooled"] == 5

    # c1: mean below 0.32
    low = {s: v - 0.10 for s, v in new.items()}
    low.update({s: ref[s] + 0.01 for s in FLOOR_SUBJECTS})
    g = gate1(low, ref)
    assert not g["criteria"]["c1_mean_ge_0.32"] and not g["GO"]

    # c2: better than the reference in fewer than 8 subjects (others equal)
    c2 = dict(ref)
    for s in sorted(ref)[:7]:
        c2[s] = ref[s] + 0.30
    g = gate1(c2, ref)
    assert g["n_better"] == 7 and not g["criteria"]["c2_better_in_ge_8"] and not g["GO"]

    # c3: fewer than 7 subjects >= 0.30 (others better but under the bar)
    c3 = {s: min(ref[s] + 0.01, 0.29) if ref[s] < 0.30 else ref[s] + 0.01 for s in ref}
    g = gate1(c3, ref)
    assert g["n_ge_0.30"] == 5 and not g["criteria"]["c3_n_ge_0.30_ge_7"] and not g["GO"]

    # c4: a floor subject loses more than 0.05
    c4 = dict(new)
    c4["P023"] = ref["P023"] - 0.06
    g = gate1(c4, ref)
    assert not g["criteria"]["c4_no_floor_subject_drops_gt_0.05"] and not g["GO"]


def _exact_inputs():
    """12 subjects, ref 0.5 everywhere, new == ref (exactly representable floats)."""
    sids = [f"S{i:02d}" for i in range(12 - len(FLOOR_SUBJECTS))] + list(FLOOR_SUBJECTS)
    ref = {s: 0.5 for s in sids}
    return dict(ref), ref


def test_gate1_equal_is_not_better():
    new, ref = _exact_inputs()
    assert gate1(new, ref)["n_better"] == 0


def test_gate1_better_count_boundary():
    new, ref = _exact_inputs()
    sids = sorted(ref)
    for s in sids[:7]:
        new[s] = 0.5625
    assert gate1(new, ref)["criteria"]["c2_better_in_ge_8"] is False
    new[sids[7]] = 0.5625
    g = gate1(new, ref)
    assert g["n_better"] == 8 and g["criteria"]["c2_better_in_ge_8"] is True


def test_gate1_floor_drop_boundary():
    new, ref = _exact_inputs()
    new["P047"] = 0.4375   # -0.0625 fails
    assert gate1(new, ref)["criteria"]["c4_no_floor_subject_drops_gt_0.05"] is False
    new["P047"] = 0.46875  # -0.03125 passes
    assert gate1(new, ref)["criteria"]["c4_no_floor_subject_drops_gt_0.05"] is True


def test_gate1_threshold_boundaries():
    new, ref = _exact_inputs()
    for s in new:
        new[s] = 0.375     # exactly representable, >= 0.30 for all
    g = gate1(new, ref)
    assert g["n_ge_0.30"] == 12 and g["criteria"]["c3_n_ge_0.30_ge_7"] is True
    for s in new:
        new[s] = 0.3125
    assert gate1(new, ref)["criteria"]["c1_mean_ge_0.32"] is False
    for s in new:
        new[s] = 0.34375
    assert gate1(new, ref)["criteria"]["c1_mean_ge_0.32"] is True


@pytest.mark.parametrize("sid", ["P047", "S00"])
def test_gate1_nan_forces_no_go(sid):
    new, ref = _gate_inputs()
    new[sid] = float("nan")
    g = gate1(new, ref)
    assert g["GO"] is False and sid in g["non_finite_subjects"]
    if sid in FLOOR_SUBJECTS:
        assert g["criteria"]["c4_no_floor_subject_drops_gt_0.05"] is False
    new, ref = _gate_inputs()
    ref[sid] = float("nan")
    assert gate1(new, ref)["GO"] is False


def test_gate1_wrong_subjects_raise():
    new, ref = _gate_inputs()
    del new["S00"]
    del ref["S00"]
    with pytest.raises(AssertionError):
        gate1(new, ref)
    new, ref = _gate_inputs()
    ref["X"] = ref.pop("S00")
    with pytest.raises(AssertionError):
        gate1(new, ref)


# ---------------------------------------------------------------- step-2 condition
def test_mixture_condition_chunking_invariant():
    from src.evaluation.make_encoder_condition import mixture_condition
    torch.manual_seed(0)
    model = MixtureDecoder(3).eval()
    with torch.no_grad():
        model.filters.normal_(0, 0.05)
        for n, p in model.named_parameters():
            if n.startswith("sel_"):
                p.normal_(0, 0.1)
    eeg = np.random.default_rng(0).standard_normal((C, 12000)).astype(np.float32)
    dev = torch.device("cpu")
    a = mixture_condition(model, eeg, 0, 3000, dev, chunk=2500)
    b = mixture_condition(model, eeg, 0, 3000, dev, chunk=100000)
    assert a.shape == b.shape == (12000,)
    assert np.abs(a - b).max() < 1e-4


def test_mixture_condition_k1_equals_pooled_condition():
    from src.evaluation.make_encoder_condition import mixture_condition, pooled_condition
    rng = np.random.default_rng(1)
    W = rng.standard_normal((C, len(LAGS))) * 0.05
    model = MixtureDecoder(1)
    model.init_from(W, np.zeros((0, C, len(LAGS))))
    model.eval()
    eeg = rng.standard_normal((C, 9000)).astype(np.float32)
    a = mixture_condition(model, eeg, 6000, 3000, torch.device("cpu"), chunk=2500)
    b = pooled_condition(W, LAGS, eeg.astype(np.float64), 6000, 3000)
    assert a.shape == b.shape
    assert np.abs(a - b).max() < 1e-4


# ---- post hoc analysis script ----
import mixture_decoder_analysis as mda  # noqa: E402


def test_segment_weights_equals_whole_inference():
    torch.manual_seed(0)
    m = MixtureDecoder(3, n_channels=8)
    for p in m.parameters():
        torch.nn.init.normal_(p, 0, 0.3)
    m.eval()
    T, start = 4000, 1337
    eeg = np.random.default_rng(0).standard_normal((8, T)).astype(np.float32)
    pad = np.zeros((8, T + 2 * MARGIN), dtype=np.float32)
    pad[:, MARGIN:MARGIN + T] = eeg
    with torch.no_grad():
        _, gw = m(torch.as_tensor(pad)[None])
    g = mda.segment_weights(m, eeg, start, torch.device("cpu"), chunk=500)
    assert g.shape == (3, T - start)
    assert np.allclose(g, gw[0, :, start:].numpy(), atol=1e-5)


def test_frame_series_alignment_and_drop():
    x = np.arange(1000, dtype=float)
    f = mda.frame_series(x, start=10, pool=25, drop_left=1, drop_right=3)
    # frames at absolute multiples of 25: first full frame is [25, 50) -> index 15..40 of x
    assert np.isclose(f[0], x[40:65].mean())      # first frame (25..50) dropped, second is 50..75
    assert len(f) == (1000 - 15) // 25 - 1 - 3


def test_spearman_safe_guards():
    r = np.random.default_rng(0).standard_normal(50)
    assert mda.spearman_safe(r, r) == pytest.approx(1.0)
    assert mda.spearman_safe(r, -r) == pytest.approx(-1.0)
    assert mda.spearman_safe(r, np.ones(50)) is None
    assert mda.spearman_safe(r[:5], r[:5]) is None
    assert mda.spearman_safe(r, np.r_[r[:-1], np.nan]) is None


def _ar1(n, rng, phi=0.98):
    e, x = rng.standard_normal(n), np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def test_shift_null_follows_vs_independent():
    rng = np.random.default_rng(1)
    n = 2000
    alpha = _ar1(n, rng)
    away = alpha + 0.3 * rng.standard_normal(n)        # follows alpha
    obs = mda.spearman_safe(away, alpha)
    s = mda.null_summary(obs, mda.shift_null(away, alpha, rng=rng))
    assert obs > 0.8 and s["p_shift"] < 0.01 and obs > s["null_ci"][1]
    indep = _ar1(n, np.random.default_rng(99))
    obs2 = mda.spearman_safe(indep, alpha)
    s2 = mda.null_summary(obs2, mda.shift_null(indep, alpha, rng=np.random.default_rng(2)))
    assert s2["null_ci"][0] <= obs2 <= s2["null_ci"][1] and s2["p_shift"] > 0.05


def test_shift_null_too_short_or_constant():
    assert mda.shift_null(np.arange(300.0), np.arange(300.0)) is None
    assert mda.shift_null(np.ones(2000), np.arange(2000.0)) is None
    assert mda.null_summary(None, None)["p_shift"] is None


def test_analyse_subject_follows_alpha():
    rng = np.random.default_rng(3)
    n = 2000
    alpha = _ar1(n, rng)
    z = (alpha - alpha.mean()) / alpha.std()
    g1 = 1 / (1 + np.exp(2 * z))                        # g1 falls when alpha rises
    g = np.stack([g1, 1 - g1])
    r = mda.analyse_subject(g, alpha, rng)
    assert r["rho_frames_away_from_filter1"] > 0.95 and r["p_shift"] < 0.01
    assert r["rho_frames_per_k"][0] < -0.95 and r["rho_blocks"] > 0.8
    assert r["n_frames"] == n and r["g1_iqr"] > 0


def test_posterior_channels_and_patterns():
    ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    x, y = 0.4 * np.cos(ang), 0.4 * np.sin(ang)
    x = np.r_[x, 0.7, -0.7]; y = np.r_[y, -0.7, -0.7]          # two peripheral channels at the bottom
    ch = mda.posterior_channels(x, y)
    assert 40 not in ch and 41 not in ch                       # peripheral electrodes excluded
    assert len(ch) >= 10 and (y[ch] <= np.percentile(y[:40], 25)).all()
    Cx = np.diag(np.arange(1.0, 5.0))
    W = np.zeros((1, 4, 3)); W[0, :, 1] = 1.0
    A = mda.activation_patterns(Cx, W, [1])
    assert np.allclose(A[0], np.arange(1.0, 5.0) / 4.0)


def test_p_shift_plus_one():
    s = mda.null_summary(0.9, np.zeros(200))
    assert s["p_shift"] == pytest.approx(1 / 201)
