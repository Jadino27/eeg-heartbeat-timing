"""Post-training evaluation for CardioWave diffusion model.

Loads the best checkpoint (with EMA weights), runs DDIM sampling across
multiple CFG scales on val/test splits, and computes three-level evaluation:
  L1: Heart rate accuracy (HR MAE, MAPE)
  L2: R-peak localization (F1, precision, recall at +-25ms)
  L3: Morphology (Pearson r, RMSE)

The critical diagnostic is delta-r = r(conditional) - r(unconditional).
If delta-r ~ 0, the model ignores EEG conditioning entirely.

Usage:
    python -m src.main_eval_diffusion \
        --data-dir ../dati/processed_cardio \
        --checkpoint checkpoints/cardiowave/best_diffusion.pth \
        --output-dir evaluation_output/cardiowave \
        --splits val test \
        --cfg-scales 0.0 1.0 2.0 3.0 4.0 \
        --windows-per-subject 20 \
        --ddim-steps 50
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from src.data.dataset import CardioDataset, WINDOW_SAMPLES
from src.evaluation.evaluate_cardio import (
    evaluate_level1, evaluate_level2, evaluate_level3, aggregate_results,
)
from src.models.cardio_wave import CardioWave
from src.training.diffusion_train import EMA


def parse_args():
    p = argparse.ArgumentParser(description="CardioWave post-training evaluation")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", default="evaluation_output/cardiowave")
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--cfg-scales", nargs="+", type=float,
                   default=[0.0, 1.0, 2.0, 3.0, 4.0])
    p.add_argument("--windows-per-subject", type=int, default=20)
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise-seed", type=int, default=None,
                   help="Seed for the initial DDIM noise only (default: --seed). Changing it keeps the "
                        "evaluation windows fixed and draws a new noise realisation per window")
    p.add_argument("--window-seed-mode", choices=["index", "sid"], default="index",
                   help="seed windows and noise by list position (historical default) or by subject id")
    p.add_argument("--device", default=None)
    p.add_argument("--tolerance-ms", type=float, default=25.0,
                   help="R-peak matching tolerance in ms")
    p.add_argument("--prediction-type", default=None,
                   choices=["epsilon", "v"],
                   help="Override prediction type (auto-detected from checkpoint)")
    p.add_argument("--clamp-range", type=float, default=10.0,
                   help="Clamp x0_pred to [-val, val] during DDIM sampling")
    p.add_argument("--save-samples", action="store_true",
                   help="Save every generated window (plus true ECG, condition, R-peaks) "
                        "to <output-dir>/samples_<split>.npz for offline metrics/figures")
    return p.parse_args()


def load_model_with_ema(checkpoint_path, device, prediction_type_override=None,
                        clamp_range=10.0, use_ema=True):
    """Load CardioWave model and apply EMA weights from checkpoint.

    Args:
        checkpoint_path: path to best_diffusion.pth
        device: torch device
        prediction_type_override: if set, overrides checkpoint config
        clamp_range: clamp range for DDIM sampling

    Returns:
        model: CardioWave with EMA weights loaded
        ckpt_info: dict with epoch, val_loss, val_r from training
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Detect prediction_type from checkpoint config or override
    config = ckpt.get("config", {})
    prediction_type = prediction_type_override or config.get("prediction_type", "epsilon")
    # Conditioning width: stored by newer checkpoints; CW-1/CW-2 used 128 raw channels
    eeg_channels = config.get("eeg_channels", 128)
    concat_cond = config.get("concat_cond", False)

    model = CardioWave(
        eeg_channels=eeg_channels,
        concat_cond=concat_cond,
        prediction_type=prediction_type,
        clamp_range=clamp_range,
    ).to(device)

    if "ema" in ckpt and use_ema:
        model.load_state_dict(ckpt["model"])
        ema = EMA(model, decay=ckpt["ema"]["decay"])
        ema.load_state_dict(ckpt["ema"])
        ema.apply(model)
        print(f"Loaded EMA weights (prediction_type={prediction_type})")
    else:
        model.load_state_dict(ckpt["model"])
        print(f"No EMA in checkpoint (prediction_type={prediction_type})")

    model.eval()

    ckpt_info = {
        "epoch": ckpt.get("epoch", "?"),
        "val_loss": ckpt.get("val_loss", "?"),
        "val_r": ckpt.get("val_r", "?"),
        "prediction_type": prediction_type,
    }
    return model, ckpt_info


def subject_seed_offset(sid, subject_idx, sid_seed=False):
    """Per-subject seed offset: the subject's position (default, historical behaviour) or its numeric id
    ('P047' -> 47), which makes windows and noise independent of the subject list (used by the subject-wise CV)."""
    return int(sid.lstrip("P")) if sid_seed else subject_idx


def sample_deterministic_windows(dataset, subject_idx, n_windows, seed, sid_seed=False):
    """Sample n_windows fixed-position windows from a subject.

    Uses a seeded RNG for reproducibility. Returns evenly-spaced windows
    across the recording, avoiding overlap where possible.

    Args:
        dataset: CardioDataset instance
        subject_idx: index into dataset.subjects
        n_windows: number of windows to sample
        seed: random seed (combined with subject_idx for per-subject seeding)
        sid_seed: if True, seed by subject id (see subject_seed_offset)

    Returns:
        list of (eeg, ecg, rpeaks_local, start) tuples
    """
    rec = dataset.recordings[subject_idx]
    rpeaks_full = dataset.rpeaks[subject_idx]
    max_start = rec["length"] - WINDOW_SAMPLES

    # Per-subject deterministic seed
    rng = np.random.RandomState(seed + subject_seed_offset(dataset.subjects[subject_idx], subject_idx, sid_seed) * 1000)

    # Evenly space windows, with small random jitter
    if n_windows == 1:
        starts = [max_start // 2]
    else:
        base_starts = np.linspace(0, max_start, n_windows, dtype=int)
        # Add small jitter (up to 500 samples = 1 second) for diversity
        jitter = rng.randint(-min(500, max_start // (2 * n_windows)),
                             min(500, max_start // (2 * n_windows)) + 1,
                             size=n_windows)
        starts = np.clip(base_starts + jitter, 0, max_start).astype(int)

    windows = []
    for start in starts:
        end = start + WINDOW_SAMPLES

        eeg = torch.from_numpy(rec["eeg"][:, start:end].copy()).unsqueeze(0)
        ecg = torch.from_numpy(rec["ecg"][start:end].copy())

        # R-peaks within this window (relative to window start)
        mask = (rpeaks_full >= start) & (rpeaks_full < end)
        rpeaks_local = rpeaks_full[mask] - start

        windows.append((eeg, ecg, rpeaks_local, int(start)))

    return windows


def evaluate_split(model, dataset, split_name, cfg_scales, n_windows,
                   ddim_steps, tolerance_ms, seed, device, sample_store=None, noise_seed=None,
                   sid_seed=False):
    """Run full evaluation on one split across all CFG scales.

    Args:
        model: CardioWave model (eval mode, EMA weights)
        dataset: CardioDataset for this split
        split_name: "val" or "test"
        cfg_scales: list of CFG scale values to sweep
        n_windows: windows per subject
        ddim_steps: DDIM sampling steps
        tolerance_ms: R-peak matching tolerance
        seed: random seed (window positions; also the noise unless noise_seed is set)
        device: torch device
        noise_seed: seed for the initial noise only (None -> seed)
        sid_seed: seed windows and noise by subject id instead of list position

    Returns:
        results: dict keyed by cfg_scale, each containing per-subject
                 and aggregate results
    """
    n_subjects = len(dataset)
    results = {}
    if noise_seed is None:
        noise_seed = seed

    # Pre-generate deterministic noise for each (subject, window) pair.
    # The SAME noise is reused across all CFG scales so delta-r measures
    # conditioning effect, not noise variance.
    print("  Pre-generating fixed initial noise per window...")
    all_windows = {}
    all_noise = {}
    for subj_idx in range(n_subjects):
        sid = dataset.subjects[subj_idx]
        windows = sample_deterministic_windows(
            dataset, subj_idx, n_windows, seed, sid_seed=sid_seed
        )
        all_windows[subj_idx] = windows
        noise_list = []
        for w_idx in range(len(windows)):
            # Deterministic seed per (subject, window) — reproducible across runs
            gen = torch.Generator(device=device)
            gen.manual_seed(noise_seed + subject_seed_offset(sid, subj_idx, sid_seed) * 10000 + w_idx)
            noise = torch.randn(1, 1, 2500, generator=gen, device=device)
            noise_list.append(noise)
        all_noise[subj_idx] = noise_list

    for cfg_scale in cfg_scales:
        print(f"\n  cfg_scale={cfg_scale:.1f}:")
        t0 = time.time()

        all_window_results = []
        per_subject = {}

        for subj_idx in range(n_subjects):
            sid = dataset.subjects[subj_idx]
            windows = all_windows[subj_idx]

            subj_results = []
            for w_idx, (eeg, ecg_true, rpeaks_local, start) in enumerate(windows):
                eeg_dev = eeg.to(device)  # (1, 128, 2500)
                noise = all_noise[subj_idx][w_idx]  # (1, 1, 2500)

                # Generate ECG via DDIM with fixed initial noise
                with torch.no_grad():
                    ecg_gen = model.sample(
                        eeg_dev, num_steps=ddim_steps, cfg_scale=cfg_scale,
                        initial_noise=noise,
                    )  # (1, 1, 2500)

                ecg_gen_np = ecg_gen.squeeze().cpu().numpy()  # (2500,)
                ecg_true_np = ecg_true.numpy()  # (2500,)
                if sample_store is not None:
                    sample_store.setdefault(sid, {}).setdefault(str(cfg_scale), []).append(ecg_gen_np)
                    if cfg_scale == cfg_scales[0]:
                        meta = sample_store[sid].setdefault("_meta", {"ecg": [], "cond": [], "rpeaks": [], "start": []})
                        meta["ecg"].append(ecg_true_np)
                        meta["cond"].append(eeg.squeeze(0).numpy())
                        meta["rpeaks"].append(np.asarray(rpeaks_local))
                        meta["start"].append(start)

                # Three-level evaluation
                l1 = evaluate_level1(ecg_gen_np, rpeaks_local, fs=500)
                l2 = evaluate_level2(ecg_gen_np, rpeaks_local, fs=500,
                                     tolerance_ms=tolerance_ms)
                l3 = evaluate_level3(ecg_gen_np, ecg_true_np)

                window_result = {"l1": l1, "l2": l2, "l3": l3}
                subj_results.append(window_result)
                all_window_results.append(window_result)

            per_subject[sid] = aggregate_results(subj_results)

        # Aggregate across all windows
        agg = aggregate_results(all_window_results)
        elapsed = time.time() - t0

        print(f"    L1 HR MAE:    {agg['l1']['hr_mae_mean']:.2f} bpm")
        print(f"    L2 F1 (+-{tolerance_ms:.0f}ms): {agg['l2']['f1']:.4f}")
        print(f"    L3 Pearson r: {agg['l3']['pearson_r_mean']:.4f} "
              f"(+/- {agg['l3']['pearson_r_std']:.4f})")
        print(f"    ({elapsed:.1f}s, {n_subjects} subjects x {n_windows} windows)")

        results[str(cfg_scale)] = {
            "aggregate": agg,
            "per_subject": per_subject,
            "n_subjects": n_subjects,
            "n_windows": n_windows,
            "elapsed_sec": round(elapsed, 1),
        }

    return results


def save_samples(store, path):
    """Write generated windows to a flat .npz (no pickling needed to read it back).

    Keys per subject `sid`:
      {sid}/gen_{cfg}   (n_windows, 2500) generated ECG at each CFG scale
      {sid}/ecg         (n_windows, 2500) true ECG
      {sid}/cond        (n_windows, C, 2500) conditioning input
      {sid}/start       (n_windows,) window start in the subject's file
      {sid}/rpeaks      concatenated window-relative R-peaks, split by {sid}/rpeaks_n
    """
    arrays = {}
    for sid, d in store.items():
        meta = d["_meta"]
        for cfg, gens in d.items():
            if cfg != "_meta":
                arrays[f"{sid}/gen_{cfg}"] = np.stack(gens).astype(np.float32)
        arrays[f"{sid}/ecg"] = np.stack(meta["ecg"]).astype(np.float32)
        arrays[f"{sid}/cond"] = np.stack(meta["cond"]).astype(np.float32)
        arrays[f"{sid}/start"] = np.asarray(meta["start"], dtype=np.int64)
        arrays[f"{sid}/rpeaks"] = (np.concatenate(meta["rpeaks"]).astype(np.int64)
                                   if meta["rpeaks"] else np.zeros(0, np.int64))
        arrays[f"{sid}/rpeaks_n"] = np.asarray([len(r) for r in meta["rpeaks"]], dtype=np.int64)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"  Saved generated samples: {path}")


def tier_summary(all_results, cfg_scales, tiers):
    """Per-tier aggregates and per-subject delta-r (cfg vs cfg=0).

    tiers: dict sid -> tier name (from split.json, "tier" key), or {}.
    Returns dict split -> {"per_subject_delta_r": {...}, "per_tier": {...}}.
    """
    out = {}
    for split_name, results in all_results.items():
        base = results.get("0.0") or results.get(str(min(cfg_scales)))
        per_subj_delta = {}
        for cfg in cfg_scales:
            if cfg == 0.0:
                continue
            res = results[str(cfg)]
            for sid, agg in res["per_subject"].items():
                r_c = agg["l3"]["pearson_r_mean"]
                r_u = base["per_subject"][sid]["l3"]["pearson_r_mean"]
                per_subj_delta.setdefault(sid, {})[str(cfg)] = round(r_c - r_u, 4)
        per_tier = {}
        tier_names = sorted(set(tiers.get(sid, "all") for sid in base["per_subject"]))
        for tier in tier_names:
            sids = [sid for sid in base["per_subject"] if tiers.get(sid, "all") == tier]
            per_tier[tier] = {"n_subjects": len(sids), "subjects": sids}
            for cfg in cfg_scales:
                res = results[str(cfg)]
                rs = [res["per_subject"][sid]["l3"]["pearson_r_mean"] for sid in sids]
                f1s = [res["per_subject"][sid]["l2"]["f1"] for sid in sids]
                precs = [res["per_subject"][sid]["l2"]["precision"] for sid in sids]
                recs = [res["per_subject"][sid]["l2"]["recall"] for sid in sids]
                hrs = [res["per_subject"][sid]["l1"]["hr_mae_mean"] for sid in sids]
                hrs_rob = [res["per_subject"][sid]["l1"].get("hr_mae_robust_mean", float("nan")) for sid in sids]
                maes = [res["per_subject"][sid]["l3"]["mae_mean"] for sid in sids]
                entry = {"pearson_r_mean": round(float(np.mean(rs)), 4),
                         "pearson_r_median": round(float(np.median(rs)), 4),
                         "f1_mean": round(float(np.mean(f1s)), 4),
                         "precision_mean": round(float(np.mean(precs)), 4),
                         "recall_mean": round(float(np.mean(recs)), 4),
                         "hr_mae_mean": round(float(np.mean(hrs)), 2),
                         "hr_mae_robust_mean": round(float(np.mean(hrs_rob)), 2),
                         "mae_mean": round(float(np.mean(maes)), 4)}
                if cfg != 0.0:
                    entry["delta_r_mean"] = round(float(np.mean(
                        [per_subj_delta[sid][str(cfg)] for sid in sids])), 4)
                    entry["delta_r_median"] = round(float(np.median(
                        [per_subj_delta[sid][str(cfg)] for sid in sids])), 4)
                per_tier[tier][str(cfg)] = entry
        out[split_name] = {"per_subject_delta_r": per_subj_delta, "per_tier": per_tier}
    return out


def print_tier_summary(tier_results, cfg_scales):
    print("\n" + "=" * 70)
    print("TIER-STRATIFIED (per-subject means; delta-r vs cfg=0)")
    print("=" * 70)
    for split_name, d in tier_results.items():
        print(f"  [{split_name}]")
        for tier, t in d["per_tier"].items():
            print(f"    {tier:<7} n={t['n_subjects']:<3} " + "  ".join(
                f"cfg{cfg:.0f}: r={t[str(cfg)]['pearson_r_mean']:+.3f}"
                + (f" dr={t[str(cfg)]['delta_r_mean']:+.3f}" if cfg != 0.0 else "")
                for cfg in cfg_scales))


def print_summary(all_results, cfg_scales, tolerance_ms):
    """Print a summary table comparing CFG scales and computing delta-r."""
    print("\n" + "=" * 70)
    print("SUMMARY — CFG Scale Comparison")
    print("=" * 70)

    header = (f"{'cfg_scale':>10} | {'Pearson r':>10} | {'R-peak F1':>10} | {'HR MAE':>10} | "
              f"{'HR MAE rob':>10} | {'RMSE':>10} | {'MAE':>10}")
    print(header)
    print("-" * len(header))

    r_values = {}
    for split_name, split_results in all_results.items():
        print(f"\n  [{split_name}]")
        for cfg in cfg_scales:
            key = str(float(cfg))
            if key not in split_results:
                continue
            agg = split_results[key]["aggregate"]
            r_val = agg["l3"]["pearson_r_mean"]
            r_values[(split_name, cfg)] = r_val
            print(f"  {cfg:>8.1f}  | {r_val:>10.4f} | "
                  f"{agg['l2']['f1']:>10.4f} | "
                  f"{agg['l1']['hr_mae_mean']:>10.2f} | "
                  f"{agg['l1'].get('hr_mae_robust_mean', float('nan')):>10.2f} | "
                  f"{agg['l3']['rmse_mean']:>10.4f} | "
                  f"{agg['l3']['mae_mean']:>10.4f}")

    # Delta-r: conditional vs unconditional
    print("\n" + "-" * 70)
    print("DELTA-R (conditional - unconditional):")
    for split_name in all_results:
        r_uncond = r_values.get((split_name, 0.0), None)
        if r_uncond is None:
            continue
        for cfg in cfg_scales:
            if cfg == 0.0:
                continue
            r_cond = r_values.get((split_name, cfg), None)
            if r_cond is None:
                continue
            delta = r_cond - r_uncond
            verdict = "PASS" if delta > 0.05 else ("MARGINAL" if delta > 0.01 else "FAIL")
            print(f"  [{split_name}] cfg={cfg:.1f}: delta-r = {delta:+.4f}  [{verdict}]")

    print("=" * 70)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    model, ckpt_info = load_model_with_ema(
        args.checkpoint, device,
        prediction_type_override=args.prediction_type,
        clamp_range=args.clamp_range,
    )
    print(f"  Training best: epoch {ckpt_info['epoch']}, "
          f"val_loss={ckpt_info['val_loss']}, val_r={ckpt_info['val_r']}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}")

    # Evaluate each split
    all_results = {}
    for split in args.splits:
        print(f"\n{'='*50}")
        print(f"Evaluating split: {split}")
        print(f"{'='*50}")

        dataset = CardioDataset(args.data_dir, split, load_eeg=True)
        print(f"  {len(dataset)} subjects")

        store = {} if args.save_samples else None
        results = evaluate_split(
            model, dataset, split,
            cfg_scales=args.cfg_scales,
            n_windows=args.windows_per_subject,
            ddim_steps=args.ddim_steps,
            tolerance_ms=args.tolerance_ms,
            seed=args.seed,
            device=device,
            sample_store=store,
            noise_seed=args.noise_seed,
            sid_seed=(args.window_seed_mode == "sid"),
        )
        all_results[split] = results
        if store is not None:
            save_samples(store, os.path.join(args.output_dir, f"samples_{split}.npz"))

    # Summary
    print_summary(all_results, args.cfg_scales, args.tolerance_ms)

    # Tier-stratified summary (tiers come from split.json when present, e.g.
    # split_tiered.json copied into the data dir; otherwise a single "all" tier)
    tiers = {}
    split_path = os.path.join(args.data_dir, "split.json")
    if os.path.exists(split_path):
        with open(split_path) as f:
            tiers = json.load(f).get("tier", {})
    tier_results = tier_summary(all_results, args.cfg_scales, tiers)
    print_tier_summary(tier_results, args.cfg_scales)

    # Save results
    out_path = os.path.join(args.output_dir, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "ckpt_info": {k: str(v) for k, v in ckpt_info.items()},
            "cfg_scales": args.cfg_scales,
            "tier_summary": tier_results,
            "ddim_steps": args.ddim_steps,
            "windows_per_subject": args.windows_per_subject,
            "tolerance_ms": args.tolerance_ms,
            "seed": args.seed,
            "noise_seed": args.noise_seed if args.noise_seed is not None else args.seed,
            "window_seed_mode": args.window_seed_mode,
            "results": all_results,
        }, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
