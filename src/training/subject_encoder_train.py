"""
CW-5 stage-1 training: SubjectEncoder with a lag-0 correlation loss.

Loss = 1 - corr(yhat_raw, ECG) per window (unscaled condition: correlation is
invariant to the affine robust scaling; the clip is negligible). Model
selection: NaN-safe mean over the validation subjects of the per-window lag-0
correlation of the SCALED condition on SELECTION windows placed between the
context and the evaluated last 30 % of each recording
(``selection_window_starts``); the CW-4b evaluation windows are reserved for
the final evaluation and never used for selection. The context length is the
training one (``args.context_sec``) — the quantity that stage 2 consumes.

Checkpoints (in ``args.checkpoint_dir``):
  - ``best_subject_encoder.pth``: best model (+ metadata) for evaluation;
  - ``last_subject_encoder.pth``: full state at the last evaluation (model,
    optimizer, scheduler, step, best_val, patience counter, augmentation and
    torch RNG states) — ``--resume`` continues from it, including the data stream.

Diagnostics (TensorBoard), added on code-review request:
  - every 50 steps, ``train/grad_norm_spatial`` and ``train/grad_norm_temporal``:
    L2 norm of the gradients of ``model.spatial`` / ``model.temporal`` after
    ``backward()`` and before clipping (the spatial head starts with ~15x
    smaller gradients; this shows whether s actually learns);
  - with CUDA, peak allocated memory (GB) is printed with the first
    ``[cw5] step`` evaluation line and logged as ``train/max_mem_gb``.
"""

import math
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.data.subject_context_dataset import build_eval_item
from src.models.subject_encoder import apply_condition, raw_condition


def corr_loss(y, target):
    """Mean over (B, W) of 1 - Pearson correlation along the last dim."""
    y = y - y.mean(dim=-1, keepdim=True)
    t = target - target.mean(dim=-1, keepdim=True)
    r = (y * t).sum(-1) / (y.norm(dim=-1) * t.norm(dim=-1)).clamp_min(1e-8)
    return (1.0 - r).mean()


def _grad_norm(module):
    """L2 norm over all parameter gradients of a module (0.0 if none)."""
    sq = [p.grad.detach().float().pow(2).sum() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(sq).sum().sqrt()) if sq else 0.0


@torch.no_grad()
def evaluate_subjects(model, recordings, windows, device, context_sec=60):
    """Per-subject mean lag-0 corr of the scaled condition on fixed windows.

    Args:
        recordings: {sid: recording dict (load_recording)}
        windows: {sid: [start_abs, ...]}
    Returns:
        {sid: mean corr}
    """
    model.eval()
    out = {}
    for sid, starts in windows.items():
        item = build_eval_item(recordings[sid], starts, context_sec=context_sec)
        ctx = torch.tensor(item["ctx"])[None].to(device)
        s, k = model(ctx)
        y = apply_condition(s.double(), k.double(), torch.tensor(item["win"], dtype=torch.float64)[None].to(device),
                            ctx.double(), valid=torch.tensor(item["valid"])[None].to(device))[0].cpu().numpy()
        out[sid] = float(np.nanmean([np.corrcoef(y[i], item["ecg"][i])[0, 1] for i in range(len(starts))]))
    model.train()
    return out


def _augment(batch, rng, mask_frac=(0.1, 0.2), amp=(0.8, 1.2)):
    """Random channel masking of the context; same amplitude factor for context and windows."""
    ctx, win = batch["ctx"], batch["win"]
    B, C, _ = ctx.shape
    for b in range(B):
        n = int(rng.uniform(*mask_frac) * C)
        ctx[b, rng.choice(C, n, replace=False)] = 0.0
        g = rng.uniform(*amp)
        ctx[b] *= g
        win[b] *= g
    return ctx, win


def _save_last(path, model, opt, sched, step, best, bad, rng, per, args):
    """Write the full resumable training state (atomic replace)."""
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "step": step, "best_val": best, "bad": bad,
                "rng_state": rng.get_state(), "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "val_per_subject": per, "config": vars(args)}, tmp)
    os.replace(tmp, path)


def train_subject_encoder(model, train_ds, val_recordings, val_windows, args, device):
    """Train with AdamW + warmup/cosine; validate every args.eval_every steps; early stop.

    Parameters
    ----------
    model : SubjectEncoder
    train_ds : SubjectContextDataset
        Virtual-length dataset; item ``i`` is deterministic given its seed.
    val_recordings : dict
        {sid: recording dict (load_recording)}.
    val_windows : dict
        {sid: [start_abs, ...]} model-selection windows.
    args : argparse.Namespace
        Needs checkpoint_dir, logdir, batch_size, workers, lr, weight_decay,
        warmup_steps, steps, seed, resume, eval_every, patience, context_sec.
    device : torch.device

    Returns
    -------
    float
        Best (finite) validation correlation, -inf if none was finite.

    Notes
    -----
    Saves ``best_subject_encoder.pth`` (model + metadata, for evaluation) on
    improvement and ``last_subject_encoder.pth`` (complete state) at every
    evaluation. With ``args.resume`` the last state is restored, including the
    patience counter, the augmentation RNG and the torch RNG (dropout), and
    the data loader restarts at item ``step * batch_size``: a run resumed
    after a crash is bit-identical to an uninterrupted one (CPU; tested).
    """
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    writer = SummaryWriter(args.logdir)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min(1.0, (st + 1) / args.warmup_steps)
        * 0.5 * (1 + math.cos(math.pi * min(st, args.steps) / args.steps)))
    rng = np.random.RandomState(args.seed)
    best, bad, step = -np.inf, 0, 0
    resumed_torch_rng = None
    ckpt_path = os.path.join(args.checkpoint_dir, "best_subject_encoder.pth")
    last_path = os.path.join(args.checkpoint_dir, "last_subject_encoder.pth")
    if args.resume:
        if os.path.exists(last_path):
            ck = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            step, best, bad = ck["step"], ck["best_val"], ck["bad"]
            rng.set_state(ck["rng_state"])
            resumed_torch_rng = (ck["torch_rng_state"], ck.get("cuda_rng_state"))
            print(f"[cw5] resumed from {last_path}: step {step}, best {best:.4f}, bad {bad}", flush=True)
        else:
            print(f"[cw5] --resume: {last_path} not found, starting from scratch", flush=True)
    # Sequential indices step*B, step*B+1, ...: every step gets distinct items
    # (the dataset seeds item i with seed+i), and a resumed run continues the stream.
    workers = args.workers
    loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=workers,
                        sampler=range(step * args.batch_size, len(train_ds)), drop_last=True,
                        persistent_workers=workers > 0, pin_memory=torch.cuda.is_available(),
                        multiprocessing_context="fork" if workers > 0 else None)
    batches = iter(loader)                     # draws the loader base seed from the torch RNG
    if resumed_torch_rng is not None:          # restore after that draw: dropout continues exactly
        torch.set_rng_state(resumed_torch_rng[0].cpu())
        if resumed_torch_rng[1] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu() for t in resumed_torch_rng[1]])
    model.train()
    mem_logged = False
    for batch in batches:
        if step >= args.steps:
            break
        ctx, win = _augment({k: v.clone() for k, v in batch.items() if k in ("ctx", "win")}, rng)
        ctx = ctx.to(device, non_blocking=True)
        win = win.to(device, non_blocking=True)
        ecg = batch["ecg"].to(device, non_blocking=True)
        s, k = model(ctx)
        loss = corr_loss(raw_condition(s, k, win), ecg)
        opt.zero_grad(); loss.backward()
        if (step + 1) % 50 == 0:
            writer.add_scalar("train/grad_norm_spatial", _grad_norm(model.spatial), step + 1)
            writer.add_scalar("train/grad_norm_temporal", _grad_norm(model.temporal), step + 1)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 50 == 0:
            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
        if step % args.eval_every == 0:
            per = evaluate_subjects(model, val_recordings, val_windows, device, context_sec=args.context_sec)
            vals = np.array(list(per.values()), dtype=float)
            n_nan = int(np.isnan(vals).sum())
            val = float(np.nanmean(vals)) if n_nan < len(vals) else float("nan")
            writer.add_scalar("val/corr_mean", val, step)
            writer.add_scalar("val/n_nan_subjects", n_nan, step)
            s_spread = float(torch.pdist(s.detach()).mean()) if s.shape[0] > 1 else float("nan")
            writer.add_scalar("train/s_spread", s_spread, step)
            print(f"[cw5] step {step} loss {loss.item():.4f} val_corr {val:.4f} "
                  f"(nan subjects {n_nan}/{len(vals)}) s_spread {s_spread:.3f}", flush=True)
            if torch.cuda.is_available() and not mem_logged:
                mem = torch.cuda.max_memory_allocated() / 1e9
                print(f"  peak GPU memory {mem:.2f} GB", flush=True)
                writer.add_scalar("train/max_mem_gb", mem, step)
                mem_logged = True
            stop = False
            if np.isfinite(val) and val > best:
                best, bad = val, 0
                torch.save({"model": model.state_dict(), "step": step, "best_val": best,
                            "val_per_subject": per, "config": vars(args)}, ckpt_path)
                print(f"  new best {best:.4f} (saved)", flush=True)
            else:
                bad += 1
                stop = bad >= args.patience
            _save_last(last_path, model, opt, sched, step, best, bad, rng, per, args)
            if stop:
                print(f"Early stopping at step {step}; best val_corr {best:.4f}", flush=True)
                break
    writer.close()
    return best
