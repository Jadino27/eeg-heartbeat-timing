"""
CW-7 training: loss = (1 - Pearson) [+ spectral_weight * spectral] [+ peak_weight * R-peak localisation]
+ l2sp * L2-SP, AdamW with two parameter groups (filters: no weight decay; selector: weight_decay) plus,
with the peak loss, a third group for its learnable temperature; linear warm-up, evaluation every
`eval_every` steps on fixed selection windows, early stopping with `patience`, checkpoints best/last in
`checkpoint_dir`. Selection score (`select_by`): "corr" = mean over subjects of the per-window lag-0
correlation on valid samples (CW-7); "peak" = mean over subjects of the fraction of interior beats with
|argmax(ŷ) error| <= 50 ms (improvement 1). A NaN loss stops training; the best checkpoint is kept.
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.models.mixture_decoder import masked_corr, spectral_loss
from src.training.peak_loss import PeakLocalisationLoss, peak_score
from src.training.subject_encoder_train import corr_loss


@torch.no_grad()
def evaluate_items(model, items, device, batch=8):
    """Mean lag-0 correlation per subject over its windows.

    Parameters
    ----------
    model : MixtureDecoder
        Model to evaluate (put in eval mode, previous mode restored afterwards).
    items : dict
        sid -> build_eval_item output (keys win (W, C, L+2M), valid (W, L), ecg (W, L)).
    device : torch.device
        Device used for the forward pass.
    batch : int
        Number of windows per forward pass.

    Returns
    -------
    dict
        sid -> float, nan-mean over windows of the masked correlation.
        A warning line is printed for subjects with NaN window correlations.
    """
    was = model.training
    model.eval()
    out = {}
    for sid, it in items.items():
        rs = []
        for a in range(0, len(it["win"]), batch):
            x = torch.as_tensor(it["win"][a:a + batch], dtype=torch.float32, device=device)
            y, _ = model(x)
            r = masked_corr(y, torch.as_tensor(it["ecg"][a:a + batch], device=device),
                            torch.as_tensor(it["valid"][a:a + batch], device=device))
            rs.append(r.cpu().numpy())
        r_all = np.concatenate(rs)
        n_nan = int(np.isnan(r_all).sum())
        if n_nan:
            print(f"[cw7] warning: {n_nan} NaN windows for {sid}", flush=True)
        out[sid] = float(np.nanmean(r_all))
    model.train(was)
    return out


@torch.no_grad()
def evaluate_peaks(model, items, device, batch=8):
    """ŷ peak score per subject: fraction of interior beats with |argmax(ŷ) error| <= 50 ms.

    Parameters
    ----------
    model : MixtureDecoder
    items : dict
        sid -> build_eval_item output with an extra ``rpeaks`` list (window-relative R-peaks per window).
    device : torch.device
    batch : int

    Returns
    -------
    dict
        sid -> float (nan if the subject has no usable beat).
    """
    was = model.training
    model.eval()
    out = {}
    for sid, it in items.items():
        ys = []
        for a in range(0, len(it["win"]), batch):
            y, _ = model(torch.as_tensor(it["win"][a:a + batch], dtype=torch.float32, device=device))
            ys.append(y.cpu().numpy())
        out[sid] = peak_score(np.concatenate(ys), it["rpeaks"], it["valid"])
    model.train(was)
    return out


def _check_items(items):
    """Raise ValueError naming the subject if selection windows or valid ECG are non-finite."""
    for sid, it in items.items():
        if not np.isfinite(np.asarray(it["win"])).all():
            raise ValueError(f"non-finite EEG in selection windows of {sid}")
        valid = np.asarray(it["valid"]).astype(bool)
        if not np.isfinite(np.asarray(it["ecg"])[valid]).all():
            raise ValueError(f"non-finite ECG on valid samples in selection windows of {sid}")


def _save(path, model, opt, step, best, bad, args, per, peak_loss=None):
    cfg = {k: v for k, v in vars(args).items() if v is None or isinstance(v, (int, float, str, bool))}
    cfg.update(K=model.K, n_channels=int(model.filters.shape[1]), hidden=int(model.sel_in.out_channels),
               torch_version=torch.__version__)
    ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "best": best,
          "bad": bad, "sel_per_subject": per, "config": cfg}
    if peak_loss is not None:
        ck["peak_loss"] = peak_loss.state_dict()
        ck["tau"] = peak_loss.tau_value()
    torch.save(ck, path)


def train_mixture_decoder(model, train_ds, sel_items, args, device):
    """Train the mixture decoder and reload the best checkpoint into `model`.

    Seeding is the caller's job (torch/numpy seeds before building the model and dataset).
    The CUDA backward of F.interpolate and of cuDNN convolutions is nondeterministic, so GPU
    runs reproduce only approximately.

    Parameters
    ----------
    model : MixtureDecoder
        Model (already initialised, e.g. via init_from).
    train_ds : torch.utils.data.Dataset
        Yields (x, y, start, sid); iterated once, in order. Needs
        len(train_ds) // batch_size >= steps (set n_items accordingly).
    sel_items : dict
        sid -> build_eval_item output used for selection (evaluate_items).
    args : argparse.Namespace
        Needs batch_size, steps, eval_every, patience, lr_filters, lr_selector, weight_decay,
        l2sp, spectral_weight, warmup_steps, workers, checkpoint_dir, logdir; optional peak_weight
        (default 0, no peak loss), select_by ("corr" default, or "peak": needs ``rpeaks`` in sel_items),
        lr_tau (default 1e-2).
    device : torch.device
        Training device.

    Returns
    -------
    float
        Best mean selection score (correlation or ŷ peak score, see select_by).

    Raises
    ------
    ValueError
        If selection windows contain non-finite values.
    RuntimeError
        If no finite selection score was ever obtained.
    """
    assert len(train_ds) // args.batch_size >= args.steps, (
        f"dataset too short: {len(train_ds)} items // batch {args.batch_size} < {args.steps} steps; "
        f"increase n_items to at least {args.steps * args.batch_size}")
    _check_items(sel_items)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_path = os.path.join(args.checkpoint_dir, "best_mixture_decoder.pth")
    last_path = os.path.join(args.checkpoint_dir, "last_mixture_decoder.pth")
    model.to(device).train()
    peak_weight = getattr(args, "peak_weight", 0.0)
    select_by = getattr(args, "select_by", "corr")
    if select_by not in ("corr", "peak"):
        raise ValueError(f"select_by must be 'corr' or 'peak', got {select_by!r}")
    if select_by == "peak" and not all("rpeaks" in it for it in sel_items.values()):
        raise ValueError("select_by='peak' needs 'rpeaks' in every selection item")
    peak_fn = PeakLocalisationLoss().to(device) if peak_weight > 0 else None
    sel_params = [p for n, p in model.named_parameters() if n.startswith("sel_")]
    groups = [{"params": [model.filters], "lr": args.lr_filters, "weight_decay": 0.0},
              {"params": sel_params, "lr": args.lr_selector, "weight_decay": args.weight_decay}]
    if peak_fn is not None:
        groups.append({"params": [peak_fn.log_tau], "lr": getattr(args, "lr_tau", 1e-2), "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    grouped = {id(p) for g in opt.param_groups[:2] for p in g["params"]}
    assert grouped == {id(p) for p in model.parameters() if p.requires_grad}, \
        "optimizer groups do not cover all trainable parameters"
    base = [g["lr"] for g in opt.param_groups]
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        drop_last=True, pin_memory=(device.type == "cuda"),
                        persistent_workers=(args.workers > 0))
    state = {"best": -np.inf, "bad": 0, "saved": False}
    writer = SummaryWriter(args.logdir)

    def run_eval(step, loss_val, final_note=False):
        """Evaluate, log, update best/patience bookkeeping and write checkpoints. Returns True to stop."""
        per_corr = evaluate_items(model, sel_items, device)
        corr = float(np.mean(list(per_corr.values())))
        writer.add_scalar("val/sel_corr", corr, step)
        msg = f"[cw7] step {step} loss {loss_val:.4f} sel_corr {corr:.4f}"
        if all("rpeaks" in it for it in sel_items.values()):
            per_peak = evaluate_peaks(model, sel_items, device)
            peak = float(np.nanmean(list(per_peak.values())))
            writer.add_scalar("val/sel_peak50", peak, step)
            msg += f" sel_peak50 {peak:.4f}"
        if peak_fn is not None:
            writer.add_scalar("train/tau", peak_fn.tau_value(), step)
            msg += f" tau {peak_fn.tau_value():.3f}"
        per = per_corr if select_by == "corr" else per_peak
        score = corr if select_by == "corr" else peak
        for sid, r in per.items():
            writer.add_scalar(f"val_subj/{sid}", r, step)
        print(msg, flush=True)
        if not np.isfinite(score):
            if not state["saved"] and final_note:
                raise RuntimeError(f"non-finite selection score at step {step}; no best checkpoint written")
            state["bad"] += 1
        elif score > state["best"]:
            state["best"], state["bad"], state["saved"] = score, 0, True
            _save(best_path, model, opt, step, state["best"], state["bad"], args, per, peak_fn)
            print("  new best (saved)" if not final_note else
                  "  (no evaluation during training; final evaluation saved as best)", flush=True)
        else:
            state["bad"] += 1
        _save(last_path, model, opt, step, state["best"], state["bad"], args, per, peak_fn)
        return state["bad"] >= args.patience

    try:
        step, last_eval, last_loss, n_evals = 0, 0, float("nan"), 0
        for x, y, _, _, beats in loader:
            step += 1
            for g, lr in zip(opt.param_groups, base):
                g["lr"] = lr * min(1.0, step / max(args.warmup_steps, 1))
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            yhat, _ = model(x)
            l_corr = corr_loss(yhat, y)
            l_sp = model.l2sp()
            loss = l_corr + args.l2sp * l_sp
            l_spec = l_peak = None
            if args.spectral_weight > 0:
                l_spec = spectral_loss(yhat, y)
                loss = loss + args.spectral_weight * l_spec
            if peak_fn is not None:
                l_peak = peak_fn(yhat, beats.to(device, non_blocking=True))
                loss = loss + peak_weight * l_peak
            if not torch.isfinite(loss):
                print(f"[cw7] non-finite loss at step {step}; stopping", flush=True)
                step -= 1
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last_loss = loss.item()
            if step % 50 == 0:
                writer.add_scalar("train/loss", last_loss, step)
                writer.add_scalar("train/corr_loss", l_corr.item(), step)
                writer.add_scalar("train/l2sp", l_sp.item(), step)
                if l_spec is not None:
                    writer.add_scalar("train/spectral", l_spec.item(), step)
                if l_peak is not None:
                    writer.add_scalar("train/peak", l_peak.item(), step)
                writer.add_scalar("train/lr", opt.param_groups[0]["lr"], step)
            if step % args.eval_every == 0:
                last_eval = step
                n_evals += 1
                if run_eval(step, last_loss):
                    print(f"[cw7] early stopping at step {step}; best {state['best']:.4f}", flush=True)
                    break
            if step >= args.steps:
                break
        if step > last_eval and state["bad"] < args.patience:
            run_eval(step, last_loss, final_note=(n_evals == 0))
    finally:
        writer.close()
    if not state["saved"]:
        raise RuntimeError("no finite selection score obtained; no best checkpoint written")
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    return state["best"]
