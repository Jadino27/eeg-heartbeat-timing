"""
CW-7: train one MixtureDecoder.

Without --fold: train on all training subjects of --split-file, initialised at the pooled decoder
W_all. With --fold k: train without fold k (folds of crossfit_decoders.npz), initialised at the
fold-excluded pooled decoder W_k and with PCA directions from the remaining subjects only; then
score the best model on the held-out fold's subjects (20 windows each inside their first 70 %),
written to <checkpoint-dir>/heldout.json (mean correlation and ŷ peak score). Early stopping always uses the
validation subjects' selection windows ([60 s, 70 %), never their evaluated last 30 %), scored by correlation
(--select-by corr, CW-7) or by the ŷ peak score (--select-by peak, improvement 1). --peak-weight adds the
R-peak localisation loss (src/training/peak_loss.py).

Usage (cluster, from progetti/):
    python3 -m src.main_mixture_decoder --data-dir ../dati/processed_cardio_sync --split-file data/split_sync.json \
        --crossfit ../dati/processed_cardio_sync_pooledcf/crossfit_decoders.npz \
        --fits-dir eda_output/bcg_atlas_sync/fits --K 4 --fold 0 \
        --logdir runs/cw7/K4_f0 --checkpoint-dir checkpoints/cw7/K4_f0
"""

import argparse
import json
import os

import numpy as np
import torch

from src.data.decoder_window_dataset import DecoderWindowDataset
from src.data.subject_context_dataset import build_eval_item, load_recording, selection_window_starts
from src.models.mixture_decoder import FS, MixtureDecoder, deviation_pcs
from src.models.subject_encoder import WIN
from src.training.mixture_decoder_train import _check_items, evaluate_items, evaluate_peaks, train_mixture_decoder


def parse_args():
    """
    Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Run configuration (data paths, K, fold, loss/optimiser settings, output dirs).
    """
    p = argparse.ArgumentParser(description="CW-7 mixture shared decoder")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--crossfit", required=True, help="crossfit_decoders.npz (W_k, W_all, folds)")
    p.add_argument("--fits-dir", required=True)
    p.add_argument("--K", type=int, required=True)
    p.add_argument("--fold", type=int, default=None)
    p.add_argument("--spectral-weight", type=float, default=0.0)
    p.add_argument("--peak-weight", type=float, default=0.0, help="weight of the R-peak localisation loss")
    p.add_argument("--select-by", choices=["corr", "peak"], default="corr",
                   help="early-stopping score on the selection windows")
    p.add_argument("--lr-tau", type=float, default=1e-2, help="lr of the peak loss temperature")
    p.add_argument("--l2sp", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--lr-filters", type=float, default=3e-4)
    p.add_argument("--lr-selector", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", required=True)
    p.add_argument("--checkpoint-dir", required=True)
    return p.parse_args()


def window_items(data_dir, sids, n=20):
    """
    Build evaluation items for a set of subjects.

    Windows are ``selection_window_starts`` in [60 s, 70 %) of each recording, ``n`` per subject.
    The 60-s context built by ``build_eval_item`` is unused here (the decoder is subject-agnostic).

    Parameters
    ----------
    data_dir : str
        Directory of the processed recordings.
    sids : list of str
        Subject identifiers.
    n : int
        Number of windows per subject.

    Returns
    -------
    items : dict
        sid -> ``build_eval_item`` output plus ``rpeaks``: window-relative R-peaks of each window.
    dropped : list of str
        Subjects with no room for selection windows (a warning is printed for them).
    """
    items, dropped = {}, []
    for s in sids:
        rec = load_recording(data_dir, s, mmap=True)
        starts = selection_window_starts(rec["T"], 60 * FS, n)
        if starts:
            items[s] = build_eval_item(rec, starts, context_sec=60)
            rp = rec["rpeaks"]
            items[s]["rpeaks"] = [rp[(rp >= w) & (rp < w + WIN)] - w for w in starts]
        else:
            dropped.append(s)
    if dropped:
        print(f"[cw7] warning: no selection windows for {dropped}", flush=True)
    return items, dropped


def main():
    """
    Train one MixtureDecoder (optionally on a cross-fit fold) and write summary/held-out JSON.

    Returns
    -------
    None
    """
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.split_file) as f:
        split = json.load(f)
    cf = np.load(args.crossfit)
    folds = json.loads(str(cf["folds"]))
    assert sorted(sum(folds, [])) == sorted(split["train"]), "crossfit folds must cover the training subjects"
    if args.fold is not None and not 0 <= args.fold < len(folds):
        raise SystemExit("--fold must be in [0, n_folds)")
    if args.fold is None:
        train, held, w0 = list(split["train"]), [], cf["W_all"]
    else:
        held = folds[args.fold]
        train = [s for s in split["train"] if s not in held]
        w0 = cf["W_k"][args.fold]
    model = MixtureDecoder(args.K)
    model.init_from(w0, deviation_pcs(args.fits_dir, train, max(args.K - 1, 0)))
    ds = DecoderWindowDataset(args.data_dir, train, n_items=args.steps * args.batch_size, seed=args.seed)
    sel_items, dropped_sel = window_items(args.data_dir, split["val"])
    best = train_mixture_decoder(model, ds, sel_items, args, device)
    ck = torch.load(os.path.join(args.checkpoint_dir, "best_mixture_decoder.pth"), map_location="cpu",
                    weights_only=False)
    out = {"K": args.K, "fold": args.fold, "spectral_weight": args.spectral_weight,
           "peak_weight": args.peak_weight, "select_by": args.select_by, "tau": ck.get("tau"),
           "best_sel_score": best, "best_sel_corr": best if args.select_by == "corr" else None,
           "n_train": len(train), "heldout_subjects": held, "train_subjects": train,
           "sel_per_subject": ck["sel_per_subject"], "dropped_selection_subjects": dropped_sel,
           "dropped_heldout_subjects": [], "args": dict(vars(args))}
    if held:
        held_items, out["dropped_heldout_subjects"] = window_items(args.data_dir, held)
        _check_items(held_items)
        per = evaluate_items(model, held_items, device)
        out.update(heldout=per, heldout_mean=float(np.nanmean(list(per.values()))))
        pk = evaluate_peaks(model, held_items, device)
        out.update(heldout_peak50=pk, heldout_peak50_mean=float(np.nanmean(list(pk.values()))))
    with open(os.path.join(args.checkpoint_dir, "heldout.json" if held else "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("heldout", "heldout_peak50", "sel_per_subject", "train_subjects",
                                   "heldout_subjects", "args")}))


if __name__ == "__main__":
    main()
