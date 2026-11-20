"""
CW-5 stage 1: train the SubjectEncoder (EEG-only calibration).

Usage (cluster):
    python3 -m src.main_subject_encoder --data-dir ../dati/processed_cardio \
        --split-file ../dati/cw5/split_tiered.json \
        --logdir runs/cw5_stage1 --checkpoint-dir checkpoints/cw5_stage1

Model selection uses ``--n-select-windows`` evenly spaced windows per validation
subject between its context and the last 30 % of the recording
(``selection_window_starts``). The CW-4b evaluation windows (``--eval-windows``)
lie in the last 30 % and are reserved for the final GO evaluation; they are
not used here. With ``--fold k``, ``_fold{k}`` is appended to --logdir and
--checkpoint-dir.
"""

import argparse
import json
import os

import numpy as np
import torch

from src.data.subject_context_dataset import SubjectContextDataset, load_recording, selection_window_starts
from src.models.subject_encoder import FS, SubjectEncoder
from src.training.subject_encoder_train import train_subject_encoder


def parse_args():
    p = argparse.ArgumentParser(description="CW-5 SubjectEncoder training")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--eval-windows", default=None,
                   help="CW-4b evaluation windows; reserved for the final evaluation, NOT used for model selection")
    p.add_argument("--n-select-windows", type=int, default=20,
                   help="model-selection windows per validation subject (between context and 0.7*T)")
    p.add_argument("--logdir", default="runs/cw5_stage1")
    p.add_argument("--checkpoint-dir", default="checkpoints/cw5_stage1")
    p.add_argument("--context-sec", type=float, default=60.0)
    p.add_argument("--n-windows", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", type=int, default=None, help="cross-fitting: exclude this fold of the train subjects")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--max-train-subjects", type=int, default=None, help="smoke tests only")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.load(open(args.split_file))
    train = list(split["train"])
    if args.fold is not None:
        folds = np.array_split(np.random.RandomState(42).permutation(train), args.n_folds)
        held = set(folds[args.fold])
        train = [s for s in train if s not in held]
        print(f"fold {args.fold}: training on {len(train)} subjects, {len(held)} held out")
    if args.max_train_subjects:
        train = train[: args.max_train_subjects]
    if args.fold is not None:
        args.logdir = f"{args.logdir.rstrip(os.sep)}_fold{args.fold}"
        args.checkpoint_dir = f"{args.checkpoint_dir.rstrip(os.sep)}_fold{args.fold}"
    if args.eval_windows:
        print(f"note: --eval-windows {args.eval_windows} is reserved for the final evaluation; "
              "model selection uses selection windows before 0.7*T")
    context_samples = int(args.context_sec * FS)
    val_recs, windows = {}, {}
    for sid in split["val"]:
        rec = load_recording(args.data_dir, sid, mmap=True)
        starts = selection_window_starts(rec["T"], context_samples=context_samples, n=args.n_select_windows)
        if not starts:
            print(f"  val subject {sid}: no selection window fits (T={rec['T']}), skipped")
            continue
        val_recs[sid], windows[sid] = rec, starts
    n_sel = sum(len(v) for v in windows.values())
    print(f"device {device} | train subjects {len(train)} | val subjects {len(windows)} "
          f"| selection windows {n_sel} total "
          f"({', '.join(f'{sid}:{len(v)}' for sid, v in windows.items())})")
    print(f"logdir {args.logdir} | checkpoint dir {args.checkpoint_dir}")
    ds = SubjectContextDataset(args.data_dir, train, context_samples=context_samples,
                               n_windows=args.n_windows, frac=0.7, seed=args.seed)
    model = SubjectEncoder().to(device)
    print(f"SubjectEncoder params: {sum(p.numel() for p in model.parameters()):,}")
    best = train_subject_encoder(model, ds, val_recs, windows, args, device)
    print(f"Done. best val_corr {best:.4f}")


if __name__ == "__main__":
    main()
