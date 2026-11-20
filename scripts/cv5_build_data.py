"""Build the subject-wise CV data (spec §5, §7). Run once on the cluster after scripts/cv5_folds.py.

1. ../dati/cv5/last30/{sid}_{eeg,ecg,rpeaks}.npy — LAST 30 % oracle files of all 69 subjects (symlinks to
   processed_cardio_sync_yhat for original val/test subjects, to processed_cardio_sync_yhat_trainheld for original
   train subjects). Used as --yhat-dir by make_encoder_condition and as generator validation data.
2. ../dati/cv5/first70/{sid}_* — FIRST 70 % oracle ŷ of all 69 subjects: symlinks for original train subjects;
   computed with segment_condition from ../dati/cw5_sync/oracle_params for original val/test subjects (whole recording
   from start 0, then cut at int(0.7·T), so no artificial edge). Consistency check: the same computation for 3
   original train subjects must match their existing files (max |diff| < 1e-3), else abort.
3. ../dati/cv5/fold{k}/gen/ — generator data of fold k (arm A): train = train_A (first70), val = heldout (last30),
   split.json {"train", "val", "test": [], "tier"}.
4. ../dati/cv5/fold{k}/split_A.json, split_B.json — {"train": train_arm, "val": heldout, "test": test_arm, "tier"}
   (test_A for arm A, test_all for arm B) for main_mixture_decoder / rhythm_tracker_fit / make_encoder_condition.

Usage (cluster, from progetti/): python3 scripts/cv5_build_data.py --folds data/cv5_folds.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.evaluation.make_encoder_condition import segment_condition  # noqa: E402


def link(src, dst):
    assert os.path.exists(src), f"missing source {src}"
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def oracle_first70(sid, data_dir, params_dir):
    """(ŷ (1, n) float32, ecg (n,), rpeaks) on [0, int(0.7·T)) from the stored oracle parameters."""
    P = np.load(os.path.join(params_dir, f"{sid}.npz"))
    eeg = np.asarray(np.load(os.path.join(data_dir, f"{sid}_eeg.npy")), dtype=np.float64)
    ecg = np.load(os.path.join(data_dir, f"{sid}_ecg.npy"))
    rp = np.load(os.path.join(data_dir, f"{sid}_rpeaks.npy"))
    T = min(eeg.shape[1], ecg.shape[0])
    end = int(0.7 * T)
    stats = tuple(torch.tensor([float(P[x])], dtype=torch.float64) for x in ("z_med", "z_iqr", "y_med", "y_iqr"))
    y = segment_condition(P["s"], P["w"], eeg[:, :T], 0, stats=stats)[:end]
    return y.astype(np.float32)[None], np.asarray(ecg[:end], dtype=np.float32), rp[(rp >= 0) & (rp < end)]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folds", default="data/cv5_folds.json")
    p.add_argument("--split", default="data/split_sync.json")
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync")
    p.add_argument("--yhat-dir", default="../dati/processed_cardio_sync_yhat")
    p.add_argument("--trainheld-dir", default="../dati/processed_cardio_sync_yhat_trainheld")
    p.add_argument("--params-dir", default="../dati/cw5_sync/oracle_params")
    p.add_argument("--out-root", default="../dati/cv5")
    a = p.parse_args()
    split = json.load(open(a.split))
    folds = json.load(open(a.folds))
    orig_train = set(split["train"])
    tier = split["tier"]
    last30, first70 = os.path.join(a.out_root, "last30"), os.path.join(a.out_root, "first70")
    os.makedirs(last30, exist_ok=True)
    os.makedirs(first70, exist_ok=True)

    for sid in sorted(set(split["train"]) | set(split["val"]) | set(split["test"])):
        src = a.trainheld_dir if sid in orig_train else a.yhat_dir
        for f in ("eeg", "ecg", "rpeaks"):
            link(os.path.join(src, f"{sid}_{f}.npy"), os.path.join(last30, f"{sid}_{f}.npy"))

    checks = {}
    for sid in sorted(orig_train)[:3]:                       # consistency check on original train subjects
        y, e, r = oracle_first70(sid, a.data_dir, a.params_dir)
        ref = np.load(os.path.join(a.yhat_dir, f"{sid}_eeg.npy"))
        ref_e = np.load(os.path.join(a.yhat_dir, f"{sid}_ecg.npy"))
        assert y.shape == ref.shape and e.shape == ref_e.shape, (sid, y.shape, ref.shape, e.shape, ref_e.shape)
        ref_r = np.load(os.path.join(a.yhat_dir, f"{sid}_rpeaks.npy"))
        checks[sid] = {"max_abs_diff_yhat": float(np.abs(y - ref).max()), "max_abs_diff_ecg": float(np.abs(e - ref_e).max()),
                       "rpeaks_equal": bool(np.array_equal(np.asarray(r, np.int64), np.asarray(ref_r, np.int64)))}
        assert checks[sid]["max_abs_diff_ecg"] < 1e-4 and checks[sid]["rpeaks_equal"], f"first-70 % ECG/R-peaks differ for {sid}"
        print("check", sid, checks[sid], flush=True)
        assert checks[sid]["max_abs_diff_yhat"] < 1e-3, f"first-70 % oracle recomputation differs for {sid}"
    for sid in sorted(set(split["train"]) | set(split["val"]) | set(split["test"])):
        if sid in orig_train:
            for f in ("eeg", "ecg", "rpeaks"):
                link(os.path.join(a.yhat_dir, f"{sid}_{f}.npy"), os.path.join(first70, f"{sid}_{f}.npy"))
        else:
            y, e, r = oracle_first70(sid, a.data_dir, a.params_dir)
            np.save(os.path.join(first70, f"{sid}_eeg.npy"), y)
            np.save(os.path.join(first70, f"{sid}_ecg.npy"), e)
            np.save(os.path.join(first70, f"{sid}_rpeaks.npy"), r)
            print("first70", sid, y.shape, flush=True)

    for k, f in enumerate(folds["folds"]):
        fd = os.path.join(a.out_root, f"fold{k}")
        gd = os.path.join(fd, "gen")
        os.makedirs(gd, exist_ok=True)
        for sid in f["train_A"]:
            for x in ("eeg", "ecg", "rpeaks"):
                link(os.path.join(first70, f"{sid}_{x}.npy"), os.path.join(gd, f"{sid}_{x}.npy"))
        for sid in f["heldout"]:
            for x in ("eeg", "ecg", "rpeaks"):
                link(os.path.join(last30, f"{sid}_{x}.npy"), os.path.join(gd, f"{sid}_{x}.npy"))
        json.dump({"train": f["train_A"], "val": f["heldout"], "test": [], "tier": tier},
                  open(os.path.join(gd, "split.json"), "w"), indent=1)
        for arm, tr, te in (("A", f["train_A"], f["test_A"]), ("B", f["train_B"], f["test_all"])):
            json.dump({"train": tr, "val": f["heldout"], "test": te, "tier": tier},
                      open(os.path.join(fd, f"split_{arm}.json"), "w"), indent=1)
        print(f"fold {k}: gen train {len(f['train_A'])} val {len(f['heldout'])}; test A {len(f['test_A'])} B {len(f['test_all'])}")
    # pre-flight over all subjects: every file exists and has the length the later steps assert
    lengths = {}
    for sid in sorted(set(split["train"]) | set(split["val"]) | set(split["test"])):
        T = min(np.load(os.path.join(a.data_dir, f"{sid}_eeg.npy"), mmap_mode="r").shape[1],
                np.load(os.path.join(a.data_dir, f"{sid}_ecg.npy"), mmap_mode="r").shape[0])
        n30 = np.load(os.path.join(last30, f"{sid}_ecg.npy"), mmap_mode="r").shape[0]
        y30 = np.load(os.path.join(last30, f"{sid}_eeg.npy"), mmap_mode="r").shape[1]
        n70 = np.load(os.path.join(first70, f"{sid}_ecg.npy"), mmap_mode="r").shape[0]
        y70 = np.load(os.path.join(first70, f"{sid}_eeg.npy"), mmap_mode="r").shape[1]
        assert n30 == y30 == T - int(0.7 * T), (sid, "last30", n30, y30, T - int(0.7 * T))
        assert n70 == y70 == int(0.7 * T), (sid, "first70", n70, y70, int(0.7 * T))
        for d in (last30, first70):
            assert os.path.exists(os.path.join(d, f"{sid}_rpeaks.npy")), (sid, d)
        lengths[sid] = {"T": int(T), "last30": int(n30), "first70": int(n70)}
    print(f"pre-flight OK for {len(lengths)} subjects", flush=True)
    json.dump({"checks": checks, "lengths": lengths}, open(os.path.join(a.out_root, "build_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
