"""
Preprocessing pipeline for CardioTranslator.

Converts raw .mat files into preprocessed .npy files — one per subject.
Each subject gets three files:
  - {subject}_eeg.npy:    (128, T) float32 — filtered, scaled, clipped EEG
  - {subject}_ecg.npy:    (T,) float32     — filtered, scaled, clipped ECG
  - {subject}_rpeaks.npy: (N,) int32       — R-peak sample indices

Also writes:
  - split.json: which subjects go in train/val/test
  - preprocessing_log.json: per-subject stats for debugging

The key preprocessing steps:
  1. Bandpass 0.5-40 Hz + notch 50 Hz (removes drift and power line noise,
     preserves cardiac band 0.8-2 Hz)
  2. Robust scaling (median/IQR) — resists outlier artifacts
  3. Hard clip at +/-10 — removes extreme artifacts, safe for fp16

We use ALL 128 EEG channels (no channel selection). The model will learn
which channels carry cardiac information via self-attention.

Optional re-synchronisation (--sync-table, from src/data/estimate_sync.py):
the ECG and its R-peaks are moved onto the EEG time base with the per-subject
offset + common drift, and both signals are cropped to the span where the
shifted ECG exists (src/data/sync.py). Subjects whose offset is not reliable are
handled by --unreliable: skip (not written, removed from split.json),
population (median offset of the reliable training subjects) or none.

Usage:
    python -m src.data.preprocess --data-dir data/WP2 \
        --output-dir data/processed_cardio
    python -m src.data.preprocess --data-dir data/WP2 \
        --output-dir data/processed_cardio_sync --sync-table data/sync_table.json
"""

import argparse
import json
import os

import numpy as np
import scipy.io as sio
import scipy.signal as signal
from tqdm import tqdm

from src.data.sync import resynchronise


def load_group_labels(data_dir):
    """Load depressed/control group assignments from Depressi_e_control.mat.

    The dataset has two clinical groups: depressed (PHQ >= 10) and control.
    We need these labels for stratified train/val/test splitting, so both
    groups are proportionally represented in each split.

    Returns:
        dict mapping subject ID (e.g. 'P001') to group (1=depressed, 0=control)
    """
    mat = sio.loadmat(os.path.join(data_dir, "Depressi_e_control.mat"))
    depressed = set(int(x) for x in mat["Depressed"].flatten())
    control = set(int(x) for x in mat["Control"].flatten())

    groups = {}
    for sid_num in depressed:
        groups[f"P{sid_num:03d}"] = 1
    for sid_num in control:
        groups[f"P{sid_num:03d}"] = 0
    return groups


def train_val_test_split(subject_list, group_labels, val_size=14, test_size=14,
                         seed=42):
    """Stratified split ensuring proportional depressed/control in each set.

    Uses a fixed random seed for reproducibility — every experiment sees the
    same 65 train / 14 val / 14 test subjects.

    Args:
        subject_list: sorted list of subject IDs
        group_labels: dict from load_group_labels()
        val_size: number of validation subjects
        test_size: number of test subjects
        seed: random seed (42 = same split as all previous experiments)

    Returns:
        (train_ids, val_ids, test_ids): three sorted lists of subject IDs
    """
    rng = np.random.RandomState(seed)

    depressed = [s for s in subject_list if group_labels.get(s) == 1]
    control = [s for s in subject_list if group_labels.get(s) == 0]

    rng.shuffle(depressed)
    rng.shuffle(control)

    n_dep = len(depressed)
    n_ctrl = len(control)
    total = n_dep + n_ctrl

    dep_val = round(val_size * n_dep / total)
    dep_test = round(test_size * n_dep / total)
    ctrl_val = val_size - dep_val
    ctrl_test = test_size - dep_test

    val_ids = depressed[:dep_val] + control[:ctrl_val]
    test_ids = depressed[dep_val:dep_val + dep_test] + control[ctrl_val:ctrl_val + ctrl_test]
    train_ids = depressed[dep_val + dep_test:] + control[ctrl_val + ctrl_test:]

    return sorted(train_ids), sorted(val_ids), sorted(test_ids)


def bandpass_notch(data, fs=500, lo=0.5, hi=40.0, notch_freq=50.0):
    """Apply bandpass filter (0.5-40 Hz) and 50 Hz notch filter.

    Both filters are zero-phase (filtfilt), so they don't shift the signal
    in time. This is important because we need EEG and ECG to stay aligned.

    Works on both 1D signals (ECG) and 2D arrays (EEG: channels x time).

    Args:
        data: 1D array (T,) or 2D array (C, T)
        fs: sampling rate in Hz
        lo: low cutoff frequency in Hz
        hi: high cutoff frequency in Hz
        notch_freq: frequency to notch out in Hz (power line noise)

    Returns:
        filtered array of same shape as input
    """
    # Butterworth bandpass — order 4 is a good balance of roll-off vs ringing
    sos = signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    filtered = signal.sosfiltfilt(sos, data, axis=-1)

    # Narrow notch (Q=30) to surgically remove 50 Hz without disturbing neighbors
    b, a = signal.iirnotch(notch_freq, Q=30.0, fs=fs)
    filtered = signal.filtfilt(b, a, filtered, axis=-1)

    return filtered


def robust_scale(data, axis=None):
    """Normalize using median and IQR instead of mean and std.

    Why robust? A 1-second movement artifact can inflate std by 10x,
    crushing the entire signal to near-zero. Median/IQR are resistant
    to outliers — a few extreme values barely change them.

    Args:
        data: array to scale
        axis: None = global (for ECG), 1 = per-row (for EEG, per-channel)

    Returns:
        scaled array of same shape as input
    """
    median = np.median(data, axis=axis, keepdims=True)
    q75 = np.percentile(data, 75, axis=axis, keepdims=True)
    q25 = np.percentile(data, 25, axis=axis, keepdims=True)
    iqr = q75 - q25
    # Guard against flat channels (e.g. dead electrodes) to avoid division by zero
    iqr = np.maximum(iqr, 1e-8)
    return (data - median) / iqr


def get_subject_list(data_dir):
    """Find all subjects that have both _raw.mat (EEG) and .mat (ECG) files.

    We require both files to exist — subjects missing either are skipped.
    This avoids silent failures during training when one modality is absent.

    Args:
        data_dir: path to the WP2 data directory

    Returns:
        sorted list of subject IDs (e.g. ['P001', 'P002', ...])
    """
    files = set(os.listdir(data_dir))
    raw_ids = {f.replace("_raw.mat", "") for f in files if f.endswith("_raw.mat")}
    ecg_ids = {f.replace(".mat", "") for f in files
               if f.endswith(".mat") and "_" not in f and f.startswith("P")}
    return sorted(raw_ids & ecg_ids)


def load_subject(data_dir, subject_id):
    """Load raw EEG and ECG for one subject.

    EEG: EEGLAB format _raw.mat with 'data' field of shape (128, T).
    ECG: separate {subject}.mat with 'ECG_i' (signal) and 'R_peak' (indices).

    Args:
        data_dir: path to the WP2 data directory
        subject_id: subject identifier string, e.g. 'P010'

    Returns:
        eeg: (128, T) float64 array
        ecg: (T,) float64 array
        rpeaks: (N,) int64 array of R-peak sample indices
    """
    raw_mat = sio.loadmat(os.path.join(data_dir, f"{subject_id}_raw.mat"))
    # EEGLAB stores signal in a nested struct: EEG.data
    eeg = raw_mat["EEG"][0, 0]["data"].astype(np.float64)

    ecg_mat = sio.loadmat(os.path.join(data_dir, f"{subject_id}.mat"))
    ecg = ecg_mat["ECG_i"].flatten().astype(np.float64)
    rpeaks = ecg_mat["R_peak"].flatten().astype(np.int64)

    return eeg, ecg, rpeaks


def preprocess_subject(eeg, ecg):
    """Apply the full preprocessing pipeline to one subject's data.

    Steps applied in order:
      1. Bandpass 0.5-40 Hz + 50 Hz notch — remove drift and line noise
      2. Robust scaling — normalize amplitude without sensitivity to artifacts
      3. Hard clip at +/-10 — final safeguard against extreme outliers

    EEG is scaled per-channel (each electrode gets its own median/IQR), because
    channel amplitudes vary significantly by position and electrode contact quality.
    ECG is scaled globally (single median/IQR for the whole recording), because
    it is a single-channel signal without spatial variation.

    Args:
        eeg: (128, T) float64 array — raw EEG
        ecg: (T,) float64 array — raw ECG

    Returns:
        eeg_proc: (128, T) float32 array — preprocessed EEG
        ecg_proc: (T,) float32 array — preprocessed ECG
    """
    eeg = bandpass_notch(eeg)
    ecg = bandpass_notch(ecg)

    # axis=1 means each row (channel) gets its own scaling
    eeg = robust_scale(eeg, axis=1)
    # axis=None means the whole signal is scaled as one unit
    ecg = robust_scale(ecg, axis=None)

    eeg = np.clip(eeg, -10.0, 10.0)
    ecg = np.clip(ecg, -10.0, 10.0)

    return eeg.astype(np.float32), ecg.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Preprocess WP2 data for CardioTranslator")
    parser.add_argument("--data-dir", required=True,
                        help="Path to raw WP2 data directory containing *_raw.mat and *.mat files")
    parser.add_argument("--output-dir", default="data/processed_cardio",
                        help="Where to write preprocessed .npy files and metadata")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for train/val/test split (default: 42)")
    parser.add_argument("--split-file", default=None,
                        help="use this split json (e.g. data/split_tiered.json) instead of building one")
    parser.add_argument("--sync-table", default=None,
                        help="sync_table.json from src.data.estimate_sync: re-synchronise ECG to EEG")
    parser.add_argument("--unreliable", choices=["skip", "population", "none"], default="skip",
                        help="subjects with an unreliable offset: skip, population offset, or no shift")
    args = parser.parse_args()

    sync = None
    if args.sync_table:
        with open(args.sync_table) as f:
            sync = json.load(f)
        rel_train = [v["offset_ms"] for v in sync["subjects"].values() if v["reliable"] and v["set"] == "train"]
        pop_offset = float(np.median(rel_train))

    os.makedirs(args.output_dir, exist_ok=True)

    # Discover all usable subjects — those with both EEG and ECG files
    subjects = get_subject_list(args.data_dir)
    print(f"Found {len(subjects)} subjects")

    # Build stratified split first so we can log it alongside the preprocessed data
    split_extra = {}
    if args.split_file:
        # Reuse an existing split (e.g. data/split_tiered.json) so results stay comparable
        with open(args.split_file) as f:
            given = json.load(f)
        train_ids, val_ids, test_ids = given["train"], given["val"], given["test"]
        split_extra = {k: v for k, v in given.items() if k not in ("train", "val", "test")}
    else:
        group_labels = load_group_labels(args.data_dir)
        train_ids, val_ids, test_ids = train_val_test_split(
            subjects, group_labels, seed=args.seed
        )

    excluded = []
    if sync is not None and args.unreliable == "skip":
        excluded = sorted(s for s in subjects if not sync["subjects"][s]["reliable"])
        train_ids = [s for s in train_ids if s not in excluded]
        val_ids = [s for s in val_ids if s not in excluded]
        test_ids = [s for s in test_ids if s not in excluded]
        subjects = [s for s in subjects if s not in excluded]
    split_info = {"train": train_ids, "val": val_ids, "test": test_ids, **split_extra}
    if excluded:
        split_info["excluded_unreliable_sync"] = excluded
    split_path = os.path.join(args.output_dir, "split.json")
    with open(split_path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"Split: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")

    # Metadata log — useful for debugging and verifying preprocessing correctness
    log = {
        "subjects": {},
        "preprocessing": {
            "bandpass": "0.5-40 Hz",
            "notch": "50 Hz",
            "eeg_scaling": "per-channel robust (median/IQR)",
            "ecg_scaling": "global robust (median/IQR)",
            "clip": "[-10, 10]",
            "eeg_channels": 128,
            "sync": None if sync is None else {
                "table": args.sync_table, "drift_ms_per_min": sync["drift_ms_per_min"],
                "unreliable": args.unreliable, "population_offset_ms": pop_offset, "excluded": excluded},
        },
    }

    for sid in tqdm(subjects, desc="Preprocessing"):
        eeg, ecg, rpeaks = load_subject(args.data_dir, sid)

        # Truncate both signals to the shorter of the two, in case of off-by-one
        # mismatches at the recording boundary
        min_len = min(eeg.shape[1], ecg.shape[0])
        eeg = eeg[:, :min_len]
        ecg = ecg[:min_len]
        # Drop any R-peak annotation that falls outside the valid signal range
        rpeaks = rpeaks[rpeaks < min_len]

        sync_info = None
        if sync is not None:
            v = sync["subjects"][sid]
            if v["reliable"]:
                off, how = v["offset_ms"], "own"
            elif args.unreliable == "population":
                off, how = pop_offset, "population"
            else:
                off, how = None, "none"
            if off is not None:
                eeg, ecg, rpeaks, sync_info = resynchronise(eeg, ecg, rpeaks, off, sync["drift_ms_per_min"])
                min_len = ecg.shape[0]
            sync_info = dict(sync_info or {}, offset_ms=off, source=how)

        eeg_proc, ecg_proc = preprocess_subject(eeg, ecg)

        # Save as float32 .npy — compact and fast to load with np.load()
        np.save(os.path.join(args.output_dir, f"{sid}_eeg.npy"), eeg_proc)
        np.save(os.path.join(args.output_dir, f"{sid}_ecg.npy"), ecg_proc)
        # R-peak indices as int32 — sample counts never exceed 2^31
        np.save(os.path.join(args.output_dir, f"{sid}_rpeaks.npy"),
                rpeaks.astype(np.int32))

        log["subjects"][sid] = {
            "eeg_shape": list(eeg_proc.shape),
            "ecg_length": int(ecg_proc.shape[0]),
            "n_rpeaks": int(len(rpeaks)),
            "eeg_range": [float(eeg_proc.min()), float(eeg_proc.max())],
            "ecg_range": [float(ecg_proc.min()), float(ecg_proc.max())],
            "duration_sec": round(min_len / 500, 1),
            "sync": sync_info,
        }

    log_path = os.path.join(args.output_dir, "preprocessing_log.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)

    print(f"\nDone! Saved to {args.output_dir}")
    print(f"  Split: {split_path}")
    print(f"  Log:   {log_path}")


if __name__ == "__main__":
    main()
