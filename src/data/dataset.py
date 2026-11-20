"""
CardioTranslator dataset with random windowing and InfoNCE batch sampler.

Instead of pre-cutting recordings into fixed-stride windows (which causes
memorization and correlated negatives for InfoNCE), we load full recordings
into RAM and sample random 5-second windows on-the-fly. This means:

  1. Every epoch sees different windows -- infinite augmentation for free.
  2. No overlapping windows that create near-identical negatives for InfoNCE.
  3. No stride parameter to tune or worry about.

The tradeoff is ~10 GB RAM for 93 subjects x 128 channels x ~210K samples,
which is acceptable on a machine with 32+ GB.

InfoNCEBatchSampler ensures that each batch contains exactly one window per
unique subject. This prevents false negatives in InfoNCE: if two windows from
the same subject appeared in a batch, InfoNCE would push them apart (treating
them as negatives), even though they share the same cardiac signature.
"""

import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, DataLoader, RandomSampler


WINDOW_SAMPLES = 2500  # 5 seconds at 500 Hz


class CardioDataset(Dataset):
    """Dataset that loads full EEG/ECG recordings and returns random windows.

    Each subject's data lives in three files in data_dir:
      {sid}_eeg.npy  -- shape (128, T), float32
      {sid}_ecg.npy  -- shape (T,), float32
      {sid}_rpeaks.npy -- shape (N,), int64 (0-indexed sample indices)

    The subject list for each split comes from split.json in data_dir.

    Args:
        data_dir: directory containing .npy files and split.json
        split: one of "train", "val", "test"
        load_eeg: if False, only loads ECG data (for Phase 0 which
            doesn't need EEG at all -- saves ~9 GB of RAM)
    """

    def __init__(self, data_dir: str, split: str, load_eeg: bool = True,
                 return_beat_count: bool = False) -> None:
        super().__init__()
        self.load_eeg = load_eeg
        self.return_beat_count = return_beat_count

        # Read subject list for this split
        split_path = os.path.join(data_dir, "split.json")
        with open(split_path, "r") as f:
            splits = json.load(f)
        self.subjects = splits[split]  # e.g. ["P001", "P003", ...]

        # Load all recordings into RAM.
        # Each element is a dict with "ecg" (and optionally "eeg") as numpy arrays.
        # R-peaks are loaded separately since they're only needed for evaluation.
        self.recordings = []
        self.rpeaks = []

        for sid in self.subjects:
            rec = {}

            # ECG: (T,) float32 -- will be unsqueezed to (1, T) at __getitem__
            ecg_path = os.path.join(data_dir, f"{sid}_ecg.npy")
            rec["ecg"] = np.load(ecg_path, mmap_mode=None)  # fully into RAM

            # EEG: (128, T) float32 -- only if needed
            if load_eeg:
                eeg_path = os.path.join(data_dir, f"{sid}_eeg.npy")
                rec["eeg"] = np.load(eeg_path, mmap_mode=None)

            # Recording length (in samples) -- used to pick random windows
            rec["length"] = rec["ecg"].shape[0]

            self.recordings.append(rec)

            # R-peaks: (N,) int64 -- for evaluation, not returned by __getitem__
            rpeaks_path = os.path.join(data_dir, f"{sid}_rpeaks.npy")
            self.rpeaks.append(np.load(rpeaks_path, mmap_mode=None))

    def __len__(self) -> int:
        """Returns the number of subjects in this split.

        Note: this is NOT the number of windows. Each call to __getitem__
        samples a fresh random window from the given subject's recording.
        The DataLoader/Sampler controls how many windows are drawn per epoch.
        """
        return len(self.subjects)

    def __getitem__(self, subject_idx: int) -> tuple:
        """Sample a random 5-second window from the given subject.

        Args:
            subject_idx: index into self.subjects (0 to len-1)

        Returns:
            If return_beat_count=True: (eeg, beat_count, subject_idx)
                eeg: (128, 2500) float32 tensor
                beat_count: float scalar (number of R-peaks in window)
                subject_idx: int
            If load_eeg=True:  (eeg, ecg, subject_idx)
                eeg: (128, 2500) float32 tensor
                ecg: (1, 2500) float32 tensor
                subject_idx: int (for InfoNCE -- identifies the subject)
            If load_eeg=False: (ecg, subject_idx)
                ecg: (1, 2500) float32 tensor
                subject_idx: int
        """
        rec = self.recordings[subject_idx]

        # Pick a random start position for the 5-second window.
        # np.random.randint is called per-worker, and PyTorch seeds each
        # DataLoader worker differently, so windows are truly random.
        max_start = rec["length"] - WINDOW_SAMPLES
        start = np.random.randint(0, max_start + 1)
        end = start + WINDOW_SAMPLES

        # Beat count mode: return EEG + number of R-peaks in window
        if self.return_beat_count:
            eeg = torch.from_numpy(rec["eeg"][:, start:end].copy())  # (128, 2500)
            rpeaks = self.rpeaks[subject_idx]
            n_beats = float(np.sum((rpeaks >= start) & (rpeaks < end)))
            return eeg, n_beats, subject_idx

        # ECG: slice and add channel dimension for Conv1d
        # .copy() is critical: numpy slices can have non-contiguous memory
        # or negative strides, which torch.from_numpy cannot handle.
        ecg = torch.from_numpy(rec["ecg"][start:end].copy()).unsqueeze(0)  # (1, 2500)

        if self.load_eeg:
            eeg = torch.from_numpy(rec["eeg"][:, start:end].copy())  # (128, 2500)
            return eeg, ecg, subject_idx
        else:
            return ecg, subject_idx

    def get_rpeaks_in_window(self, subject_idx: int, start: int) -> np.ndarray:
        """Get R-peak indices that fall within a specific window.

        Useful for evaluation: given a window's start position, returns
        the R-peak sample indices relative to the window start (0-indexed).

        Args:
            subject_idx: which subject
            start: window start in absolute sample index

        Returns:
            Array of R-peak positions relative to window start.
        """
        end = start + WINDOW_SAMPLES
        rpeaks_abs = self.rpeaks[subject_idx]
        # Select R-peaks within this window
        mask = (rpeaks_abs >= start) & (rpeaks_abs < end)
        return rpeaks_abs[mask] - start  # convert to window-relative


class InfoNCEBatchSampler(Sampler):
    """Batch sampler that ensures each batch has exactly one window per subject.

    Why this matters for InfoNCE:
      InfoNCE treats all other samples in the batch as negatives. If two
      windows from the same subject end up in the same batch, they become
      false negatives -- the loss pushes apart representations that SHOULD
      be similar (same person's cardiac pattern). This corrupts training.

    How it works:
      Each batch picks batch_size unique subjects (without replacement)
      from the pool of n_subjects. The DataLoader then calls
      dataset[subject_idx] for each, getting one random window per subject.

    Since we sample subjects (not windows), batch_size must be <= n_subjects.
    With 65 training subjects and batch_size=64, we use nearly all subjects
    per batch -- maximum diversity for contrastive learning.

    Args:
        n_subjects: total number of subjects in the dataset
        batch_size: how many unique subjects per batch
        batches_per_epoch: how many batches constitute one "epoch"
    """

    def __init__(self, n_subjects: int, batch_size: int,
                 batches_per_epoch: int) -> None:
        assert batch_size <= n_subjects, (
            f"batch_size ({batch_size}) must be <= n_subjects ({n_subjects}). "
            f"Each batch needs unique subjects for InfoNCE."
        )
        self.n_subjects = n_subjects
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch

    def __iter__(self):
        """Yield batches_per_epoch batches, each with batch_size unique subjects."""
        for _ in range(self.batches_per_epoch):
            # Sample batch_size unique subjects without replacement.
            # np.random.choice is fine here -- called in the main process,
            # not in workers, so no seed collision issues.
            batch = np.random.choice(
                self.n_subjects, size=self.batch_size, replace=False
            ).tolist()
            yield batch

    def __len__(self) -> int:
        return self.batches_per_epoch


def make_phase0_loader(data_dir: str, split: str, batch_size: int,
                       num_workers: int = 4,
                       batches_per_epoch: int = 450) -> DataLoader:
    """Create a DataLoader for Phase 0 (ECG autoencoder pre-training).

    Phase 0 only needs ECG data -- no EEG is loaded, saving ~9 GB RAM.
    Uses RandomSampler with replacement to draw batches_per_epoch * batch_size
    samples per epoch (each sample = one random window from a random subject).

    Args:
        data_dir: directory with .npy files and split.json
        split: "train", "val", or "test"
        batch_size: number of windows per batch
        num_workers: DataLoader workers (0 for debugging)
        batches_per_epoch: controls epoch length
    """
    dataset = CardioDataset(data_dir, split, load_eeg=False)

    # RandomSampler with replacement: draw from subjects uniformly at random.
    # num_samples controls epoch length -- without it, one epoch = n_subjects
    # (way too short). With it, one epoch = batches_per_epoch * batch_size draws.
    sampler = RandomSampler(
        dataset, replacement=True,
        num_samples=batches_per_epoch * batch_size
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,                                  # faster GPU transfer
        persistent_workers=True if num_workers > 0 else False,  # keep workers alive between epochs
        drop_last=True,                                   # consistent batch size for training
    )


def make_phase1_loader(data_dir: str, split: str, batch_size: int,
                       num_workers: int = 4,
                       batches_per_epoch: int = 450) -> DataLoader:
    """Create a DataLoader for Phase 1 (EEG encoder alignment training).

    Phase 1 needs both EEG and ECG. For training, uses InfoNCEBatchSampler
    to ensure one window per unique subject per batch (prevents false negatives).
    For val/test, uses RandomSampler (no contrastive loss at eval time).

    Args:
        data_dir: directory with .npy files and split.json
        split: "train", "val", or "test"
        batch_size: number of windows per batch (must be <= n_subjects for train)
        num_workers: DataLoader workers (0 for debugging)
        batches_per_epoch: controls epoch length
    """
    dataset = CardioDataset(data_dir, split, load_eeg=True)

    if split == "train":
        # InfoNCEBatchSampler: each batch has batch_size UNIQUE subjects.
        # batch_sampler replaces both sampler and batch_size in DataLoader.
        batch_sampler = InfoNCEBatchSampler(
            n_subjects=len(dataset),
            batch_size=batch_size,
            batches_per_epoch=batches_per_epoch,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
        )
    else:
        # Val/test: no contrastive loss, so no need for unique-subject batches.
        # Just sample random windows for evaluation.
        sampler = RandomSampler(
            dataset, replacement=True,
            num_samples=batches_per_epoch * batch_size,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
            drop_last=True,
        )


def make_beatcount_loader(data_dir: str, split: str, batch_size: int,
                          num_workers: int = 4,
                          batches_per_epoch: int = 450) -> DataLoader:
    """Create a DataLoader for Beat Counting diagnostic experiment.

    Returns (eeg, beat_count, subject_idx) per sample. Uses
    InfoNCEBatchSampler for training (unique subjects per batch, needed
    for GRL subject classifier) and RandomSampler for val/test.

    Args:
        data_dir: directory with .npy files and split.json
        split: "train", "val", or "test"
        batch_size: number of windows per batch
        num_workers: DataLoader workers (0 for debugging)
        batches_per_epoch: controls epoch length
    """
    dataset = CardioDataset(data_dir, split, load_eeg=True,
                            return_beat_count=True)

    if split == "train":
        batch_sampler = InfoNCEBatchSampler(
            n_subjects=len(dataset),
            batch_size=batch_size,
            batches_per_epoch=batches_per_epoch,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
        )
    else:
        sampler = RandomSampler(
            dataset, replacement=True,
            num_samples=batches_per_epoch * batch_size,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
            drop_last=True,
        )


class TemporalCardioDataset(Dataset):
    """Dataset that samples triples (anchor, positive, hard_neg) for TCL.

    For each subject, samples three constrained windows:
      - Anchor:   random position t
      - Positive: adjacent at t+5s (shares cardiac phase continuity)
      - Hard neg: distant at t+60s (same subject, different cardiac phase)

    Asymmetric channel dropout (training only): each window gets an independent
    random channel mask. This prevents the model from matching windows using
    static per-channel patterns — it must learn distributed features (like BCG).

    Args:
        data_dir: directory with .npy files and split.json
        split: "train", "val", or "test"
        channel_drop_prob: probability of zeroing each channel (0.3 default)
        neg_distance_sec: distance in seconds for hard negative (60 default)
    """

    def __init__(self, data_dir, split, channel_drop_prob=0.3,
                 neg_distance_sec=60):
        super().__init__()
        self.is_train = (split == "train")
        self.channel_drop_prob = channel_drop_prob
        self.neg_offset = neg_distance_sec * 500  # convert seconds to samples
        self.triple_span = self.neg_offset + WINDOW_SAMPLES  # total span needed

        # Read subject list
        split_path = os.path.join(data_dir, "split.json")
        with open(split_path, "r") as f:
            splits = json.load(f)
        self.subjects = splits[split]

        # Load all recordings into RAM
        self.recordings = []
        self.rpeaks = []

        for sid in self.subjects:
            eeg = np.load(os.path.join(data_dir, f"{sid}_eeg.npy"))
            ecg = np.load(os.path.join(data_dir, f"{sid}_ecg.npy"))
            rpeaks = np.load(os.path.join(data_dir, f"{sid}_rpeaks.npy"))
            length = eeg.shape[1]  # (128, T)

            self.recordings.append({"eeg": eeg, "ecg": ecg, "length": length})
            self.rpeaks.append(rpeaks)

    def __len__(self):
        return len(self.subjects)

    def _count_rpeaks(self, subject_idx, start, end):
        """Count R-peaks in a window [start, end)."""
        rpeaks = self.rpeaks[subject_idx]
        return float(np.sum((rpeaks >= start) & (rpeaks < end)))

    def __getitem__(self, subject_idx):
        """Sample a triple of constrained windows from one subject.

        Returns:
            anchor:      (128, 2500) float32 -- EEG anchor window
            positive:    (128, 2500) float32 -- EEG positive window (adjacent)
            hard_neg:    (128, 2500) float32 -- EEG hard negative (distant)
            ecg_anchor:  (1, 2500)   float32 -- ECG segment matching anchor
            beats_a:     float -- R-peak count in anchor window
            beats_b:     float -- R-peak count in positive window
            beats_n:     float -- R-peak count in hard_neg window
            subject_idx: int
        """
        rec = self.recordings[subject_idx]

        # Random anchor position: must fit the full triple span
        max_start = rec["length"] - self.triple_span
        t = np.random.randint(0, max_start + 1)

        # Extract three windows
        t_a_end = t + WINDOW_SAMPLES
        t_b_start = t_a_end
        t_b_end = t_b_start + WINDOW_SAMPLES
        t_n_start = t + self.neg_offset
        t_n_end = t_n_start + WINDOW_SAMPLES

        anchor = rec["eeg"][:, t:t_a_end]
        positive = rec["eeg"][:, t_b_start:t_b_end]
        hard_neg = rec["eeg"][:, t_n_start:t_n_end]

        # Extract ECG anchor (same time segment as EEG anchor)
        ecg_anchor = rec["ecg"][t:t_a_end]  # (2500,)

        # Beat counts
        beats_a = self._count_rpeaks(subject_idx, t, t_a_end)
        beats_b = self._count_rpeaks(subject_idx, t_b_start, t_b_end)
        beats_n = self._count_rpeaks(subject_idx, t_n_start, t_n_end)

        # Convert to tensors
        anchor = torch.from_numpy(anchor.copy())
        positive = torch.from_numpy(positive.copy())
        hard_neg = torch.from_numpy(hard_neg.copy())
        ecg_anchor = torch.from_numpy(ecg_anchor.copy()).unsqueeze(0)  # (1, 2500)

        # Asymmetric channel dropout (training only)
        if self.is_train and self.channel_drop_prob > 0:
            p = self.channel_drop_prob
            mask_a = (torch.rand(128, 1) > p).float()
            mask_b = (torch.rand(128, 1) > p).float()
            mask_n = (torch.rand(128, 1) > p).float()
            anchor = anchor * mask_a
            positive = positive * mask_b
            hard_neg = hard_neg * mask_n

        return (anchor, positive, hard_neg,
                ecg_anchor,
                beats_a, beats_b, beats_n,
                subject_idx)


class TCLBatchSampler(Sampler):
    """Batch sampler ensuring unique subjects per batch for TCL.

    Same logic as InfoNCEBatchSampler but named for clarity.
    Each batch picks batch_size unique subjects without replacement.

    Args:
        n_subjects: total subjects in dataset
        batch_size: subjects per batch (32)
        batches_per_epoch: number of batches per epoch (450)
    """

    def __init__(self, n_subjects, batch_size=32, batches_per_epoch=450):
        assert batch_size <= n_subjects, (
            f"batch_size ({batch_size}) must be <= n_subjects ({n_subjects})"
        )
        self.n_subjects = n_subjects
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch

    def __iter__(self):
        for _ in range(self.batches_per_epoch):
            yield np.random.choice(
                self.n_subjects, size=self.batch_size, replace=False
            ).tolist()

    def __len__(self):
        return self.batches_per_epoch


def make_tcl_loader(data_dir, split, batch_size=32, num_workers=4,
                    batches_per_epoch=450, channel_drop_prob=0.3,
                    neg_distance_sec=60):
    """Create a DataLoader for TemporalCardioNet TCL training.

    Args:
        data_dir: directory with .npy files and split.json
        split: "train", "val", or "test"
        batch_size: subjects per batch (32 for train, smaller for val)
        num_workers: DataLoader workers
        batches_per_epoch: batches per epoch
        channel_drop_prob: channel dropout probability (0 for val/test)
        neg_distance_sec: hard negative distance in seconds
    """
    # No channel dropout for val/test
    drop_prob = channel_drop_prob if split == "train" else 0.0

    dataset = TemporalCardioDataset(
        data_dir, split,
        channel_drop_prob=drop_prob,
        neg_distance_sec=neg_distance_sec,
    )

    if split == "train":
        batch_sampler = TCLBatchSampler(
            n_subjects=len(dataset),
            batch_size=batch_size,
            batches_per_epoch=batches_per_epoch,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
        )
    else:
        sampler = RandomSampler(
            dataset, replacement=True,
            num_samples=batches_per_epoch * batch_size,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
            drop_last=True,
        )


if __name__ == "__main__":
    """Verify dataset and dataloaders with real data (or fail gracefully)."""
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/processed_cardio"

    print(f"Data directory: {data_dir}")
    print()

    # --- Phase 0 loader (ECG only) ---
    print("=== Phase 0 Loader (ECG only) ===")
    try:
        loader_p0 = make_phase0_loader(data_dir, "train", batch_size=8,
                                       num_workers=0, batches_per_epoch=3)
        for batch in loader_p0:
            ecg, subj_idx = batch
            print(f"  ECG shape:     {ecg.shape}   dtype: {ecg.dtype}")
            print(f"  Subject IDs:   {subj_idx.tolist()}")
            assert ecg.shape[1:] == (1, WINDOW_SAMPLES), f"Bad ECG shape: {ecg.shape}"
            break
        print("  Phase 0 OK!")
    except FileNotFoundError as e:
        print(f"  Skipped (data not found): {e}")
    print()

    # --- Phase 1 loader (EEG + ECG, InfoNCE sampler) ---
    print("=== Phase 1 Loader (EEG + ECG, InfoNCE) ===")
    try:
        loader_p1 = make_phase1_loader(data_dir, "train", batch_size=8,
                                       num_workers=0, batches_per_epoch=3)
        for batch in loader_p1:
            eeg, ecg, subj_idx = batch
            print(f"  EEG shape:     {eeg.shape}   dtype: {eeg.dtype}")
            print(f"  ECG shape:     {ecg.shape}   dtype: {ecg.dtype}")
            print(f"  Subject IDs:   {subj_idx.tolist()}")

            # Verify shapes
            assert eeg.shape[1:] == (128, WINDOW_SAMPLES), f"Bad EEG shape: {eeg.shape}"
            assert ecg.shape[1:] == (1, WINDOW_SAMPLES), f"Bad ECG shape: {ecg.shape}"

            # Verify all subjects in batch are unique (InfoNCE requirement)
            ids = subj_idx.tolist()
            assert len(ids) == len(set(ids)), (
                f"Duplicate subjects in batch! IDs: {ids}. "
                f"InfoNCEBatchSampler should prevent this."
            )
            print(f"  All {len(ids)} subjects unique in batch -- InfoNCE safe!")
            break
        print("  Phase 1 OK!")
    except FileNotFoundError as e:
        print(f"  Skipped (data not found): {e}")
    print()

    # --- TCL Loader ---
    print("=== TCL Loader (TemporalCardioNet) ===")
    try:
        loader_tcl = make_tcl_loader(data_dir, "train", batch_size=8,
                                      num_workers=0, batches_per_epoch=3,
                                      channel_drop_prob=0.3)
        for batch in loader_tcl:
            anchor, positive, hard_neg, ecg_anchor, beats_a, beats_b, beats_n, subj_idx = batch
            print(f"  Anchor shape:   {anchor.shape}   dtype: {anchor.dtype}")
            print(f"  Positive shape: {positive.shape}")
            print(f"  Hard neg shape: {hard_neg.shape}")
            print(f"  ECG anchor:     {ecg_anchor.shape}")
            print(f"  Beats (A): {beats_a.tolist()}")
            print(f"  Beats (B): {beats_b.tolist()}")
            print(f"  Beats (N): {beats_n.tolist()}")
            print(f"  Subject IDs: {subj_idx.tolist()}")

            assert anchor.shape == (8, 128, WINDOW_SAMPLES), f"Bad anchor: {anchor.shape}"
            assert positive.shape == anchor.shape
            assert hard_neg.shape == anchor.shape
            assert beats_a.shape == (8,)

            # Verify all subjects are unique
            ids = subj_idx.tolist()
            assert len(ids) == len(set(ids)), f"Duplicate subjects: {ids}"
            print(f"  All {len(ids)} subjects unique -- TCL safe!")

            # Verify channel dropout is active (some channels should be zero)
            zero_channels_a = (anchor.abs().sum(dim=2) == 0).sum().item()
            zero_channels_b = (positive.abs().sum(dim=2) == 0).sum().item()
            print(f"  Zero channels in anchor batch: {zero_channels_a}")
            print(f"  Zero channels in positive batch: {zero_channels_b}")
            assert zero_channels_a > 0, "Channel dropout should zero some channels"

            # Verify asymmetric: masks should differ between anchor and positive
            zero_a = (anchor[0].abs().sum(dim=1) == 0)
            zero_b = (positive[0].abs().sum(dim=1) == 0)
            assert not torch.equal(zero_a, zero_b), "Masks should be independent"
            print("  Asymmetric channel dropout verified!")
            break
        print("  TCL Loader OK!")
    except FileNotFoundError as e:
        print(f"  Skipped (data not found): {e}")
    print()

    print("Dataset module verification complete.")


# ---------------------------------------------------------------------------
# CardioDetect: R-peak detection dataset
# ---------------------------------------------------------------------------

class CardioDetectDataset(Dataset):
    """Dataset for R-peak detection: returns EEG windows + Gaussian heatmap targets.

    Each __getitem__ samples a random 5s window from the given subject,
    computes the Gaussian heatmap from R-peak annotations, and optionally
    applies data augmentation.

    Args:
        data_dir: path to processed_cardio directory
        split: 'train', 'val', or 'test'
        sigma: Gaussian heatmap standard deviation in samples (default 10 = 20ms)
        augment: whether to apply data augmentation (default False)
        amp_scale: amplitude scaling range as (low, high) tuple (default (0.8, 1.2))
        jitter_samples: max temporal jitter in samples (default 2)
        channel_drop_p: probability of dropping each channel (default 0.15)
    """

    def __init__(self, data_dir, split, sigma=10, augment=False,
                 amp_scale=(0.8, 1.2), jitter_samples=2, channel_drop_p=0.15):
        super().__init__()
        self.sigma = sigma
        self.augment = augment
        self.amp_scale = amp_scale
        self.jitter_samples = jitter_samples
        self.channel_drop_p = channel_drop_p

        import json
        split_path = os.path.join(data_dir, "split.json")
        with open(split_path) as f:
            splits = json.load(f)
        subjects = splits[split]

        self.eeg_data = []
        self.rpeaks = []
        self.max_starts = []

        for sid in subjects:
            eeg = np.load(os.path.join(data_dir, f"{sid}_eeg.npy"))
            rpk = np.load(os.path.join(data_dir, f"{sid}_rpeaks.npy"))
            self.eeg_data.append(eeg)
            self.rpeaks.append(rpk)
            self.max_starts.append(eeg.shape[1] - WINDOW_SAMPLES)

    def __len__(self):
        return len(self.eeg_data)

    def _make_heatmap(self, rpeaks_local, length):
        """Gaussian heatmap from R-peak sample indices."""
        heatmap = np.zeros(length, dtype=np.float32)
        positions = np.arange(length, dtype=np.float32)
        for rp in rpeaks_local:
            heatmap += np.exp(-0.5 * ((positions - rp) / self.sigma) ** 2)
        np.clip(heatmap, 0.0, 1.0, out=heatmap)
        return heatmap

    def __getitem__(self, subject_idx):
        """Sample a random window from this subject.

        Returns:
            eeg: (128, 2500) float32 tensor
            heatmap: (1, 2500) float32 tensor
            subject_idx: int
        """
        eeg_full = self.eeg_data[subject_idx]
        rpeaks_full = self.rpeaks[subject_idx]

        start = np.random.randint(0, self.max_starts[subject_idx] + 1)
        end = start + WINDOW_SAMPLES

        eeg = eeg_full[:, start:end].copy()

        mask = (rpeaks_full >= start) & (rpeaks_full < end)
        local_peaks = rpeaks_full[mask] - start
        heatmap = self._make_heatmap(local_peaks, WINDOW_SAMPLES)

        eeg = torch.from_numpy(eeg)
        heatmap = torch.from_numpy(heatmap).unsqueeze(0)

        if self.augment:
            eeg = self._augment(eeg)

        return eeg, heatmap, subject_idx

    def _augment(self, eeg):
        """Apply amplitude scaling, temporal jitter, channel dropout."""
        C, T = eeg.shape

        if self.amp_scale is not None:
            low, high = self.amp_scale
            scales = torch.empty(C, 1).uniform_(low, high)
            eeg = eeg * scales

        if self.jitter_samples > 0:
            for ch in range(C):
                shift = torch.randint(-self.jitter_samples,
                                      self.jitter_samples + 1, (1,)).item()
                if shift != 0:
                    eeg[ch] = torch.roll(eeg[ch], shift)

        if self.channel_drop_p > 0:
            drop_mask = torch.bernoulli(
                torch.full((C, 1), 1.0 - self.channel_drop_p)
            )
            eeg = eeg * drop_mask

        return eeg


def make_cardiodetect_loader(data_dir, split, batch_size=64, num_workers=4,
                              batches_per_epoch=450, sigma=10, augment=None,
                              amp_scale=(0.8, 1.2), jitter_samples=2,
                              channel_drop_p=0.15):
    """Create DataLoader for CardioDetect training.

    Args:
        data_dir: path to processed_cardio
        split: 'train', 'val', or 'test'
        batch_size: subjects per batch
        num_workers: dataloader workers
        batches_per_epoch: number of batches per epoch
        sigma: Gaussian heatmap sigma
        augment: whether to augment (default: True for train, False otherwise)
        amp_scale: amplitude scaling range
        jitter_samples: temporal jitter range
        channel_drop_p: channel dropout probability

    Returns:
        DataLoader yielding (eeg, heatmap, subject_idx) batches
    """
    if augment is None:
        augment = (split == "train")

    dataset = CardioDetectDataset(
        data_dir, split, sigma=sigma, augment=augment,
        amp_scale=amp_scale if augment else None,
        jitter_samples=jitter_samples if augment else 0,
        channel_drop_p=channel_drop_p if augment else 0.0,
    )

    if split == "train":
        sampler = InfoNCEBatchSampler(
            n_subjects=len(dataset), batch_size=batch_size,
            batches_per_epoch=batches_per_epoch,
        )
        return DataLoader(dataset, batch_sampler=sampler,
                          num_workers=num_workers, pin_memory=True)
    else:
        sampler = InfoNCEBatchSampler(
            n_subjects=len(dataset), batch_size=min(batch_size, len(dataset)),
            batches_per_epoch=100,
        )
        return DataLoader(dataset, batch_sampler=sampler,
                          num_workers=num_workers, pin_memory=True)
