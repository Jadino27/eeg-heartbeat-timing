"""
CW-5 data: 128-channel EEG + ECG per subject (dati/processed_cardio format:
{sid}_eeg.npy (C, T) float32, {sid}_ecg.npy (T,), {sid}_rpeaks.npy).

Training items: one context of `context_samples` and `n_windows` windows of
WIN samples (+-MARGIN samples of EEG for the kernel), all inside the first
`frac` of the recording, windows (with margins) never overlapping the context.

Evaluation items: context = first min(context_sec*FS, int(0.7*T)) samples;
windows at given absolute starts; margins beyond the recording are zero and
flagged invalid (the oracle kernel output is 0 there).
"""

import os

import numpy as np
from torch.utils.data import Dataset

from src.models.subject_encoder import FS, MARGIN, WIN


def load_recording(data_dir, sid, mmap=True, frac=None):
    """Load one subject recording.

    Parameters
    ----------
    data_dir : str
        Directory with ``{sid}_eeg.npy``, ``{sid}_ecg.npy``, ``{sid}_rpeaks.npy``.
    sid : str
        Subject id.
    mmap : bool
        Memory-map the EEG (only used when ``frac`` is None).
    frac : float or None
        If given, the files are memory-mapped and only the first ``int(frac*T)``
        samples of EEG and ECG are copied into RAM (the rest is never read);
        R-peaks are restricted to that range as well.

    Returns
    -------
    dict
        ``sid``, ``eeg`` (C, T or n), ``ecg`` (T or n,), ``rpeaks``, and ``T``,
        the FULL recording length (so that ``int(frac*T)`` is recomputable).
    """
    use_mmap = mmap or frac is not None
    eeg = np.load(os.path.join(data_dir, f"{sid}_eeg.npy"), mmap_mode="r" if use_mmap else None)
    ecg = np.load(os.path.join(data_dir, f"{sid}_ecg.npy"), mmap_mode="r" if frac is not None else None)
    rpeaks = np.load(os.path.join(data_dir, f"{sid}_rpeaks.npy"))
    T = min(eeg.shape[1], ecg.shape[0])
    end = T if frac is None else int(frac * T)
    if frac is not None:
        eeg = np.ascontiguousarray(eeg[:, :end], dtype=np.float32)
        ecg = np.array(ecg[:end], dtype=np.float32)
    else:
        ecg = ecg[:T]
    return {"sid": sid, "eeg": eeg, "ecg": ecg, "rpeaks": rpeaks[(rpeaks >= 0) & (rpeaks < end)], "T": T}


def selection_window_starts(T, context_samples=60 * FS, n=20):
    """Evenly spaced model-selection windows between the context and the evaluated segment.

    Windows (with their +-MARGIN EEG support) lie inside
    ``[min(context_samples, int(0.7*T)), int(0.7*T))``: after the per-subject
    context and before the last 30 % of the recording, which is reserved for
    the final evaluation.

    Parameters
    ----------
    T : int
        Recording length in samples.
    context_samples : int
        Context length used for this subject (capped at ``int(0.7*T)``).
    n : int
        Requested number of windows.

    Returns
    -------
    list of int
        Absolute window starts, ``min(n, room // (WIN + 2*MARGIN))`` of them
        (non-overlapping with margins), or ``[]`` if not even one window fits.
    """
    hi = int(0.7 * T)
    lo = min(int(context_samples), hi)
    need = WIN + 2 * MARGIN
    m = min(int(n), (hi - lo) // need)
    if m <= 0:
        return []
    w_min, w_max = lo + MARGIN, hi - WIN - MARGIN
    return [int(w) for w in np.linspace(w_min, w_max, m).round().astype(int)]


class SubjectContextDataset(Dataset):
    """Random (context, windows) items for training. Length is virtual (steps * batch)."""

    def __init__(self, data_dir, subjects, context_samples=60 * FS, n_windows=4, frac=0.7,
                 seed=None, length=10 ** 7, recordings=None):
        self.subjects = list(subjects)
        self.frac = frac
        self.context_samples = context_samples
        self.n_windows = n_windows
        self.length = length
        self.seed = seed
        self.recs = recordings or [load_recording(data_dir, s, mmap=False, frac=frac) for s in self.subjects]

    def __len__(self):
        return self.length

    def _sample_window_starts(self, rng, limit, c0, c1):
        """Window starts w with [w-MARGIN, w+WIN+MARGIN) inside [0, limit) and disjoint from [c0, c1)."""
        lo, hi = MARGIN, limit - WIN - MARGIN                    # valid range for w
        left = (lo, min(hi, c0 - WIN - MARGIN))                  # windows entirely before the context
        right = (max(lo, c1 + MARGIN), hi)                       # windows entirely after the context
        spans = [(a, b) for a, b in (left, right) if b >= a]
        sizes = np.array([b - a + 1 for a, b in spans], dtype=float)
        starts = []
        for _ in range(self.n_windows):
            a, b = spans[rng.choice(len(spans), p=sizes / sizes.sum())]
            starts.append(int(rng.randint(a, b + 1)))
        return starts

    def __getitem__(self, idx):
        rng = np.random.RandomState(None if self.seed is None else self.seed + idx)
        rec = self.recs[idx % len(self.recs)]
        limit = int(self.frac * rec["T"])
        need = WIN + 2 * MARGIN
        L = min(self.context_samples, limit - need)               # leave room for >= 1 window
        max_c0 = limit - L
        # c0 such that a whole window (with margins) fits after (c0 <= max_c0 - need)
        # or before (c0 >= need) the context; otherwise no window could be placed
        ranges = [(a, b) for a, b in ((0, max_c0 - need), (need, max_c0)) if b >= a]
        a, b = ranges[rng.randint(len(ranges))]
        c0 = int(rng.randint(a, b + 1))
        c1 = c0 + L
        starts = self._sample_window_starts(rng, limit, c0, c1)
        eeg, ecg = rec["eeg"], rec["ecg"]
        return {
            "ctx": np.asarray(eeg[:, c0:c1], dtype=np.float32),
            "win": np.stack([np.asarray(eeg[:, w - MARGIN:w + WIN + MARGIN], dtype=np.float32) for w in starts]),
            "ecg": np.stack([np.asarray(ecg[w:w + WIN], dtype=np.float32) for w in starts]),
            "ctx_start": c0,
            "win_starts": np.array(starts),
        }


def build_eval_item(rec, starts_abs, context_sec=60):
    """Deterministic evaluation item for one subject.

    Context: first min(context_sec*FS, int(0.7*T)) samples (never inside the evaluated last 30 %).
    Windows: absolute starts; EEG margins outside [0, T) are zero and the
    corresponding output samples are flagged invalid, matching the oracle's
    zero kernel output where the kernel has no full support.
    """
    T = rec["T"]
    L = min(int(context_sec * FS), int(0.7 * T))
    eeg, ecg = rec["eeg"], rec["ecg"]
    C = eeg.shape[0]
    wins, valids, ecgs = [], [], []
    for w in starts_abs:
        a, b = w - MARGIN, w + WIN + MARGIN
        buf = np.zeros((C, b - a), dtype=np.float32)
        lo, hi = max(a, 0), min(b, T)
        buf[:, lo - a:hi - a] = eeg[:, lo:hi]
        t = np.arange(w, w + WIN)
        valid = (t >= MARGIN) & (t <= T - MARGIN - 1)
        wins.append(buf); valids.append(valid)
        ecgs.append(np.asarray(ecg[w:w + WIN], dtype=np.float32))
    return {"ctx": np.asarray(eeg[:, :L], dtype=np.float32), "win": np.stack(wins),
            "valid": np.stack(valids), "ecg": np.stack(ecgs), "starts": np.asarray(starts_abs)}
