"""
CW-7 training windows: random 5-s windows (+-MARGIN samples of EEG) from the FIRST 70 % of each
training subject's recording (processed_cardio_sync format), subjects sampled uniformly.
Item i is deterministic given (seed, i). Windows with non-finite data or flat ECG (std < 1e-6)
are redrawn (start only); if none is found a RuntimeError is raised.
Each item also carries the window's interior-beat table (``peak_loss.beat_table``) for the
R-peak localisation loss.
"""

import numpy as np
from torch.utils.data import Dataset

from src.data.subject_context_dataset import load_recording
from src.models.mixture_decoder import MARGIN
from src.models.subject_encoder import MARGIN as _ENC_MARGIN, WIN
from src.training.peak_loss import beat_table

assert MARGIN == _ENC_MARGIN, "MARGIN mismatch between mixture_decoder and subject_encoder"


class DecoderWindowDataset(Dataset):
    """Random training windows.

    The dataset has a virtual length: every index is drawn independently (subject uniform,
    start uniform) from a generator seeded by ``(seed, index)``, so the same index always
    returns the same window, also across DataLoader workers. The first ``frac`` of each
    recording is held in RAM (about 70 MB per subject at frac=0.7).

    Parameters
    ----------
    data_dir : str
        Directory with ``{sid}_eeg.npy``, ``{sid}_ecg.npy``, ``{sid}_rpeaks.npy``.
    subjects : list of str
        Training subject ids.
    n_items : int
        Dataset length (steps x batch size).
    seed : int
        Base seed of the per-item generators.
    frac : float
        Only the first `frac` of each recording is used.
    """

    def __init__(self, data_dir, subjects, n_items, seed=0, frac=0.7):
        self.subjects = list(subjects)
        self.recs = [load_recording(data_dir, s, frac=frac) for s in self.subjects]
        for s, rec in zip(self.subjects, self.recs):
            n = rec["ecg"].shape[0]
            if n < WIN + 2 * MARGIN:
                raise ValueError(f"subject {s}: usable length {n} < {WIN + 2 * MARGIN} samples")
        self.n_items, self.seed = int(n_items), int(seed)

    def __len__(self):
        return self.n_items

    def __getitem__(self, i):
        """Return one window.

        Parameters
        ----------
        i : int
            Item index.

        Returns
        -------
        x : numpy.ndarray
            EEG, shape (C, WIN + 2*MARGIN), float32, C-contiguous copy.
        y : numpy.ndarray
            ECG, shape (WIN,), float32 copy.
        start : int
            Sample index of the window start within the recording.
        sid : str
            Subject id.
        beats : numpy.ndarray
            Interior beats of the window, shape (JMAX, 3) int64, rows (lo, hi, r) relative to the
            window start, padded with -1.
        """
        rng = np.random.default_rng((self.seed, int(i)))
        k = int(rng.integers(len(self.recs)))
        rec, sid = self.recs[k], self.subjects[k]
        end = rec["ecg"].shape[0]
        for _ in range(20):
            start = int(rng.integers(MARGIN, end - WIN - MARGIN + 1))
            y = np.array(rec["ecg"][start:start + WIN], dtype=np.float32, copy=True)
            x = np.array(rec["eeg"][:, start - MARGIN:start + WIN + MARGIN], dtype=np.float32, copy=True)
            if np.isfinite(y).all() and y.std() >= 1e-6 and np.isfinite(x).all():
                break
        else:
            raise RuntimeError(f"no valid window for item {i} (subject {sid})")
        rp = rec["rpeaks"]
        rp = rp[(rp >= start) & (rp < start + WIN)] - start
        return x, y, start, sid, beat_table(rp)
