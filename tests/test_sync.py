import numpy as np

from src.data.sync import FS, resynchronise


def _spikes(T, positions, width=3):
    x = np.zeros(T)
    for p in positions:
        x[max(p - width, 0):p + width + 1] = 1.0
    return x


def test_constant_offset_moves_ecg_onto_eeg_events():
    """EEG field 200 ms before the ECG R (offset -200 ms): after re-sync they coincide."""
    T = 20 * FS
    r_ecg = np.arange(2 * FS, 18 * FS, 400)
    r_eeg = r_ecg - 100                                   # -200 ms
    eeg = _spikes(T, r_eeg)[None, :]
    ecg = _spikes(T, r_ecg)
    eeg_c, ecg_c, r_c, info = resynchronise(eeg, ecg, r_ecg, -200.0, 0.0)
    assert info["start"] == 0 and info["T_out"] == T - 100      # tail without ECG is cropped
    assert np.array_equal(r_c, r_eeg)                            # R now on the EEG events
    for r in r_c:
        assert ecg_c[r] == 1.0 and eeg_c[0, r] == 1.0           # ECG peak and EEG field coincide
    assert np.allclose(ecg_c, ecg[100:])                         # values unchanged, only shifted


def test_positive_offset_crops_head():
    T = 10 * FS
    r = np.array([2000, 3000])
    eeg = np.zeros((1, T))
    ecg = _spikes(T, r)
    eeg_c, ecg_c, r_c, info = resynchronise(eeg, ecg, r, 100.0, 0.0)  # +50 samples
    assert info["start"] == 50
    assert np.array_equal(r_c, r + 50 - 50)
    assert eeg_c.shape[1] == ecg_c.shape[0] == info["T_out"]


def test_drift_is_applied_over_time():
    """-1.64 ms/min drift: an R at 6 min moves ~9.8 ms (5 samples) more than one at 0."""
    T = 7 * 60 * FS
    r = np.array([10, 6 * 60 * FS])
    ecg = _spikes(T, r)
    _, _, r_c, info = resynchronise(np.zeros((1, T)), ecg, r, 0.0, -1.64)
    assert r_c[0] == 10
    assert r_c[1] == 6 * 60 * FS - 5
    assert abs(info["lat_end_ms"] - (-1.64 * (T - 1) / FS / 60)) < 1e-6
