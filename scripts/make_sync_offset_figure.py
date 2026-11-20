"""Explanatory figure (Italian) of the EEG-ECG synchronisation offset in WP2.

Panels:
  A  aligned subject (P047): R-locked average of ECG and of the 10-40 Hz EEG
     (all channels + global field power) -> the QRS appears in the EEG at R.
  B  misaligned subject (P052): same, the QRS appears ~230 ms before R.
  C  offset across the subjects with a reliable measure (sync_drift.json).
  D  offset over time in a few subjects: constant + small common drift.

Usage (cluster, from progetti/; needs ../dati/WP2 and eda_output/cw6_sync_all/sync_drift.json):
    python3 scripts/make_sync_offset_figure.py
"""

import json
import os
import sys

import numpy as np
import scipy.signal as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.preprocess import load_subject, preprocess_subject  # noqa: E402

FS = 500
HALF = int(0.45 * FS)
C_ECG, C_EEG, C_GFP, C_R, C_OFF = "#000000", "#0072B2", "#D55E00", "#999999", "#CC79A7"


def r_locked(sid, data_dir="../dati/WP2"):
    eeg, ecg, rp = load_subject(data_dir, sid)
    T = min(eeg.shape[1], ecg.shape[0])
    eeg, ecg = preprocess_subject(eeg[:, :T], ecg[:T])
    end = int(0.7 * T)
    sos = sps.butter(4, (10, 40), btype="band", fs=FS, output="sos")
    x = sps.sosfiltfilt(sos, eeg[:, :end], axis=1)
    rp = rp[(rp - HALF >= 0) & (rp + HALF < end)]
    idx = rp[:, None] + np.arange(-HALF, HALF + 1)[None, :]
    A = x[:, idx].mean(axis=1)
    A -= A.mean(axis=1, keepdims=True)
    E = ecg[idx].mean(axis=0)
    return A, E - np.median(E), len(rp)


def panel_avg(ax, sid, title, color_title):
    A, E, n = r_locked(sid)
    lag = np.arange(-HALF, HALF + 1) / FS * 1000
    g = A.std(axis=0)
    t_max = lag[np.argmax(g)]
    ax.plot(lag, E / np.abs(E).max() * 1.3 + 3.0, color=C_ECG, lw=1.1)
    top = np.argsort(np.abs(A).max(axis=1))[::-1][:25]
    for ch in A[top]:
        ax.plot(lag, ch / np.abs(A[top]).max() * 1.2, color=C_EEG, lw=0.4, alpha=0.45)
    ax.fill_between(lag, -2.6, -2.6 + g / g.max() * 1.3, color=C_GFP, alpha=0.6, lw=0)
    ax.axvline(0, color=C_R, lw=1.0, ls="--")
    ax.text(4, 4.45, "R dell'ECG", fontsize=7.5, color="#555555")
    ax.text(-445, 3.35, "ECG", fontsize=8.5, fontweight="bold")
    ax.text(-445, 0.45, "EEG\n(10–40 Hz)", fontsize=8.5, fontweight="bold", color=C_EEG)
    ax.text(-445, -2.25, "intensità\ndel campo", fontsize=7.5, color=C_GFP)
    if abs(t_max) > 40:
        ax.annotate("", xy=(t_max, -2.9), xytext=(0, -2.9),
                    arrowprops=dict(arrowstyle="<->", color=C_OFF, lw=1.5))
        ax.text(t_max / 2, -3.35, f"{t_max:+.0f} ms", ha="center", fontsize=9, color=C_OFF, fontweight="bold")
    ax.set_ylim(-3.7, 4.8)
    ax.set_xlim(-450, 450)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("tempo rispetto al picco R dell'ECG (ms)", fontsize=8.5)
    ax.set_title(title, fontsize=9.5, color=color_title, loc="left", fontweight="bold")
    return t_max, n


def reliable(R):
    out = {}
    for sid, r in R.items():
        c, l, s = map(np.array, (r["centre_s"], r["lat_ms"], r["snr"]))
        ok = s >= 3
        if ok.sum() >= 3 and ok.sum() >= 0.6 * len(ok):
            fit = np.polyfit(c[ok], l[ok], 1)
            if np.median(np.abs(l[ok] - np.polyval(fit, c[ok]))) <= 10:
                out[sid] = (c[ok], l[ok], float(np.median(l[ok])), fit[0] * 60)
    return out


def main():
    R = json.load(open(os.path.join(ROOT, "eda_output/cw6_sync_all/sync_drift.json")))
    rel = reliable(R)
    plt.rcParams.update({"font.size": 8.5})
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.42, wspace=0.18)

    ax = fig.add_subplot(gs[0, 0])
    panel_avg(ax, "P047", "A · Soggetto sincronizzato (P047)\nil QRS compare nell'EEG insieme all'R dell'ECG", "#009E73")
    ax = fig.add_subplot(gs[0, 1])
    t_b, _ = panel_avg(ax, "P052", "", C_OFF)
    ax.set_title(f"B · Soggetto sfasato (P052)\nil QRS compare nell'EEG {abs(t_b):.0f} ms prima dell'R dell'ECG",
                 fontsize=9.5, color=C_OFF, loc="left", fontweight="bold")

    ax = fig.add_subplot(gs[1, 0])
    off = np.array([v[2] for v in rel.values()])
    off = off[np.abs(off) < 420]
    ax.hist(off, bins=np.arange(-400, 101, 25), color=C_OFF, alpha=0.8, edgecolor="white")
    ax.axvline(0, color=C_R, ls="--", lw=1)
    ax.text(5, ax.get_ylim()[1] * 0.92, "sincronizzato\n(atteso)", fontsize=7.5, color="#555555")
    ax.annotate("P047, P099, P068", xy=(-12, 3.05), xytext=(-150, 6.2), fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.set_xlabel("sfasamento: QRS nell'EEG − R nell'ECG (ms)")
    ax.set_ylabel("numero di soggetti")
    ax.set_title(f"C · {len(off)} soggetti misurabili: quasi tutti sfasati\n"
                 f"mediana {np.median(off):.0f} ms, solo 3 vicini a 0", fontsize=9.5, loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = fig.add_subplot(gs[1, 1])
    show = [s for s in ("P047", "P099", "P073", "P052", "P058", "P041", "P089", "P095") if s in rel]
    cmap = plt.get_cmap("viridis")
    for i, sid in enumerate(show):
        c, l, med, slope = rel[sid]
        ax.plot(c / 60, l, "o-", ms=3, lw=1, color=cmap(i / max(len(show) - 1, 1)))
        dy = {"P047": 9, "P099": -9, "P058": 6, "P052": -6}.get(sid, 0)
        ax.text(c[-1] / 60 + 0.15, l[-1] + dy, sid, fontsize=7, va="center")
    ax.axhline(0, color=C_R, ls="--", lw=1)
    slopes = [v[3] for v in rel.values()]
    ax.set_xlabel("minuto della registrazione")
    ax.set_ylabel("sfasamento (ms)")
    ax.set_xlim(0, 9.3)
    ax.set_title(f"D · Lo sfasamento è fisso per soggetto\n"
                 f"più una piccola deriva comune a tutti ({np.median(slopes):.1f} ms/min)", fontsize=9.5, loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.text(0.5, 0.005,
             "Il campo elettrico del cuore arriva agli elettrodi EEG istantaneamente: in dati sincronizzati il QRS "
             "dovrebbe comparire nell'EEG esattamente sull'R dell'ECG (linea tratteggiata).\nIn quasi tutti i soggetti "
             "compare circa 0.2 s prima → le due registrazioni sono sfasate, di una quantità diversa per ogni soggetto.",
             ha="center", fontsize=8.5, style="italic")
    out = os.path.join(ROOT, "eda_output/cw6_sync_all/sfasamento_eeg_ecg.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out, "| P052 offset", t_b)


if __name__ == "__main__":
    main()
