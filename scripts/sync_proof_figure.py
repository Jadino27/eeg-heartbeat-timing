"""Evidence figure (Italian) that the WP2 EEG and ECG are misaligned by a recording offset.

The R-peak indices in {sid}.mat are correct on the ECG's own time axis; the
question is whether ECG sample n and EEG sample n are the same instant. Panels:

  A  P093, raw 10-40 Hz EEG (strongest channel) under the ECG: every heartbeat
     appears in the EEG ~218 ms before the ECG R-peak, beat by beat.
  B  P093, all beats as rows of an image (no averaging): a straight stripe.
  C  P093, heartbeats detected in the EEG WITHOUT the ECG: inter-beat intervals
     equal the ECG RR intervals one by one (same heartbeats, shifted clock).
  D  P093, shape of the EEG field shifted by the offset vs the ECG QRS: it is the
     QRS, i.e. the cardiac electric field, which reaches the scalp instantaneously.
  E  69 subjects: offset estimated on the first 70 % predicts the latency measured
     on the last 30 % of the original data; after re-synchronisation it is 0.
  F  Latency over time in all reliable subjects (own offset removed): one common
     linear drift, as for two clocks running at slightly different rates.

Inputs: data/WP2 (raw), data/sync_table.json, eda_output/sync/verify_resync.json,
eda_output/cw6_sync_all/sync_drift.json.
Outputs: eda_output/sync/prova_sfasamento.png, eda_output/sync/sync_proof.json.

Usage (locally, from the repository root):
    python3 scripts/sync_proof_figure.py [--recompute] [--workers 3]
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import scipy.signal as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.preprocess import load_subject, preprocess_subject  # noqa: E402
from src.data.estimate_sync import field_latency  # noqa: E402

FS = 500
DATA = os.path.join(ROOT, "data/WP2")
OUT = os.path.join(ROOT, "eda_output/sync")
EXAMPLE = "P093"
# Okabe-Ito
C_ECG, C_EEG, C_SPK, C_AFT, C_GRID = "#000000", "#0072B2", "#D55E00", "#009E73", "#999999"


def hf_eeg(sid):
    """10-40 Hz EEG (128, T), preprocessed ECG (T,), R-peaks and T."""
    eeg, ecg, rp = load_subject(DATA, sid)
    T = min(eeg.shape[1], ecg.shape[0])
    eeg, ecg = preprocess_subject(eeg[:, :T], ecg[:T])
    sos = sps.butter(4, (10, 40), btype="band", fs=FS, output="sos")
    x = sps.sosfiltfilt(sos, eeg.astype(np.float64), axis=1)
    return x, ecg.astype(np.float64), rp[(rp >= 0) & (rp < T)], T


def holdout(job):
    """Latency of the QRS field on the last 30 % of the ORIGINAL data, and the prediction."""
    sid, b, k_min, half_ms = job
    x, _, rp, T = hf_eeg(sid)
    cut = int(0.7 * T)
    ev = rp[rp >= cut]
    lat, snr, n = field_latency(x[:, cut:], ev - cut, half_ms)
    pred = b + k_min * float(np.mean(ev)) / FS / 60
    return sid, {"measured_last30_ms": lat, "predicted_ms": pred, "snr": snr, "n_beats": n}


def example_data():
    """Everything panels A-D need for the example subject."""
    x, ecg, rp, T = hf_eeg(EXAMPLE)
    H = int(0.5 * FS)
    rp = rp[(rp - H >= 0) & (rp + H < T)]
    ep = np.stack([x[:, r - H:r + H + 1] for r in rp])          # beats, ch, time
    A = ep.mean(0)
    i = int(np.argmax(A.std(0)))
    ch = int(np.argmax(np.abs(A[:, i])))
    sgn = float(np.sign(A[ch, i]))
    lat_ms = (i - H) / FS * 1000
    y = sgn * x[ch]
    # heartbeats detected in the EEG alone: no ECG information used
    pk, _ = sps.find_peaks(y, height=0.5 * np.percentile(y, 99), distance=int(0.4 * FS))
    j = np.clip(np.searchsorted(rp, pk), 1, len(rp) - 1)
    near = np.where(np.abs(pk - rp[j - 1]) < np.abs(pk - rp[j]), rp[j - 1], rp[j])
    d_ms = (pk - near) / FS * 1000
    return dict(x=x, ecg=ecg, rp=rp, T=T, ep=ep, ch=ch, sgn=sgn, lat_ms=lat_ms, y=y, pk=pk, near=near, d_ms=d_ms,
                A=A, H=H)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()

    table = json.load(open(os.path.join(ROOT, "data/sync_table.json")))
    k_min = table["drift_ms_per_min"]
    half_ms = table["criteria"]["half_window_ms"]
    rel = {s: v for s, v in table["subjects"].items() if v["reliable"]}
    cache = os.path.join(OUT, "sync_proof.json")

    if args.recompute or not os.path.exists(cache):
        with Pool(args.workers) as pool:
            ho = dict(pool.map(holdout, [(s, v["offset_ms"], k_min, half_ms) for s, v in sorted(rel.items())]))
        json.dump({"drift_ms_per_min": k_min, "half_window_ms": half_ms, "subjects": ho}, open(cache, "w"), indent=2)
    ho = json.load(open(cache))["subjects"]
    after = json.load(open(os.path.join(OUT, "verify_resync.json")))["subjects"]
    drift = json.load(open(os.path.join(ROOT, "eda_output/cw6_sync_all/sync_drift.json")))

    E = example_data()
    ch_name = f"E{E['ch'] + 1}"
    off = E["lat_ms"]
    good = np.abs(E["d_ms"] - np.median(E["d_ms"])) <= 20

    # matched inter-beat intervals: consecutive EEG spikes paired with consecutive, distinct R-peaks
    pk, near = E["pk"][good], E["near"][good]
    rp = E["rp"]
    idx = np.searchsorted(rp, near)
    ok = (np.diff(idx) == 1)
    isi_eeg = np.diff(pk)[ok] / FS * 1000
    rr_ecg = np.diff(near)[ok] / FS * 1000
    t_isi = pk[1:][ok] / FS / 60
    r_isi = float(np.corrcoef(isi_eeg, rr_ecg)[0, 1])
    mad_isi = float(np.median(np.abs(isi_eeg - rr_ecg)))

    sids = sorted(ho)
    pred = np.array([ho[s]["predicted_ms"] for s in sids])
    meas = np.array([ho[s]["measured_last30_ms"] for s in sids])
    aft = np.array([after[s]["last30"]["lat_ms"] for s in sids])
    err = np.abs(meas - pred)

    summary = {"example": EXAMPLE, "channel": ch_name, "offset_ms": off, "n_beats": int(len(rp)),
               "single_beat_frac_peak_gt3_noise": None,
               "eeg_spikes_detected": int(len(E["pk"])), "eeg_spikes_within_20ms": int(good.sum()),
               "isi_vs_rr_r": r_isi, "isi_vs_rr_median_abs_diff_ms": mad_isi, "n_isi_pairs": int(ok.sum()),
               "n_subjects": len(sids), "holdout_median_abs_err_ms": float(np.median(err)),
               "holdout_n_within_4ms": int((err <= 4).sum()), "holdout_max_abs_err_ms": float(err.max()),
               "after_resync_last30_median_abs_ms": float(np.median(np.abs(aft))),
               "after_resync_n_within_4ms": int((np.abs(aft) <= 4).sum()),
               "offset_range_ms": [float(pred.min()), float(pred.max())]}
    s = E["sgn"] * E["ep"][:, E["ch"], :]
    i0 = E["H"] + int(round(off / 1000 * FS))
    summary["single_beat_frac_peak_gt3_noise"] = float(np.mean(s[:, i0 - 5:i0 + 6].max(1) / np.std(s[:, :50]) > 3))
    print(json.dumps(summary, indent=2))
    d = json.load(open(cache)); d["summary"] = summary; json.dump(d, open(cache, "w"), indent=2)

    # ---------------------------------------------------------------- figure
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(19, 17))
    gs0 = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.0, 1.35], hspace=0.42)
    g2 = gs0[1].subgridspec(1, 3, wspace=0.28)
    g3 = gs0[2].subgridspec(1, 2, wspace=0.22, width_ratios=[1.0, 1.25])

    # A: raw beats
    ax = fig.add_subplot(gs0[0])
    t0 = int(60 * FS); w = int(6 * FS)
    tt = np.arange(w) / FS
    ecg = E["ecg"][t0:t0 + w]; eeg = E["y"][t0:t0 + w]
    ax.plot(tt, ecg / np.ptp(ecg) * 1.6 + 2.3, color=C_ECG, lw=1)
    ax.plot(tt, eeg / np.ptp(eeg) * 1.6, color=C_EEG, lw=0.9)
    for r in E["rp"][(E["rp"] >= t0) & (E["rp"] < t0 + w)]:
        tr = (r - t0) / FS
        ax.axvline(tr, color=C_GRID, ls="--", lw=0.8, zorder=0)
        ax.annotate("", xy=(tr + off / 1000, 1.05), xytext=(tr, 1.05),
                    arrowprops=dict(arrowstyle="->", color=C_SPK, lw=1.3))
    for q in E["pk"][(E["pk"] >= t0) & (E["pk"] < t0 + w)]:
        ax.plot((q - t0) / FS, 0.95, "v", color=C_SPK, ms=6)
    ax.text(-0.05, 2.3, "ECG", ha="right", va="center", fontweight="bold", color=C_ECG)
    ax.text(-0.05, 0.0, f"EEG {ch_name}\n10–40 Hz", ha="right", va="center", fontweight="bold", color=C_EEG)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.6, 6); ax.set_xlabel("secondi (dal minuto 1 della registrazione di " + EXAMPLE + ")")
    ax.set_title(f"A · Dati grezzi, battito per battito ({EXAMPLE}): ogni battito compare nell'EEG "
                 f"{abs(off):.0f} ms PRIMA dell'R dell'ECG\n"
                 "tratteggio = R dell'ECG;  ▼ = battito trovato nell'EEG senza usare l'ECG;  freccia = sfasamento",
                 loc="left", fontweight="bold")

    # B: raster
    ax = fig.add_subplot(g2[0])
    lim = np.percentile(np.abs(s), 99)
    tmin = E["rp"] / FS / 60
    ax.imshow(s, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower",
              extent=[-500, 500, tmin[0], tmin[-1]], interpolation="nearest")
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.text(5, tmin[-1] * 0.98, "R dell'ECG", fontsize=9, va="top")
    ax.set_xlabel("tempo rispetto all'R dell'ECG (ms)"); ax.set_ylabel("minuto della registrazione")
    ax.set_title(f"B · Tutti i {len(E['rp'])} battiti, uno per riga\n(nessuna media): striscia dritta a {off:.0f} ms\n"
                 f"> 3× il rumore nel {summary['single_beat_frac_peak_gt3_noise'] * 100:.0f} % dei battiti singoli",
                 loc="left", fontweight="bold")

    # C: fingerprint
    ax = fig.add_subplot(g2[1])
    ax.plot(t_isi, rr_ecg, color=C_ECG, lw=1.6, label="intervallo RR dall'ECG")
    ax.plot(t_isi, isi_eeg, color=C_SPK, lw=0.9, ls="-", marker=".", ms=3,
            label="intervallo tra battiti trovati nell'EEG\n(senza usare l'ECG)")
    ax.set_xlabel("minuto della registrazione"); ax.set_ylabel("intervallo tra battiti (ms)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"C · Impronta digitale: battiti trovati nell'EEG\nvs RR dell'ECG, {ok.sum()} intervalli\n"
                 f"r = {r_isi:.3f}, differenza mediana {mad_isi:.0f} ms → stessi battiti",
                 loc="left", fontweight="bold")

    # D: morphology
    ax = fig.add_subplot(g2[2])
    H = E["H"]; lag = np.arange(-H, H + 1) / FS * 1000
    ecg_ep = np.stack([E["ecg"][r - H:r + H + 1] for r in E["rp"]]).mean(0)
    sh = int(round(-off / 1000 * FS))
    eeg_avg = E["sgn"] * E["A"][E["ch"]]
    win = np.abs(lag) <= 120
    ax.plot(lag[win], (ecg_ep / np.abs(ecg_ep).max())[win], color=C_ECG, lw=2, label="ECG (media, attorno all'R)")
    eeg_shift = np.roll(eeg_avg, sh) / np.abs(eeg_avg).max()
    ax.plot(lag[win], eeg_shift[win], color=C_EEG, lw=2,
            label=f"EEG {ch_name} 10–40 Hz (media),\nspostato di +{-off:.0f} ms")
    ax.axvline(0, color=C_GRID, ls="--", lw=0.8)
    ax.set_xlabel("tempo rispetto all'R (ms)"); ax.set_yticks([])
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("D · Ha la forma di un QRS (~40 ms): è il campo\nelettrico del cuore, che arriva allo scalpo\n"
                 "istantaneamente → non può precedere l'R",
                 loc="left", fontweight="bold")

    # E: holdout
    ax = fig.add_subplot(g3[0])
    lo, hi = -900, 600
    ax.plot([lo, hi], [lo, hi], color=C_GRID, ls="--", lw=1)
    ax.axhline(0, color=C_GRID, lw=0.6)
    ax.scatter(pred, meas, s=28, color=C_EEG, edgecolor="white", lw=0.5, zorder=3,
               label=f"dati originali: misurato = previsto (errore mediano {np.median(err):.0f} ms, "
                     f"{(err <= 4).sum()}/{len(sids)} entro 4 ms)")
    ax.scatter(pred, aft, s=28, color=C_AFT, marker="s", edgecolor="white", lw=0.5, zorder=3,
               label=f"dopo la risincronizzazione: 0 ms ({(np.abs(aft) <= 4).sum()}/{len(sids)} entro 4 ms)")
    for sname in ("P093", "P047", "P070", "P080"):
        if sname in sids:
            k = sids.index(sname)
            ax.annotate(sname, (pred[k], meas[k]), xytext=(6, -10), textcoords="offset points", fontsize=8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("sfasamento stimato sul primo 70 % della registrazione (ms)")
    ax.set_ylabel("sfasamento misurato sull'ultimo 30 % (ms)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title(f"E · {len(sids)} soggetti: lo sfasamento stimato sul primo 70 %\n"
                 "prevede quello dell'ultimo 30 %, mai usato; diverso per ogni\n"
                 f"soggetto, da {pred.min():.0f} a +{pred.max():.0f} ms (anche positivo: dopo l'R)",
                 loc="left", fontweight="bold")

    # F: common drift
    ax = fig.add_subplot(g3[1])
    slopes = []
    for sid in sids:
        r = drift.get(sid)
        if not r:
            continue
        c, l, q = map(np.array, (r["centre_s"], r["lat_ms"], r["snr"]))
        m = q >= 3
        if m.sum() < 4:
            continue
        c, l = c[m] / 60, l[m]
        fit = np.polyfit(c, l, 1)
        if np.median(np.abs(l - np.polyval(fit, c))) > 10:
            continue
        slopes.append(fit[0])
        ax.plot(c, l - np.polyval(fit, 0), color=C_EEG, alpha=0.35, lw=1, marker=".", ms=3)
    tt = np.linspace(0, 9, 10)
    ax.plot(tt, k_min * tt, color=C_SPK, lw=2.5, label=f"deriva comune {k_min:.2f} ms/min")
    ax.axhline(0, color=C_GRID, ls="--", lw=0.8)
    ax.set_xlabel("minuto della registrazione"); ax.set_ylabel("sfasamento − valore iniziale (ms)")
    ax.legend(frameon=False, loc="lower left")
    ax.set_title(f"F · Nel tempo: {len(slopes)} soggetti, stessa pendenza\n"
                 f"(mediana {np.median(slopes):.2f} ms/min ≈ {abs(np.median(slopes)) / 60e3 * 1e6:.0f} ppm): "
                 "due orologi a velocità\nleggermente diverse, uguali per tutti i soggetti",
                 loc="left", fontweight="bold")

    fig.text(0.5, 0.06,
             "Gli indici R_peak del file sono giusti sul tempo dell'ECG. Il problema è che l'ECG, registrato da un altro "
             "apparecchio, è stato agganciato al tempo dell'EEG con uno sfasamento\n"
             "fisso per soggetto più una deriva lenta: il campione n dell'ECG non è lo stesso istante del campione n "
             "dell'EEG. Stima sul primo 70 %, verifica sull'ultimo 30 %.",
             ha="center", fontsize=10, style="italic")
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "prova_sfasamento.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
