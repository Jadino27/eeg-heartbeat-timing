"""Unsupervised, ECG-free baseline: per-subject ICA + automatic cardiac-component selection (+ rhythm tracker).

Pre-registered in docs/superpowers/specs/2026-10-30-ica-baseline.md (written before any score was computed).

Per subject (69 CV subjects): thesis input (raw 128-ch EEG, re-synchronised, band-pass 0.5-40 Hz + 50 Hz notch,
per-channel robust scaling, clip +-10) -> FastICA (40 components) fitted on the first 70 % -> component with the most
heart-rate-periodic envelope (prominence of the envelope-ACF peak at 0.4-1.5 s, first 70 % only) -> sign by skewness.
Scored with the thesis metric (argmax inside each beat interval) on the CV's 20 evaluation windows of the last 30 %:
  (a) the component, (b) the component through the rhythm tracker (s=0.03, mu=3, eps=0),
  (c) secondary: Pan-Tompkins-style detector, (d) secondary, NOT ECG-free: component chosen by d' with the ECG.
Gate: the true ECG on the reconstructed windows must reproduce the CV's per-subject 'true-ECG' entries.

Usage
-----
python3 scripts/ica_baseline.py --gate-only            # validation gate only
python3 scripts/ica_baseline.py --workers 3            # full run (per-subject cache in <out>/subjects/)
python3 scripts/ica_baseline.py --summarise-only       # rebuild the summary from the cache
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import signal, stats as sstats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

FS = 500
WIN = 2500
N_WINDOWS, WINDOW_SEED = 20, 42
N_COMPONENTS, ICA_SEED = 40, 2026
LAG_LO_S, LAG_HI_S, ACF_SEG_S, ENV_LP_HZ = 0.4, 1.5, 10.0, 5.0
TRACKER = {"kind": "tracker", "s": 0.03, "mu": 3.0, "eps": 0.0}
PT_REFINE_MS = 75
HALF_DPRIME = int(0.4 * FS)
CTX_SKIP = 60 * FS          # d' skips the first 60 s, as scripts/exclusion_criterion.py


# ---------------------------------------------------------------------------
# Scoring (thesis metric: scripts/cw4b_peak_error.py)
# ---------------------------------------------------------------------------

def beat_errors(sig, rpeaks):
    """Signed error (ms) of argmax(sig) within each interior beat interval (identical to cw4b_peak_error.beat_errors).

    Parameters
    ----------
    sig : numpy.ndarray, shape (n,)
    rpeaks : numpy.ndarray, shape (k,), indices into sig

    Returns
    -------
    list of float
    """
    errs = []
    for j in range(1, len(rpeaks) - 1):
        lo = (rpeaks[j - 1] + rpeaks[j]) // 2
        hi = (rpeaks[j] + rpeaks[j + 1]) // 2
        est = lo + int(np.argmax(sig[lo:hi]))
        errs.append((est - rpeaks[j]) / FS * 1000.0)
    return errs


def detection_errors(peaks, rpeaks):
    """Signed error (ms) of the detection nearest to each interior R-peak among those inside its beat interval.

    A beat without a detection inside its interval gets +inf (never within tolerance).

    Parameters
    ----------
    peaks : numpy.ndarray, shape (m,), detected peak indices
    rpeaks : numpy.ndarray, shape (k,)

    Returns
    -------
    list of float
    """
    peaks = np.asarray(peaks)
    errs = []
    for j in range(1, len(rpeaks) - 1):
        lo = (rpeaks[j - 1] + rpeaks[j]) // 2
        hi = (rpeaks[j] + rpeaks[j + 1]) // 2
        inside = peaks[(peaks >= lo) & (peaks < hi)]
        if len(inside) == 0:
            errs.append(np.inf)
        else:
            d = inside - rpeaks[j]
            errs.append(float(d[np.argmin(np.abs(d))]) / FS * 1000.0)
    return errs


def summarise_errors(errs):
    """Per-subject stats like cw4b_peak_error.stats, but +inf (missed beats) kept as failures.

    Parameters
    ----------
    errs : list of float

    Returns
    -------
    dict
    """
    e = np.asarray(errs, dtype=float)
    e = e[~np.isnan(e)]
    if len(e) == 0:
        return {"n_beats": 0}
    a = np.abs(e)
    fin = e[np.isfinite(e)]
    out = {"n_beats": int(len(e)), "median_abs_ms": round(float(np.median(a)), 1),
           "mean_abs_ms": round(float(np.mean(a)), 1) if np.all(np.isfinite(a)) else float("inf"),
           "median_signed_ms": round(float(np.median(fin)), 1) if len(fin) else float("nan"),
           "n_missed": int(np.sum(~np.isfinite(e)))}
    for t in (25, 50, 100):
        out[f"frac_within_{t}ms"] = round(float(np.mean(a <= t)), 3)
    return out


def cv_window_starts(seg_len, sid, n=N_WINDOWS, seed=WINDOW_SEED):
    """Starts of the CV evaluation windows (src/main_eval_diffusion.sample_deterministic_windows, sid seed mode).

    Parameters
    ----------
    seg_len : int, length of the evaluated (last 30 %) segment
    sid : str

    Returns
    -------
    numpy.ndarray, shape (n,)
    """
    max_start = seg_len - WIN
    rng = np.random.RandomState(seed + int(sid.lstrip("P")) * 1000)
    base = np.linspace(0, max_start, n, dtype=int)
    h = min(500, max_start // (2 * n))
    jitter = rng.randint(-h, h + 1, size=n)
    return np.clip(base + jitter, 0, max_start).astype(int)


def windowed_errors(sig, rp_seg, starts, peaks=None):
    """Errors over the CV windows: per window, R-peaks in [start, start+WIN), interior beats only.

    Parameters
    ----------
    sig : numpy.ndarray, shape (seg_len,)
    rp_seg : numpy.ndarray, R-peaks relative to the segment
    starts : numpy.ndarray
    peaks : numpy.ndarray or None
        Detections (segment indices); if given, detection_errors is used instead of argmax.

    Returns
    -------
    list of float
    """
    errs = []
    for s in starts:
        rl = rp_seg[(rp_seg >= s) & (rp_seg < s + WIN)] - s
        if len(rl) < 3:
            continue
        if peaks is None:
            errs += beat_errors(sig[s:s + WIN], rl)
        else:
            pl = peaks[(peaks >= s) & (peaks < s + WIN)] - s
            errs += detection_errors(pl, rl)
    return errs


# ---------------------------------------------------------------------------
# Component selection (ECG-free)
# ---------------------------------------------------------------------------

def envelope(s, fs=FS):
    """|Hilbert(s)| low-passed at ENV_LP_HZ (4th-order Butterworth, zero phase), mean removed."""
    env = np.abs(signal.hilbert(np.asarray(s, dtype=np.float64)))
    sos = signal.butter(4, ENV_LP_HZ, btype="low", fs=fs, output="sos")
    env = signal.sosfiltfilt(sos, env)
    return env - env.mean()


def local_acf(x, fs=FS, seg_s=ACF_SEG_S, max_lag_s=LAG_HI_S):
    """Mean over non-overlapping seg_s-second segments of the normalised autocorrelation (r(0) = 1).

    Parameters
    ----------
    x : numpy.ndarray, shape (n,)

    Returns
    -------
    numpy.ndarray, shape (int(max_lag_s * fs) + 2,), lags 0 .. max_lag + 1 sample
    """
    L = int(seg_s * fs)
    K = int(max_lag_s * fs) + 2
    nseg = len(x) // L
    if nseg == 0:
        raise ValueError("signal shorter than one ACF segment")
    segs = np.asarray(x[:nseg * L], dtype=np.float64).reshape(nseg, L)
    segs = segs - segs.mean(axis=1, keepdims=True)
    nfft = 1 << int(np.ceil(np.log2(2 * L)))
    F = np.fft.rfft(segs, nfft, axis=1)
    ac = np.fft.irfft(F * np.conj(F), nfft, axis=1)[:, :K]
    ac = ac / np.maximum(ac[:, :1], 1e-20)
    return ac.mean(axis=0)


def periodicity_score(acf, fs=FS, lo_s=LAG_LO_S, hi_s=LAG_HI_S):
    """Largest prominence of a local ACF maximum at lags in [lo_s, hi_s].

    Prominence = r(tau*) - min over lags (0, tau*] of r. No local maximum in the band -> (0.0, None).

    Parameters
    ----------
    acf : numpy.ndarray, lags 0 .. >= hi_s*fs + 1

    Returns
    -------
    (float, float or None) : score and its lag in seconds
    """
    lo, hi = int(round(lo_s * fs)), int(round(hi_s * fs))
    best, lag = 0.0, None
    for k in range(max(lo, 1), min(hi, len(acf) - 2) + 1):
        if acf[k] >= acf[k - 1] and acf[k] > acf[k + 1]:
            prom = float(acf[k] - np.min(acf[1:k + 1]))
            if prom > best:
                best, lag = prom, k / fs
    return best, lag


def select_component(S_fit):
    """ECG-free selection: component (row of S_fit) with the highest envelope-ACF periodicity score.

    Parameters
    ----------
    S_fit : numpy.ndarray, shape (n_comp, n), components on the fit segment

    Returns
    -------
    idx : int, scores : list of float, lags : list of float or None
    """
    scores, lags = [], []
    for s in S_fit:
        sc, lg = periodicity_score(local_acf(envelope(s)))
        scores.append(sc)
        lags.append(lg)
    idx = int(np.argmax(scores))      # ties -> lowest index
    return idx, scores, lags


def skew_sign(s):
    """+1 if skewness(s) >= 0 else -1 (dominant peaks positive)."""
    return 1.0 if sstats.skew(np.asarray(s, dtype=np.float64)) >= 0 else -1.0


def beat_dprime(y, rp):
    """Per-beat d' of y at R-peaks rp (scripts/exclusion_criterion.beat_dprime, copied to avoid its torch imports)."""
    rp = rp[(rp - HALF_DPRIME >= 0) & (rp + HALF_DPRIME < len(y))]
    if len(rp) < 10:
        return float("nan")
    y = (y - y.mean()) / (y.std() + 1e-12)
    B = np.stack([y[r - HALF_DPRIME:r + HALF_DPRIME + 1] for r in rp])
    avg = B.mean(0)
    return float((avg[HALF_DPRIME] - np.median(avg)) / (B[:, HALF_DPRIME].std() + 1e-12))


# ---------------------------------------------------------------------------
# Pan-Tompkins-style detector
# ---------------------------------------------------------------------------

def pan_tompkins(comp, fs=FS):
    """Detections on a sign-corrected component: band-pass 5-15 Hz, derivative, square, 150-ms integration,
    detect_rpeaks (60th pct, >= 0.4 s), each refined to argmax(comp) within +-PT_REFINE_MS.

    Returns
    -------
    numpy.ndarray of int
    """
    from src.evaluation.evaluate_cardio import detect_rpeaks
    sos = signal.butter(2, [5.0, 15.0], btype="band", fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, np.asarray(comp, dtype=np.float64))
    x = np.gradient(x) ** 2
    w = int(0.150 * fs)
    x = np.convolve(x, np.ones(w) / w, mode="same")
    det = detect_rpeaks(x, fs)
    r = int(PT_REFINE_MS * fs / 1000)
    out = []
    for p in det:
        lo, hi = max(0, p - r), min(len(comp), p + r + 1)
        out.append(lo + int(np.argmax(comp[lo:hi])))
    return np.unique(np.asarray(out, dtype=int))


# ---------------------------------------------------------------------------
# Per subject
# ---------------------------------------------------------------------------

def load_thesis_input(data_dir, sid, sync):
    """Thesis input for one subject (src/data/preprocess.py with --sync-table): (eeg (128, T), ecg (T,), rpeaks)."""
    from src.data.preprocess import load_subject, preprocess_subject
    from src.data.sync import resynchronise
    eeg, ecg, rp = load_subject(data_dir, sid)
    n = min(eeg.shape[1], ecg.shape[0])
    eeg, ecg, rp = eeg[:, :n], ecg[:n], rp[rp < n]
    v = sync["subjects"][sid]
    assert v["reliable"], sid
    eeg, ecg, rp, _ = resynchronise(eeg, ecg, rp, v["offset_ms"], sync["drift_ms_per_min"])
    eeg, ecg = preprocess_subject(eeg, ecg)
    return eeg, ecg, np.asarray(rp, dtype=np.int64)


def gate_subject(ecg, rp, sid, ref):
    """True-ECG scores on the reconstructed windows vs the CV's 'true-ECG' entry."""
    T = len(ecg)
    start = int(0.7 * T)
    rp_seg = rp[rp >= start] - start
    starts = cv_window_starts(T - start, sid)
    mine = summarise_errors(windowed_errors(ecg[start:], rp_seg, starts))
    keys = ("n_beats", "median_abs_ms", "frac_within_50ms")
    ok = all(mine[k] == ref[k] for k in keys)
    return ok, {k: mine[k] for k in keys}, {k: ref[k] for k in keys}


def run_subject(sid, data_dir, sync, ref, n_components=N_COMPONENTS, fit_highpass=None, reject_abs=None):
    """Full pipeline for one subject; returns the per-subject result dict.

    fit_highpass (Hz) and reject_abs (robust units) define the 'stronger' variant (supervisor, 2026-11-20): ICA is fitted
    on data high-passed at fit_highpass, without the samples where any channel exceeds reject_abs (dilated by 250 ms);
    the unmixing is then applied to the unchanged input. None keeps the pre-registered baseline."""
    import warnings
    from sklearn.decomposition import FastICA
    from sklearn.exceptions import ConvergenceWarning
    from src.models.rhythm_tracker import CONTEXT, enhance_series

    t0 = time.time()
    eeg, ecg, rp = load_thesis_input(data_dir, sid, sync)
    T = eeg.shape[1]
    end = start = int(0.7 * T)
    ok, mine, refv = gate_subject(ecg, rp, sid, ref)
    if not ok:
        raise RuntimeError(f"{sid}: gate failed, mine {mine} vs CV {refv}")

    X = eeg.T.astype(np.float64)
    X_fit = X[:end]
    frac_rejected = 0.0
    if fit_highpass:
        sos = signal.butter(4, fit_highpass, btype="highpass", fs=FS, output="sos")
        X_fit = signal.sosfiltfilt(sos, X_fit, axis=0)
    if reject_abs:
        bad = np.abs(X[:end]).max(axis=1) > reject_abs
        bad = np.convolve(bad.astype(float), np.ones(2 * int(0.25 * FS) + 1), mode="same") > 0
        frac_rejected = float(bad.mean())
        X_fit = X_fit[~bad]
    ica = FastICA(n_components=n_components, algorithm="parallel", whiten="unit-variance", whiten_solver="svd",
                  fun="logcosh", max_iter=1000, tol=1e-4, random_state=ICA_SEED)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        ica.fit(X_fit)
        converged = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    S = ica.transform(X).T                     # (n_comp, T)
    del X, X_fit
    t_ica = time.time() - t0

    idx, scores, lags = select_component(S[:, :end])
    sgn = skew_sign(S[idx, :end])

    rp_fit = rp[(rp >= CTX_SKIP) & (rp < end)]
    rr = np.diff(rp[rp < end]) / FS
    hr_ecg = 60.0 / float(np.median(rr))
    dps = np.array([beat_dprime(S[i, :end], rp_fit) for i in range(len(S))])
    dps_neg = np.array([beat_dprime(-S[i, :end], rp_fit) for i in range(len(S))])
    best_signed = np.maximum(dps, dps_neg)
    o_idx = int(np.nanargmax(best_signed))
    o_sgn = 1.0 if dps[o_idx] >= dps_neg[o_idx] else -1.0
    sel_dp = float(dps[idx] if sgn > 0 else dps_neg[idx])
    rank_sel = int(np.sum(best_signed > best_signed[idx])) + 1
    hr_impl = 60.0 / lags[idx] if lags[idx] else None

    rp_seg = rp[rp >= start] - start
    starts = cv_window_starts(T - start, sid)
    res = {"sid": sid, "T": int(T), "converged": bool(converged), "n_iter": int(ica.n_iter_),
           "selected": idx, "score": scores[idx], "lag_s": lags[idx], "sign": sgn,
           "second_score": float(sorted(scores)[-2]),
           "hr_implied_bpm": hr_impl, "hr_ecg_bpm": hr_ecg,
           "hr_match_10pct": bool(hr_impl is not None and abs(hr_impl - hr_ecg) <= 0.1 * hr_ecg),
           "dprime_selected": sel_dp, "dprime_rank_of_selected": rank_sel,
           "oracle_component": o_idx, "oracle_sign": o_sgn, "dprime_oracle": float(best_signed[o_idx]),
           "gate_true_ecg": mine, "variants": {}, "n_components": int(n_components),
           "fit_highpass": fit_highpass, "reject_abs": reject_abs, "frac_rejected": frac_rejected}
    res["plausibly_cardiac"] = bool(res["hr_match_10pct"] and sel_dp >= 1.0)

    def score(name, comp_full):
        y_ext = comp_full[start - CONTEXT:]
        seg = comp_full[start:]
        trk = enhance_series(y_ext, CONTEXT, TRACKER)
        assert len(trk) == len(seg)
        res["variants"][f"{name}_component"] = {
            "windows": summarise_errors(windowed_errors(seg, rp_seg, starts)),
            "all_beats": summarise_errors(beat_errors(seg, rp_seg))}
        res["variants"][f"{name}_tracker"] = {
            "windows": summarise_errors(windowed_errors(trk, rp_seg, starts)),
            "all_beats": summarise_errors(beat_errors(trk, rp_seg))}
        return seg

    seg = score("ica", sgn * S[idx])
    pk = pan_tompkins(seg)
    res["variants"]["ica_pantompkins"] = {
        "windows": summarise_errors(windowed_errors(seg, rp_seg, starts, peaks=pk)),
        "all_beats": summarise_errors(detection_errors(pk, rp_seg)),
        "detections_per_beat": round(len(pk) / max(len(rp_seg), 1), 3)}
    score("oracle", o_sgn * S[o_idx])
    res["runtime_s"] = {"ica": round(t_ica, 1), "total": round(time.time() - t0, 1)}
    return res


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def load_cv_reference(cv_dir):
    """Per-subject CV entries of arm B CW-7 + tracker: {sid: {"trk": cfg1.0, "chance": cfg0.0, "true": true-ECG}}."""
    out = {}
    for f in sorted(glob.glob(os.path.join(cv_dir, "fold*", "B", "trk", "peak_error.json"))):
        bs = json.load(open(f))["by_subject"]
        for k, v in bs.items():
            _, sid, cfg = k.split("|")
            key = {"cfg1.0": "trk", "cfg0.0": "chance", "cfgtrue-ECG": "true"}.get(cfg)
            if key:
                out.setdefault(sid, {})[key] = v
    return out


def paired(x, y):
    """Paired two-sided Wilcoxon (scipy default) of x vs y; returns dict with mean difference and p."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    out = {"n": int(len(d)), "mean_diff_pp": round(100 * float(d.mean()), 2),
           "n_better": int(np.sum(d > 0)), "n_worse": int(np.sum(d < 0))}
    try:
        out["p_wilcoxon"] = float(sstats.wilcoxon(x, y).pvalue)
    except ValueError:
        out["p_wilcoxon"] = float("nan")
    return out


def population_stats(per, sids, getter):
    v = [getter(per[s]) for s in sids]
    f = np.array([x["frac_within_50ms"] for x in v])
    m = np.array([x["median_abs_ms"] for x in v])
    return {"n": len(sids), "pct50_mean": round(100 * float(f.mean()), 2), "pct50_sd": round(100 * float(f.std(ddof=1)), 2),
            "median_of_subject_medians_ms": round(float(np.median(m)), 1), "n_le15ms": int(np.sum(m <= 15))}


def summarise(results, ref, exclusion):
    excl = set(exclusion["excluded"])
    pops = {"69": sorted(results), "54": sorted(s for s in results if s not in excl),
            "15": sorted(s for s in results if s in excl)}
    variants = list(next(iter(results.values()))["variants"])
    summ = {"populations": {k: len(v) for k, v in pops.items()}}
    for pop, sids in pops.items():
        P = {"cw7_tracker_generated_cfg1": population_stats(ref, sids, lambda r: r["trk"]),
             "chance_cfg0": population_stats(ref, sids, lambda r: r["chance"])}
        for bs in ("windows", "all_beats"):
            for v in variants:
                P[f"{v}|{bs}"] = population_stats(results, sids, lambda r, v=v, bs=bs: r["variants"][v][bs])
        tests = {}
        for v in variants:
            x = [results[s]["variants"][v]["windows"]["frac_within_50ms"] for s in sids]
            tests[f"{v} vs cw7_tracker"] = paired(x, [ref[s]["trk"]["frac_within_50ms"] for s in sids])
            tests[f"{v} vs chance"] = paired(x, [ref[s]["chance"]["frac_within_50ms"] for s in sids])
        sel = [results[s] for s in sids]
        P["selection"] = {"n_hr_match_10pct": sum(r["hr_match_10pct"] for r in sel),
                          "n_dprime_selected_ge1": sum(r["dprime_selected"] >= 1 for r in sel),
                          "n_plausibly_cardiac": sum(r["plausibly_cardiac"] for r in sel),
                          "n_selected_is_dprime_best": sum(r["dprime_rank_of_selected"] == 1 for r in sel),
                          "n_oracle_dprime_ge1": sum(r["dprime_oracle"] >= 1 for r in sel),
                          "n_ica_not_converged": sum(not r["converged"] for r in sel)}
        P["tests_windows_pct50"] = tests
        summ[pop] = P
    return summ


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", default="data/WP2")
    p.add_argument("--sync-table", default="data/sync_table.json")
    p.add_argument("--folds", default="data/cv5_folds.json")
    p.add_argument("--exclusion", default="data/exclusion.json")
    p.add_argument("--cv-dir", default="cluster_results/cv5")
    p.add_argument("--out-dir", default="eda_output/ica_baseline")
    p.add_argument("--sids", nargs="*", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--gate-only", action="store_true")
    p.add_argument("--summarise-only", action="store_true")
    p.add_argument("--n-components", type=int, default=N_COMPONENTS)
    p.add_argument("--fit-highpass", type=float, default=None, help="Hz; stronger variant only")
    p.add_argument("--reject-abs", type=float, default=None, help="robust units; stronger variant only")
    a = p.parse_args()
    os.makedirs(os.path.join(a.out_dir, "subjects"), exist_ok=True)
    sync = json.load(open(a.sync_table))
    folds = json.load(open(a.folds))
    sids = sorted({s for f in folds["folds"] for s in f["test_all"]})
    assert len(sids) == 69
    ref = load_cv_reference(a.cv_dir)
    assert set(ref) == set(sids), "CV reference does not cover the 69 subjects"
    todo = a.sids or sids

    if a.gate_only:
        gate = {}
        for sid in todo:
            _, ecg, rp = load_thesis_input(a.data_dir, sid, sync)
            ok, mine, refv = gate_subject(ecg, rp, sid, ref[sid]["true"])
            gate[sid] = {"ok": ok, "mine": mine, "cv": refv}
            print(sid, "OK" if ok else f"MISMATCH mine {mine} cv {refv}", flush=True)
        json.dump(gate, open(os.path.join(a.out_dir, "gate.json"), "w"), indent=1)
        n_ok = sum(g["ok"] for g in gate.values())
        print(f"gate: {n_ok}/{len(gate)} subjects reproduce the CV true-ECG entries")
        sys.exit(0 if n_ok == len(gate) else 1)

    if not a.summarise_only:
        pending = [s for s in todo if not os.path.exists(os.path.join(a.out_dir, "subjects", f"{s}.json"))]
        t0 = time.time()

        def done(res):
            json.dump(res, open(os.path.join(a.out_dir, "subjects", f"{res['sid']}.json"), "w"), indent=1)
            v = res["variants"]
            print(f"{res['sid']} comp {res['selected']:2d} score {res['score']:.3f} lag {res['lag_s']} "
                  f"HR {res['hr_implied_bpm'] or float('nan'):.0f}/{res['hr_ecg_bpm']:.0f} d' {res['dprime_selected']:.2f} "
                  f"(oracle {res['dprime_oracle']:.2f}) | a {v['ica_component']['windows']['frac_within_50ms']:.2f} "
                  f"b {v['ica_tracker']['windows']['frac_within_50ms']:.2f} "
                  f"c {v['ica_pantompkins']['windows']['frac_within_50ms']:.2f} "
                  f"d {v['oracle_tracker']['windows']['frac_within_50ms']:.2f} | {res['runtime_s']['total']:.0f}s",
                  flush=True)

        if a.workers > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(a.workers) as ex:
                futs = {ex.submit(run_subject, s, a.data_dir, sync, ref[s]["true"], a.n_components, a.fit_highpass, a.reject_abs): s
                        for s in pending}
                for f in as_completed(futs):
                    done(f.result())
        else:
            for s in pending:
                done(run_subject(s, a.data_dir, sync, ref[s]["true"], a.n_components, a.fit_highpass, a.reject_abs))
        wall = time.time() - t0
        json.dump({"wall_s_last_run": round(wall, 1), "n_run": len(pending), "workers": a.workers},
                  open(os.path.join(a.out_dir, "runtime.json"), "w"))
        print(f"wall time {wall / 60:.1f} min for {len(pending)} subjects")

    results = {}
    for f in glob.glob(os.path.join(a.out_dir, "subjects", "*.json")):
        r = json.load(open(f))
        results[r["sid"]] = r
    if set(results) != set(sids):
        print(f"{len(results)}/69 subjects done; summary not written")
        return
    summ = summarise(results, ref, json.load(open(a.exclusion)))
    rt = [r["runtime_s"]["total"] for r in results.values()]
    out = {"spec": "docs/superpowers/specs/2026-10-30-ica-baseline.md",
           "method": {"ica": f"sklearn FastICA, {N_COMPONENTS} components (PCA whitening), logcosh, parallel, "
                             f"seed {ICA_SEED}, fit on first 70 %",
                      "selection": "max prominence of envelope-ACF local max at 0.4-1.5 s (Hilbert env, LP 5 Hz, "
                                   "10-s local ACFs averaged), first 70 %; sign by skewness",
                      "tracker": TRACKER, "windows": f"CV windows: {N_WINDOWS}/subject, seed {WINDOW_SEED}, sid mode",
                      "reference": "CV arm B CW-7 + tracker, generated ECG, cfg 1 (chance = cfg 0)"},
           "runtime_per_subject_s": {"median": float(np.median(rt)), "sum": float(np.sum(rt))},
           "summary": summ, "by_subject": results}
    json.dump(out, open(os.path.join(a.out_dir, "ica_baseline.json"), "w"), indent=1)
    for pop in ("69", "54", "15"):
        P = summ[pop]
        print(f"\n== {pop} subjects ==")
        for k in ("cw7_tracker_generated_cfg1", "chance_cfg0") + tuple(
                f"{v}|windows" for v in ("ica_component", "ica_tracker", "ica_pantompkins", "oracle_component",
                                         "oracle_tracker")):
            s = P[k]
            print(f"  {k:<30} {s['pct50_mean']:6.2f} % ≤50ms  med {s['median_of_subject_medians_ms']:6.1f} ms  "
                  f"≤15ms {s['n_le15ms']}")
        for k, t in P["tests_windows_pct50"].items():
            print(f"  {k:<36} Δ {t['mean_diff_pp']:+6.2f} pp  {t['n_better']}/{t['n']} better  p={t['p_wilcoxon']:.2g}")
        print("  selection:", P["selection"])


if __name__ == "__main__":
    main()
