"""Vote-flagged generated ECG: can the vote tell which R-peaks of the generated ECG are reliable?
(pre-registration in EXPERIMENTS_CARDIOWAVE.md, "Vote-flagged generated ECG").

For every included subject (arm A test subject of its CV fold): the stored generated ECG windows of the main
configuration (CW-7 + tracker, guidance w = 1; arm B primary, arm A secondary) and the vote of Activity 2b (5 inner
CW-7 of arm A, fixed tracker, monotone vote, tau = 20 ms, k = 3) over the last 30 % of the recording.
Each interior beat of a window gets the peak-error estimate (argmax of the generated ECG inside the beat interval)
and a vote status: answered (a vote answer inside the same interval) or abstained; an answered beat is confirmed
when the ECG estimate lies within tau of the vote's answer.

Checks (stop on failure): per-subject fraction within 50 ms over all beats equals peak_error.json; the recomputed
vote equals Activity 2b (coverage and accuracy at tau = 20 ms).
Usage (cluster, from progetti/): python3 scripts/vote_flagged_ecg.py --out-dir eda_output/vote_flagged_ecg
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from cv5_cw7_vote import DATA, NAMES, WORK, yext_beats  # noqa: E402
from cw4b_waveform_analysis import load_samples  # noqa: E402
from loso_ensemble import FS, MIN_VOTES  # noqa: E402

TAU_MS = 20
TOL_MS = 50.0
CFG = "1.0"
SAMPLES = "evaluation_output/cv5/fold{k}/{arm}/trk/samples_val.npz"
PEAK_ERR = "eda_output/cv5/fold{k}/{arm}/trk/peak_error.json"


def vote_answers(sid):
    """Vote answers (samples from int(0.7*T)) and the true R-peaks in the same origin."""
    from src.models.beat_vote import score_subject, vote
    z = np.load(os.path.join(WORK, "yhat", f"{sid}.npz"))
    start, T = int(z["start"]), int(z["T"])
    beats = [yext_beats(z[n], T - start)[0] for n in NAMES[:5]]
    det, _ = vote(beats, TAU_MS * FS / 1000.0, MIN_VOTES)
    rp = np.load(os.path.join(DATA, f"{sid}_rpeaks.npy")).astype(np.int64)
    loc = rp[(rp >= start) & (rp < T)] - start
    return np.sort(det), loc, score_subject(det, loc)


def beat_table(gen, rp_win, answers_win):
    """Per interior beat: |ECG error| (ms), answered, confirmed."""
    rows = []
    for j in range(1, len(rp_win) - 1):
        lo, hi = (rp_win[j - 1] + rp_win[j]) // 2, (rp_win[j] + rp_win[j + 1]) // 2
        est = lo + int(np.argmax(gen[lo:hi]))
        inside = answers_win[(answers_win >= lo) & (answers_win < hi)]
        ans = inside.size > 0
        a = int(inside[np.argmin(np.abs(inside - rp_win[j]))]) if ans else None
        rows.append((abs(est - rp_win[j]) / FS * 1000.0, ans,
                     ans and abs(est - a) / FS * 1000.0 <= TAU_MS,
                     abs(a - rp_win[j]) / FS * 1000.0 if ans else np.nan))
    return rows


def frac(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x <= TOL_MS)) if x.size else float("nan")


def subject_rows(sid, s, answers):
    """All beats of the subject's stored windows, with the window's answers shifted to window coordinates."""
    rows = []
    for w, rp in enumerate(s["rpeaks_list"]):
        rp = np.asarray(rp)
        if len(rp) < 3:
            continue
        st = int(s["start"][w])
        a = answers[(answers >= st) & (answers < st + s["gen"][CFG].shape[1])] - st
        rows += beat_table(s["gen"][CFG][w], rp, a)
    return rows


def summarise(per):
    """Mean and 95 % CI over subjects, paired comparisons."""
    def ci(v):
        v = np.asarray([x for x in v if np.isfinite(x)])
        m, se = float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v)))
        return {"mean": m, "ci95": [m - 1.96 * se, m + 1.96 * se], "n": int(len(v))}
    both = [p for p in per.values() if p["n_answered"] and p["n_abstained"]]
    ans, abst = [p["acc_answered"] for p in both], [p["acc_abstained"] for p in both]
    d = np.array(ans) - np.array(abst)
    out = {"acc_all": ci([p["acc_all"] for p in per.values()]),
           "coverage": ci([p["coverage"] for p in per.values()]),
           "primary": {"acc_answered": ci(ans), "acc_abstained": ci(abst), "diff": ci(d),
                       "wilcoxon_p": float(wilcoxon(ans, abst).pvalue),
                       "answered_better": int(np.sum(d > 0)), "ties": int(np.sum(d == 0)), "n": len(both)},
           "confirmed": {"coverage": ci([p["coverage_confirmed"] for p in per.values()]),
                         "acc": ci([p["acc_confirmed"] for p in per.values()])},
           "answered_ecg_vs_vote": {"acc_ecg": ci([p["acc_answered"] for p in per.values()]),
                                    "acc_vote": ci([p["acc_vote_answered"] for p in per.values()])}}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folds", default="data/cv5_folds.json")
    p.add_argument("--vote-results", default="eda_output/cv5_vote/results.json")
    p.add_argument("--out-dir", default="eda_output/vote_flagged_ecg")
    a = p.parse_args()
    folds = json.load(open(a.folds))["folds"]
    ref_vote = json.load(open(a.vote_results))["subjects"]

    votes = {}
    for k, f in enumerate(folds):
        for sid in f["test_A"]:
            det, loc, sc = vote_answers(sid)
            r = ref_vote[sid]["reps"][0][str(TAU_MS)]
            assert sc["n_answered"] == r["n_answered"] and np.isclose(sc["acc50"], r["acc50"], equal_nan=True), \
                (sid, "vote check", sc, r)
            votes[sid] = det
    print("check passed: recomputed vote equals Activity 2b for", len(votes), "subjects")

    res = {}
    for arm in ("B", "A"):
        per = {}
        for k, f in enumerate(folds):
            samples = load_samples(SAMPLES.format(k=k, arm=arm))
            ref = json.load(open(PEAK_ERR.format(k=k, arm=arm)))["by_subject"]
            for sid in f["test_A"]:
                rows = subject_rows(sid, samples[sid], votes[sid])
                e = np.array([r[0] for r in rows])
                ans = np.array([r[1] for r in rows])
                conf = np.array([r[2] for r in rows])
                ev = np.array([r[3] for r in rows])
                want = ref[f"cv-test|{sid}|cfg{CFG}"]
                assert len(e) == want["n_beats"] and round(frac(e), 3) == want["frac_within_50ms"], \
                    (arm, sid, "peak-error check", len(e), frac(e), want)
                per[sid] = {"fold": k, "n_beats": int(len(e)), "n_answered": int(ans.sum()),
                            "n_abstained": int((~ans).sum()), "coverage": float(ans.mean()),
                            "acc_all": frac(e), "acc_answered": frac(e[ans]), "acc_abstained": frac(e[~ans]),
                            "coverage_confirmed": float(conf.mean()), "acc_confirmed": frac(e[conf]),
                            "acc_vote_answered": frac(ev[ans])}
        print(f"check passed: arm {arm} peak error equals peak_error.json for", len(per), "subjects")
        res[arm] = {"subjects": per, "summary": summarise(per)}

    os.makedirs(a.out_dir, exist_ok=True)
    json.dump({"params": {"tau_ms": TAU_MS, "min_votes": MIN_VOTES, "tol_ms": TOL_MS, "cfg": CFG,
                          "vote": "cv5 arm A, 5 inner CW-7 (Activity 2b)"}, **res},
              open(os.path.join(a.out_dir, "results.json"), "w"), indent=1)
    for arm in ("B", "A"):
        print(arm, json.dumps(res[arm]["summary"], indent=1))


if __name__ == "__main__":
    main()
