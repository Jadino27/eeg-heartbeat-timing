"""Descriptive statistics of the WP2 dataset: cohort by clinical group, ECG, and session structure.

Inputs (all local):
    data/WP2/DB.xlsx, data/WP2/Depressi_e_control.mat   cohort variables and group lists (93 subjects)
    eda_output/json/hr_hrv_statistics.json              per-subject HR / HRV from the annotated R-peaks
                                                        (notebooks/eda_comprehensive.ipynb: RR kept in
                                                        200-3000 ms; "implausible" = RR < 300 or > 2000 ms)
    eda_output/json/session_events.json                 original event table (EEGLAB urevent) of every
                                                        session, extracted from the _raw.mat files
    data/split_sync.json                                the 69 subjects with a reliable synchronization

Output: eda_output/json/dataset_eda.json with
    cohort    : per variable, mean and SD per group, test and p (Mann-Whitney U; Fisher for sex)
    health    : counts of self-reported conditions, medication, handedness, smoking among the 93
    ecg_69    : HR / HRV / beat counts / implausible intervals over the 69
    session   : event sequences and median duration of each interval of the session (69)

Usage
-----
    python3 scripts/dataset_eda.py
"""
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FS = 500

COHORT_VARS = [("age", "Età"), ("education_years", "Anni di istruzione"), ("bmi", "BMI"),
               ("phq", "PHQ_Tot"), ("dass_stress", "DASS_S"), ("dass_anxiety", "DASS_A"),
               ("dass_depression", "DASS_D")]
ECG_VARS = ["mean_hr", "sdnn_ms", "rmssd_ms"]


def _groups():
    gm = sio.loadmat(os.path.join(ROOT, "data/WP2/Depressi_e_control.mat"))
    dep = sorted(f"P{int(x):03d}" for x in gm["Depressed"].flatten())
    ctl = sorted(f"P{int(x):03d}" for x in gm["Control"].flatten())
    return dep, ctl


def _cell(a, b):
    """Mean/SD of each group and the Mann-Whitney U test between them."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return {"dep_mean": float(a.mean()), "dep_sd": float(a.std(ddof=1)),
            "ctrl_mean": float(b.mean()), "ctrl_sd": float(b.std(ddof=1)),
            "all_mean": float(np.r_[a, b].mean()), "all_sd": float(np.r_[a, b].std(ddof=1)),
            "test": "Mann-Whitney U", "p": float(mannwhitneyu(a, b, alternative="two-sided").pvalue)}


def _session(events, sids):
    """Event sequences of the sessions and median durations of their intervals.

    The analyzed segment runs from the last ``eyec`` before the first ``eyeo`` to the first
    ``R1`` or ``V1`` after it, as cropped by data/WP2/DatiAndrea.m.
    """
    seq = Counter(" ".join(t for t, _ in events[s]) for s in sids)
    dur = {"start_to_eyec": [], "eyec_to_eyeo": [], "eyeo_to_task": [], "task_block": [], "session": []}
    first_task = Counter()
    for s in sids:
        t = [e[0] for e in events[s]]
        lat = [e[1] for e in events[s]]
        eo = t.index("eyeo")
        ec = max(i for i in range(eo) if t[i] == "eyec")
        nx = min(i for i in range(eo + 1, len(t)) if t[i] in ("R1", "V1"))
        last_task = max(i for i, x in enumerate(t) if x == "V2end")
        first_task[t[nx]] += 1
        dur["start_to_eyec"].append((lat[ec] - lat[0]) / FS)
        dur["eyec_to_eyeo"].append((lat[eo] - lat[ec]) / FS)
        dur["eyeo_to_task"].append((lat[nx] - lat[eo]) / FS)
        dur["task_block"].append((lat[last_task] - lat[nx]) / FS)
        dur["session"].append((lat[-1] - lat[0]) / FS)
    summ = {k: {"median_s": float(np.median(v)), "min_s": float(np.min(v)), "max_s": float(np.max(v))}
            for k, v in dur.items()}
    return {"n": len(sids), "first_task_event": dict(first_task),
            "sequences": [{"n": n, "events": q} for q, n in seq.most_common()], "durations": summ}


def main():
    dep, ctl = _groups()
    allc = dep + ctl
    db = pd.read_excel(os.path.join(ROOT, "data/WP2/DB.xlsx")).set_index("ID")
    hrv = {r["subject"]: r for r in json.load(open(os.path.join(ROOT, "eda_output/json/hr_hrv_statistics.json")))["per_subject"]}
    split = json.load(open(os.path.join(ROOT, "data/split_sync.json")))
    rel = sorted(set(split["train"]) | set(split["val"]) | set(split["test"]))
    events = json.load(open(os.path.join(ROOT, "eda_output/json/session_events.json")))

    cohort = {"n_dep": len(dep), "n_ctrl": len(ctl)}
    for key, col in COHORT_VARS:
        cohort[key] = _cell(db.loc[dep, col], db.loc[ctl, col])
    for key in ECG_VARS:
        cohort[key] = _cell([hrv[s][key] for s in dep], [hrv[s][key] for s in ctl])
    fd, fc = int((db.loc[dep, "Genere"] == "F").sum()), int((db.loc[ctl, "Genere"] == "F").sum())
    cohort["female"] = {"dep_n": fd, "ctrl_n": fc, "test": "Fisher exact",
                        "p": float(fisher_exact([[fd, len(dep) - fd], [fc, len(ctl) - fc]]).pvalue)}

    d = db.loc[allc]
    health = {
        "no_neuro_cardio_condition": int((d["Patologie neurologiche/cardiovascolari"].str.strip() == "No").sum()),
        "no_medication": int((d["Farmaci"].str.strip() == "No").sum()),
        "right_handed": int((d["Mano dominante"].str.strip() == "Destra").sum()),
        "smokers": int(d["Fumo"].str.strip().isin(["Sì", "Si"]).sum()),
        "n": len(allc),
    }

    h = [hrv[s] for s in rel]
    ecg = {"n": len(rel)}
    for key in ("mean_hr", "sdnn_ms", "rmssd_ms", "n_rpeaks"):
        v = np.array([r[key] for r in h], float)
        ecg[key] = {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
    ecg["n_rpeaks_total"] = int(sum(r["n_rpeaks"] for r in h))
    ecg["n_subjects_with_implausible_rr"] = int(sum(r["implausible_intervals"] > 0 for r in h))
    ecg["n_implausible_rr_total"] = int(sum(r["implausible_intervals"] for r in h))
    ecg["implausible_rr_share_pct"] = 100 * ecg["n_implausible_rr_total"] / sum(r["n_rr_total"] for r in h)

    out = {"cohort_93": cohort, "health_93": health, "ecg_69": ecg, "session_69": _session(events, rel)}
    path = os.path.join(ROOT, "eda_output/json/dataset_eda.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1)[:6000])
    print("wrote", path)


if __name__ == "__main__":
    main()
