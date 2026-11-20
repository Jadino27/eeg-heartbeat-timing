"""Post hoc: what distinguishes the clinical groups, and which subject characteristics go with the per-beat d'.

Population: the 69 subjects with reliable synchronization (data/exclusion.json, dprime_first70 = per-beat d' of the
out-of-sample CW-7 estimate on the first 70 % of each recording). Not planned in advance (2026-11-05).

1. Clinical groups (data/WP2/Depressi_e_control.mat): two-sided Mann-Whitney U for every variable in VARS
   (all variables examined in the exploration, not only the reported ones; the count is saved as n_group_tests).
2. Sex (DB.xlsx Genere): d' by sex (Mann-Whitney), weak group (d' < threshold) by sex (Fisher exact).
3. Spearman correlation of d' with BMI and with mean heart rate.
4. Group difference adjusted: ordinary least squares of log d' on group + female + BMI + mean HR + age;
   coefficient and two-sided t-test p of the group term.

Variables (source):
    field_amp_uv     mean RMS of the R-locked average over the subject's 10 strongest channels, minimally filtered
                     128-channel EEG (eda_output/preprocessing_rlocked/ratios.json raw128_channel_rms)
    prepro_kept      heartbeat-locked amplitude kept by the full preprocessing (ratios.json ratio.prepro)
    field_snr        GFP peak / median GFP of the R-locked average, first 70 % (eda_output/sync/sync_table.json snr)
    alpha_ratio      E75 alpha power eyes closed / eyes open (eda_output/json/eyes_condition.json)
    alpha_closed     E75 alpha power, eyes-closed part
    occ_power_closed, occ_power_open   E75 power 0.5-40 Hz in each part
    beta_open        E75 power 20-40 Hz, eyes-open part
    blinks_closed, blinks_open         blinks per minute in each part
    mean_hr, sdnn_ms, rmssd_ms, ecg_snr   eda_output/json/hr_hrv_statistics.json
    sync_offset_ms   sync_table.json offset_ms
    bmi, age, female DB.xlsx
Output: eda_output/json/group_dprime.json
Usage: python3 scripts/group_dprime_analysis.py
"""
import json
import os

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, t as tdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARS = ["dprime", "field_amp_uv", "prepro_kept", "field_snr", "alpha_ratio", "alpha_closed", "occ_power_closed",
        "occ_power_open", "beta_open", "blinks_closed", "blinks_open", "mean_hr", "sdnn_ms", "rmssd_ms", "ecg_snr",
        "sync_offset_ms", "bmi", "age", "female"]
RECORDING_VARS = ["field_amp_uv", "prepro_kept", "field_snr", "alpha_ratio", "blinks_open", "mean_hr", "sdnn_ms",
                  "rmssd_ms"]


def _load(rel):
    return json.load(open(os.path.join(ROOT, rel)))


def _table():
    gm = sio.loadmat(os.path.join(ROOT, "data/WP2/Depressi_e_control.mat"))
    dep = {f"P{int(x):03d}" for x in gm["Depressed"].flatten()}
    ex = _load("data/exclusion.json")
    rl = {r["sid"]: r for r in _load("eda_output/preprocessing_rlocked/ratios.json")["subjects"]}
    ey = _load("eda_output/json/eyes_condition.json")["subjects"]
    hr = {r["subject"]: r for r in _load("eda_output/json/hr_hrv_statistics.json")["per_subject"]}
    sy = _load("eda_output/sync/sync_table.json")["subjects"]
    db = pd.read_excel(os.path.join(ROOT, "data/WP2/DB.xlsx")).set_index("ID")
    rows = []
    for s, dp in ex["dprime_first70"].items():
        e = ey[s]
        f = np.array(e["psd_freq"])
        pc, po = np.array(e["psd_closed"]), np.array(e["psd_open"])
        rms = np.sort(np.array(rl[s]["raw128_channel_rms"]))
        rows.append({"sid": s, "depressed": s in dep, "dprime": dp, "field_amp_uv": rms[-10:].mean(),
                     "prepro_kept": rl[s]["ratio"]["prepro"], "field_snr": sy[s]["snr"],
                     "alpha_ratio": e["alpha_ratio_closed_over_open"], "alpha_closed": e["alpha_closed"],
                     "occ_power_closed": np.trapezoid(pc, f), "occ_power_open": np.trapezoid(po, f),
                     "beta_open": np.trapezoid(po[f >= 20], f[f >= 20]),
                     "blinks_closed": e["blinks_closed_per_min"], "blinks_open": e["blinks_open_per_min"],
                     "mean_hr": hr[s]["mean_hr"], "sdnn_ms": hr[s]["sdnn_ms"], "rmssd_ms": hr[s]["rmssd_ms"],
                     "ecg_snr": hr[s]["ecg_snr"], "sync_offset_ms": sy[s]["offset_ms"],
                     "bmi": float(db.loc[s, "BMI"]), "age": float(db.loc[s, "Età"]),
                     "female": float(str(db.loc[s, "Genere"]).strip() == "F")})
    return pd.DataFrame(rows).set_index("sid"), ex["threshold"]


def _ols(y, cols):
    """Coefficients, two-sided p-values and R^2 of an ordinary least-squares fit with intercept."""
    X = np.column_stack([np.ones(len(y))] + cols)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    dof = len(y) - X.shape[1]
    se = np.sqrt(np.diag(r @ r / dof * np.linalg.inv(X.T @ X)))
    p = 2 * tdist.sf(np.abs(b / se), dof)
    return b, p, 1 - r @ r / ((y - y.mean()) @ (y - y.mean()))


def main():
    d, thr = _table()
    g = d["depressed"]
    groups = {}
    for v in VARS:
        a, b = d.loc[g, v].astype(float), d.loc[~g, v].astype(float)
        groups[v] = {"dep_median": float(a.median()), "ctrl_median": float(b.median()),
                     "p": float(mannwhitneyu(a, b, alternative="two-sided").pvalue)}
    fem = d["female"] == 1
    weak = d["dprime"] < thr
    tab = [[int((~fem & ~weak).sum()), int((~fem & weak).sum())], [int((fem & ~weak).sum()), int((fem & weak).sum())]]
    sex = {"n_men": int((~fem).sum()), "n_women": int(fem.sum()),
           "men_per_group": {"dep": int((~fem & g).sum()), "ctrl": int((~fem & ~g).sum())},
           "dprime_men_median": float(d.loc[~fem, "dprime"].median()),
           "dprime_women_median": float(d.loc[fem, "dprime"].median()),
           "dprime_sex_p": float(mannwhitneyu(d.loc[~fem, "dprime"], d.loc[fem, "dprime"]).pvalue),
           "weak_men": tab[0][1], "weak_women": tab[1][1], "weak_sex_fisher_p": float(fisher_exact(tab).pvalue)}
    corr = {}
    for v in ("bmi", "mean_hr"):
        rho, p = spearmanr(d[v], d["dprime"])
        corr[v] = {"rho": float(rho), "p": float(p)}
    y = np.log(d["dprime"].values)
    covs = ["female", "bmi", "mean_hr", "age"]
    b, p, r2 = _ols(y, [g.values.astype(float)] + [d[c].values.astype(float) for c in covs])
    adj = {"model": "log dprime ~ depressed + " + " + ".join(covs), "group_coef": float(b[1]),
           "group_ratio": float(np.exp(b[1])), "group_p": float(p[1]), "r2": float(r2),
           "covariate_p": {c: float(pp) for c, pp in zip(covs, p[2:])}}
    rec_min_p = min(groups[v]["p"] for v in RECORDING_VARS)
    out = {"population": "69 subjects with reliable synchronization", "post_hoc": True, "threshold": thr,
           "n_group_tests": len(VARS), "recording_vars": RECORDING_VARS, "recording_vars_min_p": rec_min_p,
           "groups": groups, "sex": sex, "correlation_with_dprime": corr, "adjusted": adj}
    path = os.path.join(ROOT, "eda_output/json/group_dprime.json")
    json.dump(out, open(path, "w"), indent=1)
    for v in VARS:
        x = groups[v]
        print(f"{v:18s} dep {x['dep_median']:9.4g} ctrl {x['ctrl_median']:9.4g}  p={x['p']:.3g}")
    print(json.dumps({k: out[k] for k in ("n_group_tests", "recording_vars_min_p", "sex", "correlation_with_dprime",
                                          "adjusted")}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
