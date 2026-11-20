"""Diagnostic: baseline-C direction with an ECG-fitted kernel (direction quality alone)
vs with the population mean kernel, on the CW-4b evaluation windows (val)."""
import json, sys, os, numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from src.data.subject_context_dataset import load_recording, build_eval_item
from src.data.make_virtual_channel import fit_kernel
from src.data.preprocess import robust_scale
from src.evaluation.cw5_baselines import mean_kernel
from src.evaluation.eval_subject_encoder import condition, lag0, best_lag
split = json.load(open("../dati/cw5/split_tiered.json")); W = json.load(open("../dati/cw5/eval_windows.json"))["val"]
kbar = mean_kernel("../dati/cw5/oracle_params", split["train"])
print(f"{'sid':<6}{'ctx':>5}{'oracle':>8}{'u+kbar':>8}{'u+ECGk':>8}{'s_or+kbar':>10}{'|cos(u,s_or)|':>14}{'bestlag u+kbar (ms)':>21}")
for sid in sys.argv[1:]:
    rec = load_recording("../dati/processed_cardio", sid, mmap=True); T = rec["T"]; n70 = int(0.7 * T)
    P = np.load(f"../dati/cw5/oracle_params/{sid}.npz")
    x70 = np.asarray(rec["eeg"][:, :n70], dtype=np.float64); e70 = np.asarray(rec["ecg"][:n70], dtype=np.float64)
    for L in (60, 300):
        c = np.load(f"evaluation_output/cw5_baseline_cache/{sid}_ctx{L}.npz"); u = c["u"]
        item = build_eval_item(rec, W[sid], context_sec=L)
        z = np.clip(robust_scale(u @ x70), -10, 10)
        w_ecg, _ = fit_kernel(z, e70, int(0.6 * T), n70)
        stats = tuple(torch.tensor([float(P[k])], dtype=torch.float64) for k in ("z_med", "z_iqr", "y_med", "y_iqr"))
        res = {}
        for name, (s, k, st) in {"oracle": (P["s"], P["w"], stats), "u_kbar": (u, kbar, None), "u_ecgk": (u, w_ecg, None),
                                 "sor_kbar": (P["s"], kbar, None)}.items():
            y = condition(s, k, item, stats=st)
            res[name] = np.mean([lag0(y[i], item["ecg"][i]) for i in range(len(W[sid]))])
            if name == "u_kbar":
                res["bl"] = np.median([best_lag(y[i], item["ecg"][i])[1] for i in range(len(W[sid]))])
        cos = abs(u @ P["s"]) / (np.linalg.norm(u) * np.linalg.norm(P["s"]))
        print(f"{sid:<6}{L:>5}{res['oracle']:>+8.3f}{res['u_kbar']:>+8.3f}{res['u_ecgk']:>+8.3f}{res['sor_kbar']:>+10.3f}{cos:>14.2f}{res['bl']:>21.0f}")
