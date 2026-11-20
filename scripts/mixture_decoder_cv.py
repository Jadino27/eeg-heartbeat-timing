"""
CW-7 cross-validation over training subjects.

Runs (sequentially, skipping finished runs) ``src.main_mixture_decoder`` for every
K x spectral weight x fold, aggregates the held-out-fold correlations and picks the best setting.

Selection rule (see ``choose``): take the setting with the best ``cv_mean`` (mean over folds of the
held-out-fold correlation); every setting whose ``cv_mean`` is within ``TIE`` (0.005) of the best is a
candidate; among the candidates the smallest K wins, then the smallest spectral weight.
A choice is made only if every setting has results for all 5 folds (0..4); otherwise the JSON has
``choice: null``, a ``failed`` list, and the process exits with status 1 (``--allow-partial`` for debugging).

Usage (cluster, from progetti/):
    python3 scripts/mixture_decoder_cv.py --K 1 2 4 8 --spectral 0 --out eda_output/cw7/cv_K.json
    python3 scripts/mixture_decoder_cv.py --K <K*> --spectral 0 0.5 --out eda_output/cw7/cv_loss.json
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np

COMMON = ["--data-dir", "../dati/processed_cardio_sync", "--split-file", "data/split_sync.json",
          "--crossfit", "../dati/processed_cardio_sync_pooledcf/crossfit_decoders.npz",
          "--fits-dir", "eda_output/bcg_atlas_sync/fits"]
TIE = 0.005
ALL_FOLDS = [0, 1, 2, 3, 4]
# values the runner passes / relies on (CLI defaults of src.main_mixture_decoder for steps and l2sp)
EXPECTED_STEPS = 20000
EXPECTED_L2SP = 0.1
EXPECTED_CROSSFIT = COMMON[COMMON.index("--crossfit") + 1]


def run_dir(K, sw, fold, root="checkpoints/cw7"):
    """
    Directory holding the checkpoints and ``heldout.json`` of one CV run.

    Parameters
    ----------
    K : int
        Number of mixture components.
    sw : float
        Spectral loss weight.
    fold : int
        Fold index.
    root : str
        Parent directory of all CV runs.

    Returns
    -------
    str
        Checkpoint directory.
    """
    return f"{root}/K{K}_s{sw:g}_f{fold}"


def choose(summary, tie=TIE):
    """
    Apply the selection rule to a list of per-setting summaries.

    Parameters
    ----------
    summary : list of dict
        Each with keys ``K``, ``spectral_weight`` and ``cv_mean``.
    tie : float
        Tolerance below the best ``cv_mean`` within which settings are tied.

    Returns
    -------
    dict
        The chosen entry: among settings with ``cv_mean >= best - tie``, the smallest K,
        then the smallest spectral weight.

    Raises
    ------
    ValueError
        If any ``cv_mean`` is not finite.
    """
    if any(not math.isfinite(s["cv_mean"]) for s in summary):
        raise ValueError("non-finite cv_mean in summary: " + str([(s["K"], s["spectral_weight"]) for s in summary
                                                                    if not math.isfinite(s["cv_mean"])]))
    top = max(s["cv_mean"] for s in summary)
    cands = [s for s in summary if s["cv_mean"] >= top - tie - 1e-12]
    return sorted(cands, key=lambda s: (s["K"], s["spectral_weight"]))[0]


def load_result(d, K, sw, fold):
    """
    Load ``heldout.json`` of a run and verify it belongs to the requested configuration.

    Parameters
    ----------
    d : str
        Run directory.
    K : int
        Expected number of components.
    sw : float
        Expected spectral weight.
    fold : int
        Expected fold.

    Returns
    -------
    dict
        Parsed result.

    Raises
    ------
    RuntimeError
        If the stored configuration differs (stale directory).
    """
    with open(os.path.join(d, "heldout.json")) as fh:
        r = json.load(fh)
    a = r.get("args", {})
    got = (r.get("K"), r.get("fold"), r.get("spectral_weight"), a.get("steps"), a.get("l2sp"), a.get("crossfit"))
    want = (K, fold, sw, EXPECTED_STEPS, EXPECTED_L2SP, EXPECTED_CROSSFIT)
    if got != want:
        raise RuntimeError(f"stale result directory {d}: (K, fold, spectral, steps, l2sp, crossfit) = {got}, "
                           f"expected {want}; delete the directory and rerun")
    return r


def aggregate(rows):
    """
    Group fold rows by setting and compute the cross-validation summary.

    Parameters
    ----------
    rows : list of dict
        Rows with ``K``, ``spectral_weight``, ``fold``, ``heldout_mean``, ``heldout``.

    Returns
    -------
    list of dict
        One entry per (K, spectral weight): ``cv_mean``, ``per_fold``, ``folds`` and
        ``per_subject_mean`` (sid -> held-out corr; each subject is held out in exactly one fold).
    """
    table = {}
    for r in rows:
        table.setdefault((r["K"], r["spectral_weight"]), []).append(r)
    summary = []
    for (K, sw), rs in sorted(table.items()):
        rs = sorted(rs, key=lambda r: r["fold"])
        per_subject = {}
        for r in rs:
            per_subject.update(r["heldout"])
        vals = [r["heldout_mean"] for r in rs]
        summary.append({"K": K, "spectral_weight": sw, "cv_mean": float(np.mean(vals)), "per_fold": vals,
                        "folds": [r["fold"] for r in rs], "per_subject_mean": per_subject})
    return summary


def _write_json(path, obj):
    """Write JSON atomically (tmp file then replace)."""
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(path + ".tmp", path)


def main():
    """
    Run all missing CV jobs, aggregate, write the JSON and print the table and the choice.

    Failed runs are recorded and skipped. If any run failed or the fold set is incomplete, the JSON
    gets ``choice: null`` and a ``failed`` list and the process exits with status 1.

    Returns
    -------
    None
    """
    p = argparse.ArgumentParser()
    p.add_argument("--K", type=int, nargs="+", required=True)
    p.add_argument("--spectral", type=float, nargs="+", default=[0.0])
    p.add_argument("--folds", type=int, nargs="+", default=ALL_FOLDS)
    p.add_argument("--out", required=True)
    p.add_argument("--allow-partial", action="store_true", help="debugging only: choose without all 5 folds")
    a = p.parse_args()
    Ks, sws, folds = sorted(set(a.K)), sorted(set(a.spectral)), sorted(set(a.folds))
    if os.path.exists(a.out):
        os.remove(a.out)
    out_dir = os.path.dirname(a.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    rows, failed = [], []
    for K in Ks:
        for sw in sws:
            for f in folds:
                d = run_dir(K, sw, f)
                if not os.path.exists(os.path.join(d, "heldout.json")):
                    logdir = d.replace("checkpoints", "runs", 1)
                    shutil.rmtree(d, ignore_errors=True)
                    shutil.rmtree(logdir, ignore_errors=True)
                    cmd = [sys.executable, "-m", "src.main_mixture_decoder", *COMMON, "--K", str(K), "--fold", str(f),
                           "--spectral-weight", str(sw), "--logdir", logdir, "--checkpoint-dir", d]
                    print(" ".join(cmd), flush=True)
                    try:
                        subprocess.run(cmd, check=True)
                    except subprocess.CalledProcessError as e:
                        print(f"FAILED K={K} spectral={sw} fold={f}: {e}", flush=True)
                        failed.append({"K": K, "spectral_weight": sw, "fold": f})
                        continue
                r = load_result(d, K, sw, f)
                rows.append({"K": K, "spectral_weight": sw, "fold": f, "heldout_mean": r["heldout_mean"],
                             "best_sel_corr": r["best_sel_corr"], "heldout": r["heldout"],
                             "dropped_heldout_subjects": r.get("dropped_heldout_subjects", [])})
    summary = aggregate(rows)
    reasons = []
    if failed:
        reasons.append(f"{len(failed)} run(s) failed")
    if folds != ALL_FOLDS and not a.allow_partial:
        reasons.append(f"requested folds {folds} are not all of {ALL_FOLDS}")
    for s in summary:
        if s["folds"] != folds and not a.allow_partial:
            reasons.append(f"K={s['K']} spectral={s['spectral_weight']} has folds {s['folds']}, expected {folds}")
    if not summary:
        reasons.append("no results")
    choice = None
    if not reasons:
        try:
            choice = choose(summary)
        except ValueError as e:
            reasons.append(str(e))
    _write_json(a.out, {"rows": rows, "summary": summary, "choice": choice, "tie_tolerance": TIE,
                        "failed": failed, "reasons": reasons})
    for s in summary:
        print(f"K={s['K']} spectral={s['spectral_weight']}: CV {s['cv_mean']:.4f}  {np.round(s['per_fold'], 4).tolist()}")
    if reasons:
        print("NO CHOICE:", "; ".join(reasons))
        sys.exit(1)
    print("CHOICE:", {k: v for k, v in choice.items() if k != "per_subject_mean"})


if __name__ == "__main__":
    main()
