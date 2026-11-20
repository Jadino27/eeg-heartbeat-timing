"""
CW-7 step 1: quality of the EEG-only condition on the CW-4b-sync evaluation windows (last 30 %)
of the validation subjects (and, secondarily, of the training subjects' held-out last 30 %), and the
pre-registered gate 1 (spec section 4):
  1. mean val corr >= 0.32; 2. better than the pooled linear decoder in >= 8/12 subjects;
  3. subjects with corr >= 0.30 go from 5 to >= 7; 4. none of P023, P047, P046, P099, P036 loses > 0.05.

The pooled linear reference is recomputed with the same measure as the mixture model
(``evaluate_items`` on the same items) from the cross-fit file's ``W_all``; the numbers stored in
``pooled_decoder.json`` are reported for information only.

Usage (cluster, from progetti/):
    python3 -m src.evaluation.eval_mixture_decoder --checkpoint checkpoints/cw7/final/best_mixture_decoder.pth \
        --out eda_output/cw7/step1.json
"""

import argparse
import json
import os

import numpy as np
import torch

from src.data.subject_context_dataset import build_eval_item, load_recording
from src.models.mixture_decoder import LAGS, MixtureDecoder
from src.training.mixture_decoder_train import evaluate_items

FLOOR_SUBJECTS = ["P023", "P047", "P046", "P099", "P036"]
N_LAGS = len(LAGS)
N_VAL_SUBJECTS = 12


def load_model(path, device):
    """Rebuild a ``MixtureDecoder`` from a checkpoint.

    Parameters
    ----------
    path : str
        Checkpoint path (dict with ``model`` and ``config``).
    device : torch.device
        Device to load onto.

    Returns
    -------
    tuple
        (model in eval mode, checkpoint dict).
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    kw = {k: int(cfg[k]) for k in ("n_channels", "hidden") if k in cfg}
    m = MixtureDecoder(int(cfg["K"]), **kw).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def gate1(new, ref, n_expected=N_VAL_SUBJECTS):
    """Pre-registered gate 1 on per-subject validation correlations.

    Inequality conventions: c1 passes when the mean is >= 0.32; a subject is "better" only if
    new > ref strictly (c2 needs >= 8 such subjects); c3 needs >= 7 subjects with corr >= 0.30;
    c4 passes when every floor subject's change (new - ref) is >= -0.05.
    Non-finite values (NaN/inf) in ``new`` or ``ref`` force ``GO`` to False (and c4 to False if a
    floor subject is affected); the affected subjects are listed in ``non_finite_subjects``.

    Parameters
    ----------
    new : dict
        sid -> correlation of the new decoder.
    ref : dict
        sid -> correlation of the pooled linear decoder (same subjects, same measure).
    n_expected : int
        Required number of subjects.

    Returns
    -------
    dict
        Summary statistics, the four boolean criteria, ``non_finite_subjects`` and ``GO``.

    Raises
    ------
    AssertionError
        If the subject sets differ or their number is not ``n_expected``.
    """
    assert set(new) == set(ref), f"subject sets differ: {sorted(set(new) ^ set(ref))}"
    assert len(new) == n_expected, f"expected {n_expected} subjects, got {len(new)}"
    sids = sorted(new)
    bad = [s for s in sids if not (np.isfinite(new[s]) and np.isfinite(ref[s]))]
    mean = float(np.mean([new[s] for s in sids]))
    better = sum(new[s] > ref[s] for s in sids)
    n_ok_new = sum(new[s] >= 0.30 for s in sids)
    n_ok_ref = sum(ref[s] >= 0.30 for s in sids)
    drops = {s: new[s] - ref[s] for s in FLOOR_SUBJECTS}
    crit = {"c1_mean_ge_0.32": bool(mean >= 0.32), "c2_better_in_ge_8": bool(better >= 8),
            "c3_n_ge_0.30_ge_7": bool(n_ok_new >= 7),
            "c4_no_floor_subject_drops_gt_0.05": all(bool(np.isfinite(d) and d >= -0.05) for d in drops.values())}
    return {"mean": mean, "n_better": int(better), "n_ge_0.30": int(n_ok_new), "n_ge_0.30_pooled": int(n_ok_ref),
            "floor_subject_change": drops, "criteria": crit, "non_finite_subjects": bad,
            "GO": bool(all(crit.values()) and not bad)}


def main():
    """Evaluate a mixture-decoder checkpoint against the recomputed pooled reference and apply gate 1."""
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="mixture decoder checkpoint (.pth with model and config)")
    p.add_argument("--data-dir", default="../dati/processed_cardio_sync", help="directory of the synchronised recordings")
    p.add_argument("--eval-windows", default="../dati/cw5_sync/eval_windows.json", help="JSON with val/test/trainheld absolute window starts")
    p.add_argument("--crossfit", default="../dati/processed_cardio_sync_pooledcf/crossfit_decoders.npz", help="npz with the pooled decoder W_all (128, 51)")
    p.add_argument("--pooled-json", default="eda_output/pooled_decoder/pooled_decoder.json", help="old pooled_decoder.json, reported for information only")
    p.add_argument("--out", required=True, help="output JSON path")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(a.checkpoint, device)
    ref_model = MixtureDecoder(1).to(device)
    ref_model.init_from(np.load(a.crossfit)["W_all"], np.zeros((0, 128, N_LAGS)))
    ref_model.eval()
    with open(a.eval_windows) as f:
        windows = json.load(f)
    with open(a.pooled_json) as f:
        pooled_json = json.load(f)["results"]
    res, ref = {}, {}
    for set_name in ("val", "trainheld"):
        items = {s: build_eval_item(load_recording(a.data_dir, s), starts) for s, starts in windows[set_name].items()}
        for it in items.values():
            it.pop("ctx", None)
        res[set_name] = evaluate_items(model, items, device)
        ref[set_name] = evaluate_items(ref_model, items, device)
        del items
    g1 = gate1(res["val"], ref["val"])
    if g1["n_ge_0.30_pooled"] != 5:
        print(f"WARNING: recomputed pooled reference has {g1['n_ge_0.30_pooled']} subjects >= 0.30 (expected 5)")
    out = {"checkpoint": a.checkpoint, "config": ck["config"], "per_subject": res,
           "pooled_reference_val": ref["val"], "pooled_reference_trainheld": ref["trainheld"],
           "pooled_json_val": {s: pooled_json["val"][s]["pooled"] for s in res["val"]},
           "trainheld_mean": float(np.mean(list(res["trainheld"].values()))),
           "trainheld_pooled_mean": float(np.mean(list(ref["trainheld"].values()))),
           "gate1": g1}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    for s in sorted(res["val"]):
        print(f"{s}  mixture {res['val'][s]:+.4f}  pooled {ref['val'][s]:+.4f}  (json {out['pooled_json_val'][s]:+.4f})")
    print(json.dumps(g1, indent=1))


if __name__ == "__main__":
    main()
