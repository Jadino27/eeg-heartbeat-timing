"""
CW-5 stage 2 data: the EEG-only SubjectEncoder's condition over the evaluated segment.

For each subject of --set, the encoder reads the first `context_sec` of the
subject's 128-channel EEG (never inside the evaluated last 30 %), predicts the
spatial filter s and kernel k, and the condition yhat = k * (s^T x) is computed
over the whole last 30 % of the recording with apply_condition and the
CONTEXT robust statistics, i.e. exactly as in the stage-1 evaluation
(`eval_subject_encoder.condition`), only on one long window instead of 5 s ones.

Output directory mimics processed_cardio_sync_yhat (val/test subjects keep the
last 30 %), so `src.main_eval_diffusion` runs unchanged on it:
    {sid}_eeg.npy (1, T') yhat, {sid}_ecg.npy, {sid}_rpeaks.npy  (ECG/R-peaks
    copied from --yhat-dir, checked equal to the processed recording), split.json

--method pooled: the condition is the ONE shared decoder of scripts/pooled_decoder.py
(--pooled-npz, W: 128 channels x 51 lags), y[t] = sum_c,l W[c,l] x_c[t+lag_l], robust-scaled
with the statistics of y over the same context (first `context_sec`) and clipped at +-10 —
EEG-only, no per-subject calibration.

--method mixture: the CW-7 MixtureDecoder (--mixture-checkpoint), same scaling as pooled.
    With --rhythm-params fit.json (scripts/rhythm_tracker_fit.py) the condition is the rhythm-enhanced ŷ′
    (src/models/rhythm_tracker.py, --rhythm-kind tracker|comb): ŷ is computed from 0.7·T - 10 s (EEG only) so
    that the first evaluated block has its 10-s past context; --check-against DIR asserts that ŷ on
    [0.7·T, T) equals DIR's mixture condition (max |diff| < 1e-3) before enhancing.

Checks written to {output_dir}/condition_log.json and printed:
  - stage1_consistency: mean corr(yhat, ECG) on the stage-1 evaluation windows,
    to compare with stage1_results.json (must match);
  - with --method oracle (oracle s, w and the recording-wide statistics stored in
    the params), the output must reproduce the --yhat-dir condition files.

Usage (cluster, from progetti/):
    python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync \
        --yhat-dir ../dati/processed_cardio_sync_yhat --split-file data/split_sync.json \
        --eval-windows ../dati/cw5_sync/eval_windows.json --params-dir ../dati/cw5_sync/oracle_params \
        --checkpoint checkpoints/cw5_sync/best_subject_encoder.pth --set val \
        --output-dir ../dati/processed_cardio_sync_enc
"""

import argparse
import json
import os

import numpy as np
import torch

from src.data.subject_context_dataset import load_recording
from src.models.subject_encoder import CLIP, FS, MARGIN, WIN, SubjectEncoder, apply_condition


def segment_condition(s, k, eeg, start, ctx=None, stats=None):
    """yhat over eeg[:, start:T] with apply_condition (float64); kernel support handled like the oracle."""
    C, T = eeg.shape
    a, b = start - MARGIN, T + MARGIN
    buf = np.zeros((C, b - a))
    buf[:, max(a, 0) - a:T - a] = eeg[:, max(a, 0):T]
    t = np.arange(start, T)
    valid = (t >= MARGIN) & (t <= T - MARGIN - 1)
    f64 = lambda x: torch.tensor(x, dtype=torch.float64)[None]
    y = apply_condition(f64(s), f64(k), f64(buf)[:, None], None if stats else f64(ctx),
                        valid=torch.tensor(valid)[None, None], stats=stats)
    return y[0, 0].numpy()


def pooled_condition(W, lags, eeg, start, ctx_len):
    """Shared-decoder condition over eeg[:, start:T], scaled with the context statistics."""
    C, T = eeg.shape
    y = np.zeros(T)
    for j, lag in enumerate(lags):
        z = W[:, j] @ eeg                                    # (T,)
        if lag >= 0:
            y[:T - lag] += z[lag:]
        else:
            y[-lag:] += z[:T + lag]
    lo, hi = -lags.min(), T - lags.max()                     # samples with full lag support
    y[:lo] = 0.0; y[hi:] = 0.0
    ref = y[lo:max(ctx_len, lo + 1)]
    med = np.median(ref)
    iqr = max(np.percentile(ref, 75) - np.percentile(ref, 25), 1e-8)
    return np.clip((y[start:] - med) / iqr, -CLIP, CLIP)


def mixture_condition(model, eeg, start, ctx_len, device, *, chunk=50000):
    """MixtureDecoder condition over eeg[:, start:T], scaled with its statistics over the first ctx_len samples.

    The decoder runs on contiguous chunks with real EEG context on each side (zeros beyond the
    recording, where the output is set to 0 like the pooled condition). The selector has a receptive
    field of <= +-420 samples (bound; about 200 measured) and pools in frames of POOL = 25 samples anchored at the input start,
    so chunked inference equals whole-segment inference only if (i) chunks overlap by >= 500 samples of
    real context on each side (here ctx = 2 s = 1000 samples) and (ii) every chunk input starts at a
    multiple of POOL relative to the whole padded recording (chunk and ctx are multiples of 25, so
    lo = max(0, a - ctx) is). Only the centre of each chunk is kept. For K > 1 the first ~200
    samples of the recording see the selector's zero padding (inside the 60-s scaling reference,
    about 0.3 %, negligible).

    Parameters
    ----------
    model : MixtureDecoder
        In eval mode.
    eeg : ndarray, shape (C, T), float32
    start : int
        First sample of the returned segment.
    ctx_len : int
        Length of the context used for the robust statistics.
    device : torch.device
    chunk : int, keyword-only
        Chunk length in samples, a multiple of POOL.

    Returns
    -------
    ndarray, shape (T - start,)
    """
    from src.models.mixture_decoder import LAGS, POOL
    from src.models.mixture_decoder import MARGIN as M
    ctx = 2 * FS
    assert chunk % POOL == 0 and ctx % POOL == 0 and ctx >= 500, (chunk, ctx)
    C, T = eeg.shape
    pad = np.zeros((C, T + 2 * M), dtype=np.float32)
    pad[:, M:M + T] = eeg
    y = np.zeros(T)
    with torch.no_grad():
        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            lo, hi = max(0, a - ctx), min(T, b + ctx)
            x = torch.as_tensor(pad[:, lo:hi + 2 * M], device=device)[None]
            out, _ = model(x)
            y[a:b] = out[0, a - lo:a - lo + (b - a)].double().cpu().numpy()
    lo_v, hi_v = -LAGS.min(), T - LAGS.max()
    y[:lo_v] = 0.0
    y[hi_v:] = 0.0
    ref = y[lo_v:max(ctx_len, lo_v + 1)]
    med = np.median(ref)
    iqr = max(np.percentile(ref, 75) - np.percentile(ref, 25), 1e-8)
    return np.clip((y[start:] - med) / iqr, -CLIP, CLIP)


def main():
    p = argparse.ArgumentParser(description="Stage-2 condition builder (encoder / oracle / pooled / mixture)")
    p.add_argument("--data-dir", required=True, help="processed 128-channel recordings")
    p.add_argument("--yhat-dir", required=True, help="oracle condition dataset (ECG/R-peaks source, check)")
    p.add_argument("--split-file", required=True)
    p.add_argument("--eval-windows", default=None,
                   help="stage-1 windows json (only for a logged consistency correlation; optional)")
    p.add_argument("--params-dir", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--set", default="val", choices=["val", "test"])
    p.add_argument("--method", default="encoder", choices=["encoder", "oracle", "pooled", "mixture"])
    p.add_argument("--pooled-npz", default=None, help="pooled_decoder.npz (for --method pooled)")
    p.add_argument("--mixture-checkpoint", default=None, help="best_mixture_decoder.pth (for --method mixture)")
    p.add_argument("--rhythm-params", default=None, help="fit.json of scripts/rhythm_tracker_fit.py (mixture only)")
    p.add_argument("--rhythm-kind", default="tracker", choices=["tracker", "comb"])
    p.add_argument("--check-against", default=None, help="existing mixture condition dir for the consistency check")
    p.add_argument("--context-sec", type=float, default=60.0)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    if args.method == "mixture" and not args.mixture_checkpoint:
        p.error("--mixture-checkpoint required")
    if args.method == "pooled" and not args.pooled_npz:
        p.error("--pooled-npz required")
    if args.rhythm_params and args.method != "mixture":
        p.error("--rhythm-params needs --method mixture")
    rhythm = json.load(open(args.rhythm_params))[args.rhythm_kind]["final"] if args.rhythm_params else None
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split = json.load(open(args.split_file))
    windows = json.load(open(args.eval_windows)) if args.eval_windows else {}
    out_split = {k: v for k, v in split.items() if k not in ("train", "val", "test")}
    out_split.update(train=[], val=list(split[args.set]), test=[])
    out_split["note"] = f"{args.method} condition, set '{args.set}' stored as val, context {args.context_sec} s"
    out_split["rhythm"] = rhythm
    json.dump(out_split, open(os.path.join(args.output_dir, "split.json"), "w"), indent=2)

    model = None
    if args.method == "encoder":
        model = SubjectEncoder().to(device)
        ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); model.eval()

    if args.method == "pooled":
        pz = np.load(args.pooled_npz)
        W_pool, lags = pz["w_pooled"].reshape(128, -1), pz["lags"]
    if args.method == "mixture":
        from src.evaluation.eval_mixture_decoder import load_model
        mix_model, _ = load_model(args.mixture_checkpoint, device)
    log = {}
    for sid in split[args.set]:
        log_extra = {}
        rec = load_recording(args.data_dir, sid, mmap=True)
        T = rec["T"]
        eeg = np.asarray(rec["eeg"], dtype=np.float64)
        start = int(0.7 * T)
        L = min(int(args.context_sec * FS), int(0.7 * T))
        ctx = eeg[:, :L]
        if args.method == "encoder":
            with torch.no_grad():
                s, k = (t[0].double().cpu().numpy() for t in model(torch.tensor(ctx, dtype=torch.float32)[None].to(device)))
            y = segment_condition(s, k, eeg, start, ctx=ctx)
        elif args.method == "pooled":
            y = pooled_condition(W_pool, lags, eeg, start, L)
        elif args.method == "mixture" and rhythm is None:
            y = mixture_condition(mix_model, eeg.astype(np.float32), start, L, device)
        elif args.method == "mixture":
            from src.models.rhythm_tracker import CONTEXT, enhance_series
            y_ext = mixture_condition(mix_model, eeg.astype(np.float32), start - CONTEXT, L, device)
            if args.check_against:
                ref_y = np.load(os.path.join(args.check_against, f"{sid}_eeg.npy"))[0]
                d = float(np.abs(y_ext[CONTEXT:] - ref_y).max())
                assert d < 1e-3, f"{sid}: ŷ differs from {args.check_against} by {d}"
                log_extra = {"check_max_abs_diff": d}
            y = enhance_series(y_ext, CONTEXT, rhythm)
        else:
            P = np.load(os.path.join(args.params_dir, f"{sid}.npz"))
            stats = tuple(torch.tensor([float(P[x])], dtype=torch.float64) for x in ("z_med", "z_iqr", "y_med", "y_iqr"))
            y = segment_condition(P["s"], P["w"], eeg, start, stats=stats)

        ecg = np.load(os.path.join(args.yhat_dir, f"{sid}_ecg.npy"))
        rp = np.load(os.path.join(args.yhat_dir, f"{sid}_rpeaks.npy"))
        ref = np.load(os.path.join(args.yhat_dir, f"{sid}_eeg.npy"))[0]
        assert len(ecg) == len(y) == T - start, (sid, len(ecg), len(y), T - start)
        ecg_diff = float(np.abs(ecg - np.asarray(rec["ecg"][start:], dtype=np.float32)).max())
        # stage-1 consistency: same windows, same correlation
        ws = windows.get(args.set, {}).get(sid, [])
        cs = [float(np.corrcoef(y[w - start:w - start + WIN], ecg[w - start:w - start + WIN])[0, 1]) for w in ws]
        log[sid] = {"T_segment": int(len(y)), "ecg_max_diff_vs_recording": ecg_diff,
                    "mean_window_corr": float(np.mean(cs)) if cs else float("nan"),
                    "corr_segment": float(np.corrcoef(y, ecg)[0, 1]),
                    "max_abs_diff_vs_oracle_file": float(np.abs(y - ref).max())}
        log[sid].update(log_extra)
        np.save(os.path.join(args.output_dir, f"{sid}_eeg.npy"), y.astype(np.float32)[None])
        np.save(os.path.join(args.output_dir, f"{sid}_ecg.npy"), ecg)
        np.save(os.path.join(args.output_dir, f"{sid}_rpeaks.npy"), rp)
        print(f"{sid}: window corr {log[sid]['mean_window_corr']:+.3f}  segment corr {log[sid]['corr_segment']:+.3f}  "
              f"ECG diff {ecg_diff:.1e}  |y - oracle file| max {log[sid]['max_abs_diff_vs_oracle_file']:.2e}")
    json.dump(log, open(os.path.join(args.output_dir, "condition_log.json"), "w"), indent=2)
    print(f"mean window corr over subjects: {np.nanmean([v['mean_window_corr'] for v in log.values()]):+.3f}")


if __name__ == "__main__":
    main()
