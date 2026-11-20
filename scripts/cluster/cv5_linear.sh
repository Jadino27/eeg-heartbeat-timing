#!/bin/bash
# Follow-up Experiment 1 (spec docs/superpowers/specs/2026-10-30-followups-linear-tracker-and-vote69.md): pooled linear
# decoder (+ rhythm tracker) through the CV pipeline, arm B, with each fold's existing generator. Mirrors
# scripts/cluster/cv5_fold.sh. Reads ../dati/cv5/fold$K (crossfit_B.npz, split_B.json) and checkpoints/cv5/fold$K/gen;
# writes only to NEW folders: ../dati/cv5_linear, eda_output/cv5_linear, evaluation_output/cv5_linear, runs/cv5_linear*.
# Usage: bash scripts/cluster/cv5_linear.sh   (from progetti/)
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/cv5_linear.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
log start
for K in 0 1 2 3 4; do
  grep -q "fold$K DONE" "$L" && continue
  D=../dati/cv5/fold$K; DL=../dati/cv5_linear/fold$K; O=eda_output/cv5_linear/fold$K/B
  E=evaluation_output/cv5_linear/fold$K/B; R=runs/cv5_linear/fold$K; X=$D/crossfit_B.npz; S=$D/split_B.json
  G=checkpoints/cv5/fold$K/gen/best_diffusion.pth
  mkdir -p $DL $O $E $R
  [ -f $G ] || { log "fold$K: no generator"; exit 1; }
  # 1. out-of-sample linear ŷ of the training subjects, then the tracker fit (exit 2 = fold CV gain < 1 pp, accepted)
  YH=$DL/yhat_cf_B
  [ -f $YH/crossfit_log.json ] || python3 scripts/cv5_linear.py yhat_cf --crossfit $X --out-dir $YH > $R/yhat_cf_B.log 2>&1
  st=0
  [ -f $O/fit.json ] || python3 scripts/rhythm_tracker_fit.py --yhat-dir $YH --split $S --crossfit $X --out $O/fit.json \
    > $R/fit_B.log 2>&1 || st=$?
  [ $st -eq 0 ] || [ $st -eq 2 ] || { log "fold$K tracker fit failed (status $st)"; exit 1; }
  log "fold$K tracker done (status $st)"
  # 2. test conditions: linear (no tracker) and linear + tracker
  for V in lin lintrk; do
    CD=$DL/cond_B_$V
    EXTRA=""; [ $V = lintrk ] && EXTRA="--rhythm-params $O/fit.json"
    [ -f $CD/condition_log.json ] || python3 scripts/cv5_linear.py cond --crossfit $X --split $S $EXTRA --output-dir $CD \
      > $R/cond_B_$V.log 2>&1
  done
  # fold 0: the no-tracker condition must equal make_encoder_condition --method pooled with the same weights
  if [ $K -eq 0 ] && [ ! -f $DL/check/OK ]; then
    mkdir -p $DL/check
    python3 -c "import numpy as np; z = np.load('$X'); np.savez('$DL/check/w_all.npz', w_pooled=z['W_all'].ravel(), lags=z['lags'])"
    python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync --yhat-dir ../dati/cv5/last30 \
      --split-file $S --set test --params-dir ../dati/cw5_sync/oracle_params --method pooled --pooled-npz $DL/check/w_all.npz \
      --output-dir $DL/check/cond > $R/check_cond.log 2>&1
    python3 -c "
import json, numpy as np
s = json.load(open('$S'))['test']
d = [float(np.abs(np.load('$DL/check/cond/%s_eeg.npy' % x) - np.load('$DL/cond_B_lin/%s_eeg.npy' % x)).max()) for x in s]
print('max |diff| vs make_encoder_condition pooled:', max(d)); assert max(d) == 0.0" >> $R/check_cond.log 2>&1
    touch $DL/check/OK; log "fold0 condition check passed (bit-identical)"
  fi
  log "fold$K conditions done"
  # 3. generation with the fold's generator (same settings and seeds as the CV) and peak error
  for V in lin lintrk; do
    CD=$DL/cond_B_$V
    [ -f $E/$V/samples_val.npz ] || python3 -m src.main_eval_diffusion --data-dir $CD --checkpoint $G \
      --output-dir $E/$V --splits val --cfg-scales 0.0 1.0 2.0 3.0 --windows-per-subject 20 --ddim-steps 50 --seed 42 \
      --window-seed-mode sid --save-samples > $R/eval_B_$V.log 2>&1
    python3 scripts/cw4b_peak_error.py --samples $E/$V/samples_val.npz --labels cv-test --split data/split_sync.json \
      --output-dir $O/$V >> $R/eval_B_$V.log 2>&1
  done
  echo "fold$K DONE" >> "$L"
done
echo ALL_DONE >> "$L"
