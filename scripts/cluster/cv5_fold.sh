#!/bin/bash
# One fold of the subject-wise CV (spec docs/superpowers/specs/2026-10-23-subject-wise-cv-design.md).
# Usage: bash scripts/cluster/cv5_fold.sh K   (from progetti/, after cv5_folds.py and cv5_build_data.py)
# Order: per arm crossfit -> CW-7 -> tracker -> test conditions (fast, ~2 h: failures surface early),
# then the generator (~5 h, arm A training subjects only, reused by arm B), then generation and peak error.
set -euo pipefail
K=$1
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
D=../dati/cv5/fold$K; C=checkpoints/cv5/fold$K; O=eda_output/cv5/fold$K; E=evaluation_output/cv5/fold$K; R=runs/cv5/fold$K
mkdir -p $C $O $E $R
L=runs/cv5.log
log() { echo "$(date -u +%FT%TZ) fold$K $*" >> "$L"; }
fail() { log "$1"; echo ALL_DONE_FAIL >> "$L"; exit 1; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR

# 1. per arm: CW-7 (5 inner folds for the tracker's out-of-fold ŷ + final), tracker, test conditions
for ARM in A B; do
  S=$D/split_$ARM.json; X=$D/crossfit_$ARM.npz; CA=$C/$ARM; OA=$O/$ARM
  mkdir -p $CA $OA
  [ -f $X ] || python3 scripts/cv5_crossfit.py --split $S --out $X > $R/crossfit_$ARM.log 2>&1
  for i in 0 1 2 3 4; do
    [ -f $CA/K4_s0_f$i/heldout.json ] || python3 -m src.main_mixture_decoder --data-dir ../dati/processed_cardio_sync \
      --split-file $S --crossfit $X --fits-dir eda_output/bcg_atlas_sync/fits --K 4 --fold $i \
      --logdir $R/$ARM/K4_s0_f$i --checkpoint-dir $CA/K4_s0_f$i > $R/cw7_${ARM}_f$i.log 2>&1
  done
  [ -f $CA/final/summary.json ] || python3 -m src.main_mixture_decoder --data-dir ../dati/processed_cardio_sync \
    --split-file $S --crossfit $X --fits-dir eda_output/bcg_atlas_sync/fits --K 4 \
    --logdir $R/$ARM/final --checkpoint-dir $CA/final > $R/cw7_${ARM}_final.log 2>&1
  log "$ARM cw7 done"
  # tracker (exit 2 = fold CV gain < 1 pp: final parameters are used anyway, spec §7)
  YH=$D/yhat_cf_$ARM
  [ -f $YH/crossfit_log.json ] || python3 scripts/crossfit_yhat_train.py --cv-root $CA --crossfit $X --out-dir $YH \
    > $R/yhat_cf_$ARM.log 2>&1
  st=0
  [ -f $OA/fit.json ] || python3 scripts/rhythm_tracker_fit.py --yhat-dir $YH --split $S --crossfit $X --out $OA/fit.json \
    > $R/fit_$ARM.log 2>&1 || st=$?
  [ $st -eq 0 ] || [ $st -eq 2 ] || fail "$ARM tracker fit failed (status $st)"
  log "$ARM tracker done (status $st)"
  for V in cw7 trk; do
    CD=$D/cond_${ARM}_$V
    EXTRA=""; [ $V = trk ] && EXTRA="--rhythm-params $OA/fit.json --rhythm-kind tracker"
    [ -f $CD/condition_log.json ] || python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync \
      --yhat-dir ../dati/cv5/last30 --split-file $S --set test --params-dir ../dati/cw5_sync/oracle_params \
      --method mixture --mixture-checkpoint $CA/final/best_mixture_decoder.pth $EXTRA --output-dir $CD > $R/cond_${ARM}_$V.log 2>&1
  done
  log "$ARM conditions done"
done

# 2. generator (arm A training subjects only; reused by arm B)
if [ ! -f $C/gen/DONE ]; then
  log "generator start"
  python3 -m src.main_diffusion --data-dir $D/gen --eeg-channels 1 --concat-cond --t-high-frac 0.5 --t-high-min 900 \
    --logdir $R/gen --checkpoint-dir $C/gen --epochs 200 --patience 30 --batch-size 32 --lr 1e-4 --weight-decay 1e-2 \
    --diffusion-T 1000 --cfg-drop-prob 0.3 --ddim-steps 50 --cfg-scale 1.0 --ema-decay 0.9999 --warmup-steps 1000 \
    --val-samples 32 --batches-per-epoch 450 --prediction-type v --clamp-range 10.0 > $R/gen.log 2>&1
  [ -f $C/gen/best_diffusion.pth ] || fail "generator produced no best_diffusion.pth"
  touch $C/gen/DONE; log "generator done"
fi

# 3. generation on the test subjects and peak error
for ARM in A B; do
  OA=$O/$ARM; EA=$E/$ARM
  mkdir -p $EA
  for V in cw7 trk; do
    CD=$D/cond_${ARM}_$V
    [ -f $EA/$V/samples_val.npz ] || python3 -m src.main_eval_diffusion --data-dir $CD --checkpoint $C/gen/best_diffusion.pth \
      --output-dir $EA/$V --splits val --cfg-scales 0.0 1.0 2.0 3.0 --windows-per-subject 20 --ddim-steps 50 --seed 42 \
      --window-seed-mode sid --save-samples > $R/eval_${ARM}_$V.log 2>&1
    python3 scripts/cw4b_peak_error.py --samples $EA/$V/samples_val.npz --labels cv-test --split data/split_sync.json \
      --output-dir $OA/$V >> $R/eval_${ARM}_$V.log 2>&1
  done
  log "$ARM evaluation done"
done
echo "fold$K DONE" >> "$L"
