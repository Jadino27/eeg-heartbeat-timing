#!/bin/bash
# Rhythm tracker + heart-rate prior (octave-error fix; pre-registration in EXPERIMENTS_CARDIOWAVE.md). VALIDATION only.
# alpha fit on training (early stop) → condition → step 1 → CW-4b-sync cfg 0–3 → peak error → decision vs the adopted tracker.
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/rhythm_prior.log; O=eda_output/rhythm_prior; mkdir -p $O runs/rhythm_prior
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
GEN=checkpoints/cw4b_sync/best_diffusion.pth
log "start"
st=0
python3 scripts/rhythm_prior_fit.py --fit eda_output/rhythm/fit.json --yhat-dir ../dati/cw7_crossfit_yhat --out $O/fit.json \
  > runs/rhythm_prior/fit.log 2>&1 || st=$?
tail -2 runs/rhythm_prior/fit.log >> "$L"
if [ $st -eq 2 ]; then log "NO-GO: prior CV gain < 1 pp"; echo ALL_DONE >> "$L"; exit 0; fi
if [ $st -ne 0 ]; then log "fit failed (status $st)"; echo ALL_DONE_FAIL >> "$L"; exit 1; fi
D=../dati/processed_cardio_sync_rhythm_prior
[ -f $D/condition_log.json ] || python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync \
  --yhat-dir ../dati/processed_cardio_sync_yhat --split-file data/split_sync.json --eval-windows ../dati/cw5_sync/eval_windows.json \
  --params-dir ../dati/cw5_sync/oracle_params --set val --method mixture --mixture-checkpoint checkpoints/cw7/final/best_mixture_decoder.pth \
  --rhythm-params $O/fit.json --rhythm-kind tracker --check-against ../dati/processed_cardio_sync_cw7 --output-dir $D \
  > runs/rhythm_prior/condition.log 2>&1
log "condition done"
python3 scripts/rhythm_step1.py --variants cw7=../dati/processed_cardio_sync_cw7 tracker=../dati/processed_cardio_sync_rhythm \
  prior=$D --out $O/step1.json >> "$L" 2>&1
E=evaluation_output/rhythm_prior_stage2
[ -f $E/samples_val.npz ] || python3 -m src.main_eval_diffusion --data-dir $D --checkpoint $GEN --output-dir $E --splits val \
  --cfg-scales 0.0 1.0 2.0 3.0 --windows-per-subject 20 --ddim-steps 50 --seed 42 --save-samples > runs/rhythm_prior/stage2.log 2>&1
python3 scripts/cw4b_peak_error.py --samples $E/samples_val.npz --labels unseen-val --split data/split_sync.json \
  --output-dir $O/peak_error >> runs/rhythm_prior/stage2.log 2>&1
python3 scripts/cw7_peak_decision.py --new-samples $E/samples_val.npz --new-peak $O/peak_error/peak_error.json \
  --ref-peak eda_output/rhythm/tracker_peak_error/peak_error.json --ref-cfg 1.0 --out $O/decision.json >> "$L" 2>&1
log "decision done"
echo ALL_DONE >> "$L"
