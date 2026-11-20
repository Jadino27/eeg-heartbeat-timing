#!/bin/bash
# Test reopened once for CW-7 + rhythm tracker (declaration in EXPERIMENTS_CARDIOWAVE.md). cfg 1 fixed on validation.
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/final_test_tracker.log; O=eda_output/final_test
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
GEN=checkpoints/cw4b_sync/best_diffusion.pth
D=../dati/processed_cardio_sync_rhythm_test
log "start"
[ -f $D/condition_log.json ] || python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync \
  --yhat-dir ../dati/processed_cardio_sync_yhat --split-file data/split_sync.json --eval-windows ../dati/cw5_sync/eval_windows.json \
  --params-dir ../dati/cw5_sync/oracle_params --set test --method mixture --mixture-checkpoint checkpoints/cw7/final/best_mixture_decoder.pth \
  --rhythm-params eda_output/rhythm/fit.json --rhythm-kind tracker --check-against ../dati/processed_cardio_sync_cw7_test \
  --output-dir $D >> "$L" 2>&1
log "condition done"
E=evaluation_output/final_test_tracker
[ -f $E/samples_val.npz ] || python3 -m src.main_eval_diffusion --data-dir $D --checkpoint $GEN --output-dir $E --splits val \
  --cfg-scales 0.0 1.0 --windows-per-subject 20 --ddim-steps 50 --seed 42 --save-samples >> "$L" 2>&1
python3 scripts/cw4b_peak_error.py --samples $E/samples_val.npz --labels unseen-test --split data/split_sync.json \
  --output-dir $O/test_tracker >> "$L" 2>&1
mkdir -p $O/val_tracker && cp eda_output/rhythm/tracker_peak_error/peak_error.json $O/val_tracker/peak_error.json
log "done"
echo ALL_DONE >> "$L"
