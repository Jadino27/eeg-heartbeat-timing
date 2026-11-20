#!/bin/bash
# Resume of runs/final_test.sh phase B after the oracle test step (stopped by a print-only bug in
# cw4b_peak_error.py; the oracle test result was already written). Remaining: pooled and CW-7 on TEST.
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/final_test.log; O=eda_output/final_test
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
GEN=checkpoints/cw4b_sync/best_diffusion.pth
EV="--windows-per-subject 20 --ddim-steps 50 --seed 42 --save-samples"
peak() { python3 scripts/cw4b_peak_error.py --samples "$1" --labels "$2" --split data/split_sync.json --output-dir "$3" >> "$L" 2>&1; }
cfg() { python3 -c "import json;print(json.load(open('$O/cfg_choice.json'))['$1']['cfg'])"; }
log "phase B resume (pooled, cw7)"
COMMON="--data-dir ../dati/processed_cardio_sync --yhat-dir ../dati/processed_cardio_sync_yhat --split-file data/split_sync.json --eval-windows ../dati/cw5_sync/eval_windows.json --params-dir ../dati/cw5_sync/oracle_params --set test"
python3 -m src.evaluation.make_encoder_condition $COMMON --method pooled --pooled-npz eda_output/pooled_decoder/pooled_decoder.npz --output-dir ../dati/processed_cardio_sync_pooled_test >> "$L" 2>&1
python3 -m src.main_eval_diffusion --data-dir ../dati/processed_cardio_sync_pooled_test --checkpoint $GEN --output-dir evaluation_output/final_test_pooled --splits val --cfg-scales 0.0 $(cfg pooled) $EV >> "$L" 2>&1
peak evaluation_output/final_test_pooled/samples_val.npz unseen-test $O/test_pooled
python3 -m src.evaluation.make_encoder_condition $COMMON --method mixture --mixture-checkpoint checkpoints/cw7/final/best_mixture_decoder.pth --output-dir ../dati/processed_cardio_sync_cw7_test >> "$L" 2>&1
python3 -m src.main_eval_diffusion --data-dir ../dati/processed_cardio_sync_cw7_test --checkpoint $GEN --output-dir evaluation_output/final_test_cw7 --splits val --cfg-scales 0.0 $(cfg cw7) $EV >> "$L" 2>&1
peak evaluation_output/final_test_cw7/samples_val.npz unseen-test $O/test_cw7
log "phase B done"
echo ALL_DONE >> "$L"
