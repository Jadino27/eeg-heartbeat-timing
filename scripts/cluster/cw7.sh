#!/bin/bash
# CW-7 pipeline (run on the cluster from progetti/ in screen): CV over K, CV over the loss variant,
# final training, step 1 (gate 1), step 2 (val only; CW-4b-sync generator), post hoc analysis.
# Fail-fast: any failing step stops the pipeline (no stale choice can be read downstream).
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/cw7_pipeline.log
mkdir -p eda_output/cw7
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
log "start"
python3 scripts/mixture_decoder_cv.py --K 1 2 4 8 --spectral 0 --out eda_output/cw7/cv_K.json >> "$L" 2>&1
KSTAR=$(python3 -c "import json;print(json.load(open('eda_output/cw7/cv_K.json'))['choice']['K'])")
log "cv_K done: K*=$KSTAR"
python3 scripts/mixture_decoder_cv.py --K "$KSTAR" --spectral 0 0.5 --out eda_output/cw7/cv_loss.json >> "$L" 2>&1
SW=$(python3 -c "import json;print(json.load(open('eda_output/cw7/cv_loss.json'))['choice']['spectral_weight'])")
log "cv_loss done: spectral_weight=$SW"
python3 -m src.main_mixture_decoder --data-dir ../dati/processed_cardio_sync --split-file data/split_sync.json \
  --crossfit ../dati/processed_cardio_sync_pooledcf/crossfit_decoders.npz --fits-dir eda_output/bcg_atlas_sync/fits \
  --K "$KSTAR" --spectral-weight "$SW" --logdir runs/cw7/final --checkpoint-dir checkpoints/cw7/final > runs/cw7_final.log 2>&1
log "final done"
python3 -m src.evaluation.eval_mixture_decoder --checkpoint checkpoints/cw7/final/best_mixture_decoder.pth \
  --out eda_output/cw7/step1.json > runs/cw7_step1.log 2>&1
log "step1 done"
python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync --yhat-dir ../dati/processed_cardio_sync_yhat \
  --split-file data/split_sync.json --eval-windows ../dati/cw5_sync/eval_windows.json --params-dir ../dati/cw5_sync/oracle_params \
  --set val --method mixture --mixture-checkpoint checkpoints/cw7/final/best_mixture_decoder.pth \
  --output-dir ../dati/processed_cardio_sync_cw7 > runs/cw7_condition.log 2>&1
log "condition done"
python3 -m src.main_eval_diffusion --data-dir ../dati/processed_cardio_sync_cw7 --checkpoint checkpoints/cw4b_sync/best_diffusion.pth \
  --output-dir evaluation_output/cw7_stage2_samples --splits val --cfg-scales 0.0 1.0 2.0 3.0 \
  --windows-per-subject 20 --ddim-steps 50 --seed 42 --save-samples > runs/cw7_stage2.log 2>&1
python3 scripts/cw4b_peak_error.py --samples evaluation_output/cw7_stage2_samples/samples_val.npz \
  --labels unseen-val --split data/split_sync.json --output-dir eda_output/cw7/stage2_peak_error >> runs/cw7_stage2.log 2>&1
log "stage2 done"
python3 scripts/mixture_decoder_analysis.py --checkpoint checkpoints/cw7/final/best_mixture_decoder.pth \
  --output-dir eda_output/cw7/analysis > runs/cw7_analysis.log 2>&1
log "analysis done"
echo ALL_DONE >> "$L"
