#!/bin/bash
# CW-7 improvement 1: R-peak localisation loss (spec docs/superpowers/specs/2026-10-18-cw7-peak-localisation-loss-design.md,
# pre-registration in EXPERIMENTS_CARDIOWAVE.md). VALIDATION only; the test stays closed.
# CV grid λ ∈ {0, 0.1, 0.3, 1} × 5 folds (K=4, early stopping on the ŷ peak score) → λ* → final model on the 45
# training subjects → condition (val) → CW-4b-sync generator cfg 0–3 → peak error → decision.
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/cw7_peak.log; O=eda_output/cw7_peak; mkdir -p $O runs/cw7_peak
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
COMMON="--data-dir ../dati/processed_cardio_sync --split-file data/split_sync.json \
  --crossfit ../dati/processed_cardio_sync_pooledcf/crossfit_decoders.npz --fits-dir eda_output/bcg_atlas_sync/fits \
  --K 4 --select-by peak"

log "CV start"
for lam in 0 0.1 0.3 1; do
  for f in 0 1 2 3 4; do
    D=checkpoints/cw7_peak/l${lam}_f$f
    if [ -f $D/heldout.json ]; then continue; fi
    log "train λ=$lam fold=$f"
    python3 -m src.main_mixture_decoder $COMMON --fold $f --peak-weight $lam \
      --logdir runs/cw7_peak/l${lam}_f$f --checkpoint-dir $D > runs/cw7_peak/l${lam}_f$f.log 2>&1
  done
done
set +e
python3 scripts/peak_loss_cv.py --out $O/cv.json >> "$L" 2>&1; st=$?
set -e
if [ $st -eq 2 ]; then log "NO-GO: λ*=0"; echo ALL_DONE >> "$L"; exit 0; fi
if [ $st -ne 0 ]; then log "CV failed (status $st)"; exit 1; fi
LAM=$(python3 -c "import json;print('%g' % json.load(open('$O/cv.json'))['choice'])")
log "CV done, λ*=$LAM; final"
[ -f checkpoints/cw7_peak/final/summary.json ] || python3 -m src.main_mixture_decoder $COMMON --peak-weight $LAM \
  --logdir runs/cw7_peak/final --checkpoint-dir checkpoints/cw7_peak/final > runs/cw7_peak/final.log 2>&1
[ -f ../dati/processed_cardio_sync_cw7peak/condition_log.json ] || python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync --yhat-dir ../dati/processed_cardio_sync_yhat \
  --split-file data/split_sync.json --eval-windows ../dati/cw5_sync/eval_windows.json --params-dir ../dati/cw5_sync/oracle_params \
  --set val --method mixture --mixture-checkpoint checkpoints/cw7_peak/final/best_mixture_decoder.pth \
  --output-dir ../dati/processed_cardio_sync_cw7peak > runs/cw7_peak/condition.log 2>&1
log "condition done"
[ -f evaluation_output/cw7_peak_stage2/samples_val.npz ] || python3 -m src.main_eval_diffusion --data-dir ../dati/processed_cardio_sync_cw7peak --checkpoint checkpoints/cw4b_sync/best_diffusion.pth \
  --output-dir evaluation_output/cw7_peak_stage2 --splits val --cfg-scales 0.0 1.0 2.0 3.0 \
  --windows-per-subject 20 --ddim-steps 50 --seed 42 --save-samples > runs/cw7_peak/stage2.log 2>&1
python3 scripts/cw4b_peak_error.py --samples evaluation_output/cw7_peak_stage2/samples_val.npz \
  --labels unseen-val --split data/split_sync.json --output-dir $O/stage2_peak_error >> runs/cw7_peak/stage2.log 2>&1
python3 scripts/cw7_peak_decision.py --new-samples evaluation_output/cw7_peak_stage2/samples_val.npz \
  --new-peak $O/stage2_peak_error/peak_error.json --out $O/decision.json >> "$L" 2>&1
log "decision done"
echo ALL_DONE >> "$L"
