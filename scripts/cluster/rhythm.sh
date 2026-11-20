#!/bin/bash
# Rhythm tracker (spec docs/superpowers/specs/2026-10-18-rhythm-tracker-design.md; pre-registration in
# EXPERIMENTS_CARDIOWAVE.md). VALIDATION only; the test stays closed.
# cross-fitted ŷ → fit (early stop) → condition (tracker; comb if its CV gain >= 1 pp) → step 1 →
# CW-4b-sync generator cfg 0–3 → peak error → decision.
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/rhythm.log; O=eda_output/rhythm; mkdir -p $O runs/rhythm
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
GEN=checkpoints/cw4b_sync/best_diffusion.pth
YH=../dati/cw7_crossfit_yhat

log "start"
[ -f $YH/crossfit_log.json ] || python3 scripts/crossfit_yhat_train.py --out-dir $YH > runs/rhythm/crossfit.log 2>&1
log "crossfit ŷ done"
st=0
python3 scripts/rhythm_tracker_fit.py --yhat-dir $YH --out $O/fit.json > runs/rhythm/fit.log 2>&1 || st=$?
tail -3 runs/rhythm/fit.log >> "$L"
if [ $st -eq 2 ]; then log "NO-GO: tracker CV gain < 1 pp"; echo ALL_DONE >> "$L"; exit 0; fi
if [ $st -ne 0 ]; then log "fit failed (status $st)"; echo ALL_DONE_FAIL >> "$L"; exit 1; fi

COND="--data-dir ../dati/processed_cardio_sync --yhat-dir ../dati/processed_cardio_sync_yhat --split-file data/split_sync.json \
  --eval-windows ../dati/cw5_sync/eval_windows.json --params-dir ../dati/cw5_sync/oracle_params --set val --method mixture \
  --mixture-checkpoint checkpoints/cw7/final/best_mixture_decoder.pth --rhythm-params $O/fit.json \
  --check-against ../dati/processed_cardio_sync_cw7"
variants="tracker"
COMB_GO=$(python3 -c "import json;print(json.load(open('$O/fit.json'))['comb']['go'])")
[ "$COMB_GO" = "True" ] && variants="tracker comb"
for v in $variants; do
  D=../dati/processed_cardio_sync_rhythm; [ $v = comb ] && D=${D}_comb
  [ -f $D/condition_log.json ] || python3 -m src.evaluation.make_encoder_condition $COND --rhythm-kind $v --output-dir $D \
    > runs/rhythm/condition_$v.log 2>&1
  log "condition $v done"
done
python3 scripts/rhythm_step1.py --variants cw7=../dati/processed_cardio_sync_cw7 tracker=../dati/processed_cardio_sync_rhythm \
  comb=../dati/processed_cardio_sync_rhythm_comb --out $O/step1.json >> "$L" 2>&1
for v in $variants; do
  D=../dati/processed_cardio_sync_rhythm; [ $v = comb ] && D=${D}_comb
  E=evaluation_output/rhythm_${v}_stage2
  [ -f $E/samples_val.npz ] || python3 -m src.main_eval_diffusion --data-dir $D --checkpoint $GEN --output-dir $E --splits val \
    --cfg-scales 0.0 1.0 2.0 3.0 --windows-per-subject 20 --ddim-steps 50 --seed 42 --save-samples > runs/rhythm/stage2_$v.log 2>&1
  python3 scripts/cw4b_peak_error.py --samples $E/samples_val.npz --labels unseen-val --split data/split_sync.json \
    --output-dir $O/${v}_peak_error >> runs/rhythm/stage2_$v.log 2>&1
  python3 scripts/cw7_peak_decision.py --new-samples $E/samples_val.npz --new-peak $O/${v}_peak_error/peak_error.json \
    --out $O/decision_$v.json >> "$L" 2>&1
  log "decision $v done"
done
echo ALL_DONE >> "$L"
