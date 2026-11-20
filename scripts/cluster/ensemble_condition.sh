#!/bin/bash
# Ensemble condition for the generator (option 1; pre-registration in EXPERIMENTS_CARDIOWAVE.md): mean of the tracked
# ŷ′ of the 5 inner arm-A CW-7 models as the condition of each fold's existing generator, CV generation settings.
# Writes only to NEW folders: ../dati/ensemble_cond, eda_output/ensemble_cond, evaluation_output/ensemble_cond,
# runs/ensemble_cond*.
# Usage: bash scripts/cluster/ensemble_condition.sh   (from progetti/)
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/ensemble_cond.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
log start
for K in 0 1 2 3 4; do
  grep -q "fold$K DONE" "$L" && continue
  CD=../dati/ensemble_cond/fold$K; O=eda_output/ensemble_cond/fold$K; E=evaluation_output/ensemble_cond/fold$K
  R=runs/ensemble_cond/fold$K; G=checkpoints/cv5/fold$K/gen/best_diffusion.pth
  mkdir -p $CD $O $E $R
  [ -f $CD/condition_log.json ] || python3 scripts/ensemble_condition.py --fold $K --output-dir $CD > $R/cond.log 2>&1
  log "fold$K condition done (final-model check passed)"
  [ -f $E/samples_val.npz ] || python3 -m src.main_eval_diffusion --data-dir $CD --checkpoint $G \
    --output-dir $E --splits val --cfg-scales 0.0 1.0 2.0 3.0 --windows-per-subject 20 --ddim-steps 50 --seed 42 \
    --window-seed-mode sid --save-samples > $R/eval.log 2>&1
  python3 scripts/cw4b_peak_error.py --samples $E/samples_val.npz --labels cv-test --split data/split_sync.json \
    --output-dir $O >> $R/eval.log 2>&1
  echo "fold$K DONE" >> "$L"
done
echo ALL_DONE >> "$L"
