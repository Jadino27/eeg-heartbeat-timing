#!/bin/bash
# CW-7 improvement 3: multi-sample consensus at inference, VALIDATION only (pre-registration in EXPERIMENTS_CARDIOWAVE.md).
# Seed-42 runs already exist; generates 4 more noise realisations (cfg 0, 3) per variant, then consensus + peak error.
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/consensus.log; O=eda_output/consensus; mkdir -p $O
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
GEN=checkpoints/cw4b_sync/best_diffusion.pth
peak() { python3 scripts/cw4b_peak_error.py --samples "$1" --labels unseen-val --split data/split_sync.json --output-dir "$2" >> "$L" 2>&1; }
declare -A DATA=([cw7]=../dati/processed_cardio_sync_cw7 [pooled]=../dati/processed_cardio_sync_pooled [oracle]=../dati/processed_cardio_sync_yhat)
declare -A BASE=([cw7]=evaluation_output/cw7_stage2_samples [pooled]=evaluation_output/final_val_pooled [oracle]=evaluation_output/final_val_oracle)

for v in cw7 pooled oracle; do
  S=(${BASE[$v]}/samples_val.npz)
  peak ${S[0]} $O/$v/seed0
  for k in 1 2 3 4; do
    D=evaluation_output/consensus_${v}_k$k
    if [ ! -f $D/samples_val.npz ]; then
      log "$v k=$k generate"
      python3 -m src.main_eval_diffusion --data-dir ${DATA[$v]} --checkpoint $GEN --output-dir $D --splits val \
        --cfg-scales 0.0 3.0 --windows-per-subject 20 --ddim-steps 50 --seed 42 --noise-seed $((42 + k * 10000000)) \
        --save-samples >> "$L" 2>&1
    fi
    S+=($D/samples_val.npz)
    peak $D/samples_val.npz $O/$v/seed$k
  done
  for m in mean median; do
    for n in 3 5; do
      C=evaluation_output/consensus_${v}_${m}_N$n/samples_val.npz
      python3 scripts/consensus_samples.py --method $m --cfgs 0.0 3.0 --samples "${S[@]:0:$n}" --output $C >> "$L" 2>&1
      peak $C $O/$v/${m}_N$n
    done
  done
  log "$v done"
done
echo ALL_DONE >> "$L"
