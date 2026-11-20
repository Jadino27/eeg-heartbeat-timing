#!/bin/bash
# Smoke test of the CV pipeline on fold 0 (short runs into *_smoke paths; delete them afterwards).
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
D=../dati/cv5/fold0; S=$D/split_A.json
t0=$(date +%s); step() { echo "$(( $(date +%s) - t0 )) s: $*"; }
python3 scripts/cv5_crossfit.py --split $S --out ../dati/cv5/smoke_crossfit.npz; step crossfit
python3 -m src.main_mixture_decoder --data-dir ../dati/processed_cardio_sync --split-file $S --crossfit ../dati/cv5/smoke_crossfit.npz \
  --fits-dir eda_output/bcg_atlas_sync/fits --K 4 --fold 0 --steps 60 --eval-every 30 --warmup-steps 10 \
  --logdir runs/cv5_smoke/cw7 --checkpoint-dir checkpoints/cv5_smoke/K4_s0_f0 2>&1 | grep -v NVML | tail -1; step cw7
python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync --yhat-dir ../dati/cv5/last30 --split-file $S \
  --set test --params-dir ../dati/cw5_sync/oracle_params --method mixture \
  --mixture-checkpoint checkpoints/cv5_smoke/K4_s0_f0/best_mixture_decoder.pth --output-dir ../dati/cv5/smoke_cond 2>&1 | grep -v NVML | tail -1; step condition
python3 -m src.main_diffusion --data-dir $D/gen --eeg-channels 1 --concat-cond --t-high-frac 0.5 --t-high-min 900 --logdir runs/cv5_smoke/gen \
  --checkpoint-dir checkpoints/cv5_smoke/gen --epochs 1 --patience 30 --batch-size 32 --lr 1e-4 --weight-decay 1e-2 --diffusion-T 1000 \
  --cfg-drop-prob 0.3 --ddim-steps 50 --cfg-scale 1.0 --ema-decay 0.9999 --warmup-steps 1000 --val-samples 4 --batches-per-epoch 5 \
  --prediction-type v --clamp-range 10.0 2>&1 | grep -v NVML | tail -1; step generator
ls checkpoints/cv5_smoke/gen
python3 -m src.main_eval_diffusion --data-dir ../dati/cv5/smoke_cond --checkpoint checkpoints/cv5_smoke/gen/best_diffusion.pth \
  --output-dir evaluation_output/cv5_smoke --splits val --cfg-scales 0.0 1.0 --windows-per-subject 2 --ddim-steps 10 --seed 42 \
  --window-seed-mode sid --save-samples 2>&1 | grep -v NVML | tail -1; step generation
python3 scripts/cw4b_peak_error.py --samples evaluation_output/cv5_smoke/samples_val.npz --labels cv-test --split data/split_sync.json \
  --output-dir evaluation_output/cv5_smoke/pe > /dev/null; step peak
python3 -c "import json;d=json.load(open('evaluation_output/cv5_smoke/pe/peak_error.json'))['by_subject'];print(len(d), sorted(d)[:2])"
echo SMOKE_OK
