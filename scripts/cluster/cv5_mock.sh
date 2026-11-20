#!/bin/bash
# Mock run of the steps NOT covered by cv5_smoke.sh, on fold 0 arm B, with short trainings into *_mock paths:
# 5 inner CW-7 folds + final, crossfit_yhat_train, rhythm_tracker_fit on a fold split, tracker condition on test,
# generation with the smoke-size generator, peak error. Delete *_mock afterwards.
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
D=../dati/cv5/fold0; S=$D/split_B.json; M=../dati/cv5/mock; C=checkpoints/cv5_mock; O=eda_output/cv5_mock
mkdir -p $M $C $O
t0=$(date +%s); step() { echo "$(( $(date +%s) - t0 )) s: $*"; }
python3 scripts/cv5_crossfit.py --split $S --out $M/crossfit_B.npz; step crossfit
SHORT="--steps 60 --eval-every 30 --warmup-steps 10"
for i in 0 1 2 3 4; do
  python3 -m src.main_mixture_decoder --data-dir ../dati/processed_cardio_sync --split-file $S --crossfit $M/crossfit_B.npz \
    --fits-dir eda_output/bcg_atlas_sync/fits --K 4 --fold $i $SHORT --logdir runs/cv5_mock/f$i --checkpoint-dir $C/K4_s0_f$i \
    2>&1 | grep -v NVML | tail -1 | cut -c1-120
done
python3 -m src.main_mixture_decoder --data-dir ../dati/processed_cardio_sync --split-file $S --crossfit $M/crossfit_B.npz \
  --fits-dir eda_output/bcg_atlas_sync/fits --K 4 $SHORT --logdir runs/cv5_mock/final --checkpoint-dir $C/final 2>&1 | grep -v NVML | tail -1 | cut -c1-120
ls $C/final/summary.json; step cw7
python3 scripts/crossfit_yhat_train.py --cv-root $C --crossfit $M/crossfit_B.npz --out-dir $M/yhat_cf 2>&1 | grep -v NVML | tail -1; step crossfit_yhat
st=0
python3 scripts/rhythm_tracker_fit.py --yhat-dir $M/yhat_cf --split $S --crossfit $M/crossfit_B.npz --out $O/fit.json 2>&1 | tail -3 || st=$?
python3 -c "import json;d=json.load(open('$O/fit.json'));print('tracker final', d['tracker']['final'], 'cv', d['tracker']['cv_gain_pp'])"; step tracker
for V in cw7 trk; do
  EXTRA=""; [ $V = trk ] && EXTRA="--rhythm-params $O/fit.json --rhythm-kind tracker"
  python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync --yhat-dir ../dati/cv5/last30 \
    --split-file $S --set test --params-dir ../dati/cw5_sync/oracle_params --method mixture \
    --mixture-checkpoint $C/final/best_mixture_decoder.pth $EXTRA --output-dir $M/cond_$V 2>&1 | grep -v NVML | tail -1
done
step conditions
python3 -m src.main_diffusion --data-dir $D/gen --eeg-channels 1 --concat-cond --t-high-frac 0.5 --t-high-min 900 --logdir runs/cv5_mock/gen \
  --checkpoint-dir $C/gen --epochs 1 --patience 30 --batch-size 32 --lr 1e-4 --weight-decay 1e-2 --diffusion-T 1000 \
  --cfg-drop-prob 0.3 --ddim-steps 50 --cfg-scale 1.0 --ema-decay 0.9999 --warmup-steps 1000 --val-samples 4 --batches-per-epoch 5 \
  --prediction-type v --clamp-range 10.0 2>&1 | grep -v NVML | tail -1
for V in cw7 trk; do
  python3 -m src.main_eval_diffusion --data-dir $M/cond_$V --checkpoint $C/gen/best_diffusion.pth --output-dir evaluation_output/cv5_mock/$V \
    --splits val --cfg-scales 0.0 1.0 2.0 3.0 --windows-per-subject 2 --ddim-steps 10 --seed 42 --window-seed-mode sid --save-samples \
    2>&1 | grep -v NVML | tail -1
  python3 scripts/cw4b_peak_error.py --samples evaluation_output/cv5_mock/$V/samples_val.npz --labels cv-test --split data/split_sync.json \
    --output-dir $O/$V > /dev/null
  python3 -c "import json;d=json.load(open('$O/$V/peak_error.json'))['by_subject'];print('$V', len(d), 'rows; cfg keys', sorted({k.split('|')[2] for k in d}))"
done
step generation_peak
echo MOCK_OK
