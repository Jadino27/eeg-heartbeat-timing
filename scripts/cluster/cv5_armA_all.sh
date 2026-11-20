#!/bin/bash
# Missing cell of the 2x2 (trained on the included subjects, measured on all subjects): arm A's final CW-7 and tracker
# applied to the excluded test subjects of each fold, with the shared fold generator. Nothing is retrained. The included
# test subjects are not regenerated: their arm A conditions were checked bit-identical (fold 0, 2026-10-26) and their
# results already exist (fold{k}/A); cv5_summary.py merges the two.
# Usage: bash scripts/cluster/cv5_armA_all.sh   (from progetti/, after cv5_all.sh)
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/cv5_armA_all.log
trap 'echo "$(date -u +%FT%TZ) FAILED at line $LINENO" >> $L; echo ALL_DONE_FAIL >> $L' ERR
for K in 0 1 2 3 4; do
  D=../dati/cv5/fold$K; C=checkpoints/cv5/fold$K; O=eda_output/cv5/fold$K/Aall; E=evaluation_output/cv5/fold$K/Aall
  R=runs/cv5/fold$K
  mkdir -p $O $E
  python3 -c "import json; s = json.load(open('$D/split_B.json')); a = set(json.load(open('$D/split_A.json'))['test']); \
s['test'] = [x for x in s['test'] if x not in a]; json.dump(s, open('$D/split_Aexc.json', 'w'), indent=2)"
  for V in cw7 trk; do
    CD=$D/cond_Aall_$V
    EXTRA=""; [ $V = trk ] && EXTRA="--rhythm-params eda_output/cv5/fold$K/A/fit.json --rhythm-kind tracker"
    [ -f $CD/condition_log.json ] || python3 -m src.evaluation.make_encoder_condition --data-dir ../dati/processed_cardio_sync \
      --yhat-dir ../dati/cv5/last30 --split-file $D/split_Aexc.json --set test --params-dir ../dati/cw5_sync/oracle_params \
      --method mixture --mixture-checkpoint $C/A/final/best_mixture_decoder.pth $EXTRA --output-dir $CD \
      > $R/cond_Aall_$V.log 2>&1
    [ -f $E/$V/samples_val.npz ] || python3 -m src.main_eval_diffusion --data-dir $CD --checkpoint $C/gen/best_diffusion.pth \
      --output-dir $E/$V --splits val --cfg-scales 0.0 1.0 2.0 3.0 --windows-per-subject 20 --ddim-steps 50 --seed 42 \
      --window-seed-mode sid --save-samples > $R/eval_Aall_$V.log 2>&1
    python3 scripts/cw4b_peak_error.py --samples $E/$V/samples_val.npz --labels cv-test --split data/split_sync.json \
      --output-dir $O/$V >> $R/eval_Aall_$V.log 2>&1
  done
  echo "$(date -u +%FT%TZ) fold$K DONE" >> $L
done
echo ALL_DONE >> $L
