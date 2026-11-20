#!/bin/bash
# Follow-up Experiment 2 (spec docs/superpowers/specs/2026-10-30-followups-linear-tracker-and-vote69.md): the Activity 2b
# CW-7 vote on all 69 CV subjects. New folders only: ../dati/cv5_vote69, eda_output/cv5_vote69, runs/cv5_vote69.log.
# Usage: bash scripts/cluster/cv5_vote69.sh   (from progetti/)
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # 8 single-threaded workers on 8 cores
L=runs/cv5_vote69.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
log start
python3 scripts/cv5_vote69.py --out-dir eda_output/cv5_vote69 --recheck-yhat 2>&1 | tee -a runs/cv5_vote69_run.log
log done
echo ALL_DONE >> "$L"
