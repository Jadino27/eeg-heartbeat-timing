#!/bin/bash
# Activity 2: LOSO ensemble (spec docs/superpowers/specs/2026-10-25-loso-ensemble-design.md).
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # 8 single-threaded eval workers on 8 cores
L=runs/loso.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
log start
python3 scripts/loso_ensemble.py --stage stats >> runs/loso_stats.log 2>&1; log "stats done"
python3 scripts/loso_ensemble.py --stage solve >> runs/loso_solve.log 2>&1; log "solve done"
python3 scripts/loso_ensemble.py --stage eval --out-dir eda_output/loso >> runs/loso_eval.log 2>&1; log "eval done"
echo ALL_DONE >> "$L"
