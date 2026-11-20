#!/bin/bash
# Vote-threshold sensitivity (spec docs/superpowers/specs/2026-10-26-vote-threshold-sensitivity-design.md):
# beat cache (CW-7 ~minutes, linear ~1-2 h) then the (tau, k) sweep with the exact reproduction check.
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # 8 single-threaded workers on 8 cores
L=runs/vote_sensitivity.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
log start
python3 scripts/vote_sensitivity.py --stage cache >> runs/vote_sensitivity_cache.log 2>&1; log "cache done"
python3 scripts/vote_sensitivity.py --stage sweep --out-dir eda_output/vote_sensitivity >> runs/vote_sensitivity_sweep.log 2>&1
log "sweep done"
echo ALL_DONE >> "$L"
