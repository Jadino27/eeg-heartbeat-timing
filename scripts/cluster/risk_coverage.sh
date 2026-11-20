#!/bin/bash
# Risk–coverage curves (spec docs/superpowers/specs/2026-10-26-risk-coverage-design.md), then a regression re-run of the
# vote-threshold sweep with the refactored vote (must pass its reproduction check and give an identical results.json).
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=runs/risk_coverage.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
trap 'log "FAILED at line $LINENO"; echo ALL_DONE_FAIL >> "$L"' ERR
log start
python3 scripts/risk_coverage.py --stage curves >> runs/risk_coverage_curves.log 2>&1; log "curves done"
python3 scripts/vote_sensitivity.py --stage sweep --out-dir eda_output/vote_sensitivity_regression >> runs/risk_coverage_regression.log 2>&1
for k in cw7 linear; do
  cmp eda_output/vote_sensitivity/$k/results.json eda_output/vote_sensitivity_regression/$k/results.json
done
log "regression identical"
echo ALL_DONE >> "$L"
