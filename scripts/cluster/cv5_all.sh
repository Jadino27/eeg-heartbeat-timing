#!/bin/bash
# Subject-wise CV driver: folds/data once, then folds 0..4 sequentially (spec 2026-10-23).
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/cv5.log; mkdir -p runs/cv5
echo "$(date -u +%FT%TZ) start" >> "$L"
[ -f data/cv5_folds.json ] || python3 scripts/cv5_folds.py --out data/cv5_folds.json >> "$L" 2>&1
[ -f ../dati/cv5/build_log.json ] || python3 scripts/cv5_build_data.py --folds data/cv5_folds.json >> "$L" 2>&1
for K in 0 1 2 3 4; do
  grep -q "fold$K DONE" "$L" || bash scripts/cluster/cv5_fold.sh $K
done
echo ALL_DONE >> "$L"
