#!/bin/bash
# Final evaluation (protocol in EXPERIMENTS_CARDIOWAVE.md, "Final test evaluation — declaration").
# Phase A: matched guidance scales on VALIDATION (cfg 0-3) for oracle, pooled, CW-7; scale per variant by the fixed rule.
# Phase B: TEST, once per variant, at its pre-chosen scale (+ cfg 0).
set -euo pipefail
source /nfs/studenti/jad_mahmoud/venv/bin/activate
cd /nfs/studenti/jad_mahmoud/progetti
L=runs/final_test.log; O=eda_output/final_test; mkdir -p $O
log() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
GEN=checkpoints/cw4b_sync/best_diffusion.pth
EV="--windows-per-subject 20 --ddim-steps 50 --seed 42 --save-samples"
peak() { python3 scripts/cw4b_peak_error.py --samples "$1" --labels "$2" --split data/split_sync.json --output-dir "$3" >> "$L" 2>&1; }

log "phase A start"
python3 -m src.main_eval_diffusion --data-dir ../dati/processed_cardio_sync_yhat --checkpoint $GEN --output-dir evaluation_output/final_val_oracle --splits val --cfg-scales 0.0 1.0 2.0 3.0 $EV >> "$L" 2>&1
peak evaluation_output/final_val_oracle/samples_val.npz unseen-val $O/val_oracle
python3 -m src.main_eval_diffusion --data-dir ../dati/processed_cardio_sync_pooled --checkpoint $GEN --output-dir evaluation_output/final_val_pooled --splits val --cfg-scales 0.0 1.0 2.0 3.0 $EV >> "$L" 2>&1
peak evaluation_output/final_val_pooled/samples_val.npz unseen-val $O/val_pooled
mkdir -p $O/val_cw7 && cp eda_output/cw7/stage2_peak_error/peak_error.json $O/val_cw7/peak_error.json
python3 - <<'PY' >> "$L" 2>&1
import json, numpy as np
O = "eda_output/final_test"
val = json.load(open("data/split_sync.json"))["val"]
choice = {}
for v in ("oracle", "pooled", "cw7"):
    P = json.load(open(f"{O}/val_{v}/peak_error.json"))["by_subject"]
    agg = {c: float(np.median([P[f"unseen-val|{s}|cfg{c}"]["median_abs_ms"] for s in val])) for c in ("1.0", "2.0", "3.0")}
    best = min(agg.values())
    choice[v] = {"cfg": sorted(c for c, x in agg.items() if x == best)[0], "val_median_of_medians": agg}
json.dump(choice, open(f"{O}/cfg_choice.json", "w"), indent=2)
print("CFG CHOICE", choice)
PY
log "phase A done"

cfg() { python3 -c "import json;print(json.load(open('$O/cfg_choice.json'))['$1']['cfg'])"; }
log "phase B (TEST) start"
python3 -m src.main_eval_diffusion --data-dir ../dati/processed_cardio_sync_yhat --checkpoint $GEN --output-dir evaluation_output/final_test_oracle --splits test --cfg-scales 0.0 $(cfg oracle) $EV >> "$L" 2>&1
peak evaluation_output/final_test_oracle/samples_test.npz unseen-test $O/test_oracle
COMMON="--data-dir ../dati/processed_cardio_sync --yhat-dir ../dati/processed_cardio_sync_yhat --split-file data/split_sync.json --eval-windows ../dati/cw5_sync/eval_windows.json --params-dir ../dati/cw5_sync/oracle_params --set test"
python3 -m src.evaluation.make_encoder_condition $COMMON --method pooled --pooled-npz eda_output/pooled_decoder/pooled_decoder.npz --output-dir ../dati/processed_cardio_sync_pooled_test >> "$L" 2>&1
python3 -m src.main_eval_diffusion --data-dir ../dati/processed_cardio_sync_pooled_test --checkpoint $GEN --output-dir evaluation_output/final_test_pooled --splits val --cfg-scales 0.0 $(cfg pooled) $EV >> "$L" 2>&1
peak evaluation_output/final_test_pooled/samples_val.npz unseen-test $O/test_pooled
python3 -m src.evaluation.make_encoder_condition $COMMON --method mixture --mixture-checkpoint checkpoints/cw7/final/best_mixture_decoder.pth --output-dir ../dati/processed_cardio_sync_cw7_test >> "$L" 2>&1
python3 -m src.main_eval_diffusion --data-dir ../dati/processed_cardio_sync_cw7_test --checkpoint $GEN --output-dir evaluation_output/final_test_cw7 --splits val --cfg-scales 0.0 $(cfg cw7) $EV >> "$L" 2>&1
peak evaluation_output/final_test_cw7/samples_val.npz unseen-test $O/test_cw7
log "phase B done"
echo ALL_DONE >> "$L"
