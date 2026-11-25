#!/usr/bin/env bash
# Llama-3.1-8B (first 24 layers): 5-fold cross-validation of the full-train recipe (scripts/run_llama31_8b_l24_final.sh).
# For each of the 5 prompt folds (GroupKFold by prompt_id, the standard split), the pool adapter
# (models/Llama-3.1-8B-L24-lora-full-x, 61.69% on train.csv) is continued on the other 4 folds' train.csv rows x5
# without pool rows, one pass at lr 3e-5 (675 steps), then predicts the held fold. Same recipe as Gemma-2-9B's
# (scripts/run_gemma2_9b_l24_nopool_folds.sh: 62.39% pool only -> 63.47%, 92 min for the 5 folds).
# The full-train fit of this model took 23 min for 844 steps (Gemma 22 min): expect about 95 min here.
#
# Out-of-fold predictions in oof_mix_Llama-3.1-8B-L24-x-nopool_full.npy (and _half.npy at mid-schedule), comparable
# with val_Llama-3.1-8B-L24-lora-full-x.npy; each fold's adapter and predictions in
# models/Llama-3.1-8B-L24-lora-mix-x-nopool-fold<k>/; evaluations appended to logs/qwen_mix.jsonl.
# Safe to rerun after a crash: finished folds are skipped (--save_folds).
#
#   nohup setsid scripts/run_llama31_8b_l24_nopool_folds.sh > logs/llama31_8b_l24_nopool_folds.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BASE=models/Llama-3.1-8B
POOL_ADAPTER=models/Llama-3.1-8B-L24-lora-full-x

[ -f "$BASE/config.json" ] || { echo "missing $BASE/config.json"; exit 1; }
[ -s "$POOL_ADAPTER/adapter_model.safetensors" ] || { echo "missing pool adapter $POOL_ADAPTER"; exit 1; }
[ -s "val_$(basename $POOL_ADAPTER).npy" ] || { echo "missing val_$(basename $POOL_ADAPTER).npy (read by qwen_mix_folds.py)"; exit 1; }

$PY src/sensor_log.py logs/sensors_llama31_8b_l24_nopool_folds.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Llama-3.1-8B L24 mixing, no pool rows, 5 folds: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base $BASE --keep_layers 24 --adapter $POOL_ADAPTER \
    --folds 5 --save_folds --repeat 5 --pool_rows 0 --lr 3e-5 --tag=-x-nopool
echo "== done $(date '+%F %T')"
