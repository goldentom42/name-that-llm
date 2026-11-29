#!/usr/bin/env bash
# Gemma-2-9B (first 24 layers): 5-fold mixing with public passages in the host's request format added.
# Same recipe as scripts/run_gemma2_9b_l24_nopool_folds.sh (pool adapter models/gemma-2-9b-L24-lora-full-x continued on
# the other 4 folds' train.csv rows x5, no pool rows, one pass at lr 3e-5), plus data/ext/matched_rows_v1.parquet
# (src/build_matched_rows.py: 5,962 passages for gemini-3.7-flash, gemini-3.8-flash, glm-5.3, glm-5.3-flash, kimi-k3
# and qwen3.8-max, about 1,000 each) added once to every fold's training set, and --balance: class weights so that
# every class has the same total loss weight (the added rows cover six classes only).
# The reference is the same run without the added rows: oof_mix_gemma-2-9b-L24-x-nopool_full.npy, 0.6345
# (.619 .641 .635 .639 .639). Note: the reference had no --balance (it needs none: 600 rows per class).
# 16,757 rows per fold, 1,048 steps; at 1.5 s per step about 26 min per fold, 2.3 to 2.5 h in all.
#
# Out-of-fold predictions in oof_mix_gemma-2-9b-L24-x-nopool-matched_full.npy (and _half.npy); each fold's adapter and
# predictions in models/gemma-2-9b-L24-lora-mix-x-nopool-matched-fold<k>/; evaluations appended to logs/qwen_mix.jsonl.
# Safe to rerun after a crash: finished folds are skipped (--save_folds).
#
#   nohup setsid scripts/run_gemma2_9b_l24_matched_folds.sh > logs/gemma2_9b_l24_matched_folds.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BASE=models/gemma-2-9b
POOL_ADAPTER=models/gemma-2-9b-L24-lora-full-x
MATCHED=data/ext/matched_rows_v1.parquet

[ -f "$BASE/config.json" ] || { echo "missing $BASE/config.json"; exit 1; }
[ -s "$POOL_ADAPTER/adapter_model.safetensors" ] || { echo "missing pool adapter $POOL_ADAPTER"; exit 1; }
[ -s "val_$(basename $POOL_ADAPTER).npy" ] || { echo "missing val_$(basename $POOL_ADAPTER).npy (read by qwen_mix_folds.py)"; exit 1; }
[ -s "$MATCHED" ] || { echo "missing $MATCHED: run src/build_matched_rows.py"; exit 1; }

$PY src/sensor_log.py logs/sensors_gemma2_9b_l24_matched_folds.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Gemma-2-9B L24 mixing, no pool rows, matched rows added, 5 folds: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base $BASE --keep_layers 24 --adapter $POOL_ADAPTER \
    --folds 5 --save_folds --repeat 5 --pool_rows 0 --lr 3e-5 --matched $MATCHED --balance --tag=-x-nopool-matched
echo "== done $(date '+%F %T')"
