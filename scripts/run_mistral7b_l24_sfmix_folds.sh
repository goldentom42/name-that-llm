#!/usr/bin/env bash
# Mistral-7B-v0.3 (first 24 layers): 5-fold mixing on train.csv with schedule-free AdamW (qwen_mix_folds.py --opt sf).
# As scripts/run_mistral7b_l24_nopool_folds.sh (pool adapter models/Mistral-7B-v0.3-L24-lora-full-sf, 0.6195 on
# train.csv, continued on the other 4 folds' train.csv rows x5 without pool rows, lr 3e-5, 675 steps, then predicts
# the held fold) but with the optimizer of the pool epoch in place of AdamW + cosine: lr 3e-5 constant after 33
# warm-up steps, predictions and saved adapters on the averaged weights.
# Why: with AdamW + cosine the first two folds gave no gain (fold 0 0.600 -> 0.600, fold 1 0.622 -> 0.591, 0.552 and
# 0.569 at mid-fit); that run was stopped. Its folds are in ...-lora-mix-sf-nopool-fold{0,1} and are not reused here.
# Expected duration: about 1h45 (20 min per fold measured with AdamW).
#
# Out-of-fold predictions in oof_mix_Mistral-7B-v0.3-L24-sfmix-nopool_full.npy (and _half.npy at mid-fit); each
# fold's adapter and predictions in models/Mistral-7B-v0.3-L24-lora-mix-sfmix-nopool-fold<k>/; evaluations appended
# to logs/qwen_mix.jsonl. Safe to rerun after a crash: finished folds are skipped (--save_folds).
#
# Run 2026-11-27 08:43-10:30 (107 min): OOF 0.6147 (pool-only 0.6195); folds 0.602 0.585 0.637 0.615 0.635.
#
#   nohup setsid scripts/run_mistral7b_l24_sfmix_folds.sh > logs/mistral7b_l24_sfmix_folds.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BASE=models/Mistral-7B-v0.3
POOL_ADAPTER=models/Mistral-7B-v0.3-L24-lora-full-sf

[ -f "$BASE/config.json" ] || { echo "missing $BASE/config.json"; exit 1; }
[ -s "$POOL_ADAPTER/adapter_model.safetensors" ] || { echo "missing pool adapter $POOL_ADAPTER"; exit 1; }
[ -s "val_$(basename $POOL_ADAPTER).npy" ] || { echo "missing val_$(basename $POOL_ADAPTER).npy (read by qwen_mix_folds.py)"; exit 1; }

$PY src/sensor_log.py logs/sensors_mistral7b_l24_sfmix_folds.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Mistral-7B-v0.3 L24 mixing with schedule-free AdamW, no pool rows, 5 folds: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base $BASE --keep_layers 24 --adapter $POOL_ADAPTER \
    --folds 5 --save_folds --repeat 5 --pool_rows 0 --lr 3e-5 --opt sf --tag=-sfmix-nopool
echo "== done $(date '+%F %T')"
