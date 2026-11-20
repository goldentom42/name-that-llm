#!/usr/bin/env bash
# 5-fold mixing of the Qwen3-8B-Base pool adapter after its second pool epoch (models/Qwen3-8B-Base-lora-full-ep2,
# 61.76% on train.csv vs 60.10% after epoch 1), with exactly the settings of the epoch-1 5-fold run (61.09% CV):
# pool + train.csv x5, grouped by prompt, 20k pool rows, lr 3e-5, same folds. About 6h10 on the RTX 3090.
# Outputs: oof_mix_Qwen3-8B-Base-ep2-5fold_{half,full}.npy, logs/qwen_mix.jsonl, one adapter per fold in
# models/Qwen3-8B-Base-lora-mix-ep2-5fold-fold<k>/. Safe to rerun after a crash: finished folds are skipped.
#
#   nohup setsid scripts/run_qwen3_8b_ep2_folds.sh > logs/qwen3_8b_ep2_folds.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_qwen3_8b_ep2_folds.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen3-8B epoch-2 5-fold mixing: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base Qwen/Qwen3-8B-Base --adapter models/Qwen3-8B-Base-lora-full-ep2 \
    --folds 5 --save_folds --repeat 5 --pool_rows 20000 --lr 3e-5 --tag=-ep2-5fold
echo "== Qwen3-8B epoch-2 5-fold mixing: all done $(date '+%F %T')"
