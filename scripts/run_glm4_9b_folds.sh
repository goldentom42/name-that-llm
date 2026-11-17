#!/usr/bin/env bash
# 5-fold mixing of the GLM-4-9B (first 20 layers) pool adapter trained at peak lr 5e-5 (pool + train.csv x5, grouped
# by prompt); about 3h20 on the RTX 3090. Outputs: oof_mix_glm-4-9b-hf-L20-lr5e-5-5fold_{half,full}.npy,
# logs/qwen_mix.jsonl, one adapter per fold in models/glm-4-9b-hf-L20-lora-mix-lr5e-5-5fold-fold<k>/.
# Safe to rerun after a crash: finished folds are skipped. Sensors in logs/sensors_glm4_9b_folds.csv.
#
#   nohup setsid scripts/run_glm4_9b_folds.sh > logs/glm4_9b_folds.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_glm4_9b_folds.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== GLM 5-fold mixing: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base zai-org/glm-4-9b-hf --keep_layers 20 --adapter models/glm-4-9b-hf-L20-lora-full-lr5e-5 \
    --folds 5 --save_folds --repeat 5 --pool_rows 20000 --lr 3e-5 --tag=-lr5e-5-5fold
echo "== GLM 5-fold mixing: all done $(date '+%F %T')"
