#!/usr/bin/env bash
# GLM-4-9B (first 20 layers) pool run again with the peak learning rate at 5e-5 instead of 1e-4, started once the
# current 1e-4 pool run ends. Same recipe otherwise (one epoch on the pool, 8 evaluations, about 4h45).
# Adapter in models/glm-4-9b-hf-L20-lora-full-lr5e-5/, train.csv predictions in val_glm-4-9b-hf-L20-lora-full-lr5e-5.npy,
# evaluations in logs/glm-4-9b-hf-L20-lora-full-lr5e-5.jsonl, sensors in logs/sensors_glm4_9b_L20_lr5e5.csv.
# Safe to rerun after a crash (--resume from the checkpoint every 500 steps).
#
#   nohup setsid scripts/run_glm4_9b_lr5e5.sh > logs/glm4_9b_L20_lr5e5.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

while pgrep -f "^.venv/bin/python src/train_qwen_lora.py zai-org/glm-4-9b-hf --keep_layers 20 --rows 0 --epochs 1 --evals 8 --tag=-full " > /dev/null; do sleep 30; done

$PY src/sensor_log.py logs/sensors_glm4_9b_L20_lr5e5.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== GLM pool run, lr 5e-5: start $(date '+%F %T')"
$PY src/train_qwen_lora.py zai-org/glm-4-9b-hf --keep_layers 20 --rows 0 --epochs 1 --evals 8 --lr 5e-5 \
    --tag=-full-lr5e-5 --ckpt_every 500 --resume
echo "== GLM pool run, lr 5e-5: done $(date '+%F %T')"
