#!/usr/bin/env bash
# Second pool epoch for Qwen3-8B-Base: continue the epoch-1 adapter (models/Qwen3-8B-Base-lora-full, 60.10% on
# train.csv) for one more pass over the whole pool, new batch order (seed 1), peak lr 5e-5 (what a 2-epoch cosine
# schedule would have at its midpoint), 5% warmup, cosine to 0, 8 evaluations on train.csv. About 8h45 on the 3090.
# Adapter in models/Qwen3-8B-Base-lora-full-ep2/, evaluations in logs/Qwen3-8B-Base-lora-full-ep2.jsonl,
# train.csv predictions at every evaluation in val_Qwen3-8B-Base-lora-full-ep2_step<n>.npy. Resumable after a crash.
#
#   nohup setsid scripts/run_qwen3_8b_ep2.sh > logs/qwen3_8b_ep2.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_qwen3_8b_ep2.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen3-8B pool epoch 2: start $(date '+%F %T')"
$PY src/train_qwen_lora.py Qwen/Qwen3-8B-Base --init_adapter models/Qwen3-8B-Base-lora-full --rows 0 --epochs 1 \
    --evals 8 --lr 5e-5 --seed 1 --tag=-full-ep2 --ckpt_every 500 --resume
echo "== Qwen3-8B pool epoch 2: done $(date '+%F %T')"
