#!/usr/bin/env bash
# Two pilots of Qwen3-8B-Base cut to its first 24 layers (of 36), on the 50,000 pool rows of the full 8B pilot
# (52.20% on train.csv, 133 min): default --rows 50000 and --seed 0 (same pool rows, same batches), lr 1e-4, LoRA r16,
# bs 16, maxlen 384, 4 evaluations on train.csv.
#   1. last-token head (as every model so far): what the cut alone costs;
#   2. multi-depth head (--depths 2,4,6,8,12,16,20,24: mean over tokens at 8 depths, LayerNorm per depth, one linear
#      layer), the readout of the public 0.702 stack: what the head adds on the same backbone.
# About 1h30 each on the RTX 3090 (estimate: two thirds of the 36-layer pilot). Adapters in
# models/Qwen3-8B-Base-L24-lora-pilot/ and models/Qwen3-8B-Base-L24-lora-md-pilot/, evaluations in
# logs/Qwen3-8B-Base-L24-lora-pilot.jsonl and logs/Qwen3-8B-Base-L24-lora-md-pilot.jsonl. Resumable after a crash.
#
#   nohup setsid scripts/run_qwen3_8b_l24_pilots.sh > logs/qwen3_8b_l24_pilots.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_qwen3_8b_l24_pilots.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen3-8B L24 last-token pilot: start $(date '+%F %T')"
$PY src/train_qwen_lora.py Qwen/Qwen3-8B-Base --keep_layers 24 --tag=-pilot --ckpt_every 500 --resume
echo "== Qwen3-8B L24 last-token pilot: done $(date '+%F %T')"

echo "== Qwen3-8B L24 multi-depth pilot: start $(date '+%F %T')"
$PY src/train_qwen_lora.py Qwen/Qwen3-8B-Base --keep_layers 24 --depths 2,4,6,8,12,16,20,24 --tag=-md-pilot --ckpt_every 500 --resume
echo "== Qwen3-8B L24 multi-depth pilot: done $(date '+%F %T')"
