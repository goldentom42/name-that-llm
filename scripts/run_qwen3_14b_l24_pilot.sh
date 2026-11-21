#!/usr/bin/env bash
# Qwen3-14B-Base cut to its first 24 layers (of 40), full precision (bf16), pilot on the 50,000 pool rows of the other
# pilots: default --rows 50000 and --seed 0 (same pool rows, same batches), lr 1e-4, LoRA r16, bs 16, maxlen 384,
# last-token head, 4 evaluations on train.csv. Compare with the 8B pilots (36 layers 52.20%, 24 layers 51.83%) and the
# 40-layer 14B in 4-bit (53.65%). 27 layers ran out of memory on the RTX 3090 at the first probe batch
# (logs/qwen3_14b_l27_pilot.oom.out: 22.06 GiB allocated of 23.56). Estimated 2h20; the longest-batch probe shows in
# the first minute whether it fits. --eval_bs 16: the first launch ran out of memory at its first evaluation with the
# default evaluation batch of 64 (logs/qwen3_14b_l24_pilot.oom.out) and was resumed from its step-500 checkpoint. Adapter in models/Qwen3-14B-Base-L24-lora-pilot/, evaluations in
# logs/Qwen3-14B-Base-L24-lora-pilot.jsonl. Resumable after a crash.
#
#   nohup setsid scripts/run_qwen3_14b_l24_pilot.sh > logs/qwen3_14b_l24_pilot.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_qwen3_14b_l24_pilot.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen3-14B L24 pilot: start $(date '+%F %T')"
$PY src/train_qwen_lora.py Qwen/Qwen3-14B-Base --keep_layers 24 --eval_bs 16 --tag=-pilot --ckpt_every 500 --resume
echo "== Qwen3-14B L24 pilot: done $(date '+%F %T')"
