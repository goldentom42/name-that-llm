#!/usr/bin/env bash
# Qwen3-14B-Base in 4-bit NF4 (QLoRA), pilot on 50,000 pool rows: the same settings as the Qwen3-8B-Base pilot
# (52.2% on train.csv, 133 min) and the GLM-4-9B L20 pilot (51.8%): default --rows 50000 and --seed 0 (same pool rows,
# same batches), lr 1e-4, LoRA r16, bs 16, maxlen 384, 4 evaluations on train.csv. All 40 layers.
# Downloads the base first (~28 GB). Adapter in models/Qwen3-14B-Base-lora-nf4-pilot/, evaluations in
# logs/Qwen3-14B-Base-lora-nf4-pilot.jsonl. Resumable after a crash.
#
#   nohup setsid scripts/run_qwen3_14b_nf4_pilot.sh > logs/qwen3_14b_nf4_pilot.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

echo "== download Qwen/Qwen3-14B-Base: start $(date '+%F %T')"
.venv/bin/hf download Qwen/Qwen3-14B-Base
echo "== download done $(date '+%F %T')"

$PY src/sensor_log.py logs/sensors_qwen3_14b_nf4_pilot.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen3-14B nf4 pilot: start $(date '+%F %T')"
$PY src/train_qwen_lora.py Qwen/Qwen3-14B-Base --nf4 --tag=-nf4-pilot --ckpt_every 500 --resume
echo "== Qwen3-14B nf4 pilot: done $(date '+%F %T')"
