#!/usr/bin/env bash
# Pilot of Llama-3.1-8B (Meta base, not the Instruct model) cut to its first 24 layers (of 32), on the 50,000 pool
# rows of every other pilot: default --rows 50000 and --seed 0 (same pool rows, same batches), lr 1e-4, LoRA r16,
# bs 16, maxlen 384, last-token head, 4 evaluations on train.csv (never trained on). To compare with the Qwen3-8B
# 24-layer pilot (51.83%, 84 min), the 36-layer one (52.20%) and the GLM pilot.
# Base: models/Llama-3.1-8B, downloaded from the public Kaggle model alexchilton/llama-3-1-8b-base (the copy the
# Kaggle notebook would attach): kaggle models instances versions download
# alexchilton/llama-3-1-8b-base/Transformers/default/1 -p models/Llama-3.1-8B --untar
# About 1h25-1h30 on the RTX 3090 (estimate from the Qwen3-8B 24-layer pilot, same layer width). Adapter in
# models/Llama-3.1-8B-L24-lora-pilot/, evaluations in logs/Llama-3.1-8B-L24-lora-pilot.jsonl. Resumable after a crash.
#
#   nohup setsid scripts/run_llama31_8b_l24_pilot.sh > logs/llama31_8b_l24_pilot.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_llama31_8b_l24_pilot.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Llama-3.1-8B L24 pilot: start $(date '+%F %T')"
$PY src/train_qwen_lora.py models/Llama-3.1-8B --keep_layers 24 --tag=-pilot --ckpt_every 500 --resume
echo "== Llama-3.1-8B L24 pilot: done $(date '+%F %T')"
