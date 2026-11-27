#!/usr/bin/env bash
# Pilot of Mistral-7B-v0.3 (Mistral AI base, not the Instruct model) cut to its first 24 layers (of 32), on the 50,000
# pool rows of every other pilot: default --rows 50000 and --seed 0 (same pool rows, same batches), lr 1e-4, LoRA r16,
# bs 16, maxlen 384, last-token head, AdamW + cosine schedule, 4 evaluations on train.csv (never trained on).
# 24 layers as for Llama-3.1-8B, which has the same shape (32 layers, width 4096, MLP 14336): the two pilots compare
# like for like. To compare with the pilots of Llama-3.1-8B L24 (0.5387, 90 min), Qwen3-14B L24 (0.5291), Qwen3-8B
# (0.5220; 24 layers 0.5183) and GLM-4-9B L20 (0.5180), and for agreement / equal blends with them.
# Base: models/Mistral-7B-v0.3, downloaded from the public Kaggle model alexchilton/mistral-7b-v0-3-base (described as
# a byte-identical copy of mistralai/Mistral-7B-v0.3 at HF commit caa1feb0; checked 2026-11-26: the three weight
# shards and tokenizer.model have the sha256 published on HF; the copy the Kaggle notebook would attach; the HF repo
# is gated):
#   kaggle models instances versions download alexchilton/mistral-7b-v0-3-base/Transformers/default/1 \
#       -p models/Mistral-7B-v0.3 --untar
# About 1h30-1h40 on the RTX 3090 (estimate from the Llama-3.1-8B 24-layer pilot, same layer shape: 10.3 rows/s,
# peak 14.6 GiB; Mistral's tokenizer gives 168 tokens per train.csv passage on average). Adapter in models/Mistral-7B-v0.3-L24-lora-pilot/, train.csv predictions in
# val_Mistral-7B-v0.3-L24-lora-pilot.npy, evaluations in logs/Mistral-7B-v0.3-L24-lora-pilot.jsonl. Resumable.
#
# NOT RUN. To read in the first minutes of the log: the load report (score.weight missing and lm_head.weight
# unexpected, as for Llama; nothing else: the cut to 24 layers happens after loading), the "longest batch ok" line
# and the "speed ... rows/s -> ... min" line.
#
#   nohup setsid scripts/run_mistral7b_l24_pilot.sh > logs/mistral7b_l24_pilot.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

[ -s models/Mistral-7B-v0.3/model-00003-of-00003.safetensors ] || { echo "missing models/Mistral-7B-v0.3: see the download command in this script's header"; exit 1; }

$PY src/sensor_log.py logs/sensors_mistral7b_l24_pilot.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Mistral-7B-v0.3 L24 pilot: start $(date '+%F %T')"
$PY src/train_qwen_lora.py models/Mistral-7B-v0.3 --keep_layers 24 --tag=-pilot --ckpt_every 500 --resume
echo "== Mistral-7B-v0.3 L24 pilot: done $(date '+%F %T')"
