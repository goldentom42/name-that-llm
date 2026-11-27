#!/usr/bin/env bash
# Mistral-7B-v0.3 (Mistral AI base) cut to its first 24 layers (of 32): one epoch on the open pool alone (Version 15,
# 212,623 rows, 13,289 steps; no extra rows, no new rows) with schedule-free AdamW (--opt sf, schedulefree 1.4.1; no
# schedule, evaluations and the saved adapter on the averaged weights). Pool stage only: train.csv is never trained on.
# Otherwise the recipe of the other pool epochs: LoRA r16, lr 1e-4, weight decay 0.01, warm-up 664 steps, bs 16,
# maxlen 384, last-token head, seed 0, 8 evaluations on train.csv. Launched without a pilot, at the user's request.
# Differences from the Llama / Danube / Gemma pool epochs: the optimizer, and no extra rows (those had 256,451 rows).
# Pool-only scores of the others at the end of their epoch: Gemma-2-9B L24 0.6239, Qwen3-8B 0.6009 (2nd epoch 0.6175),
# Llama-3.1-8B L24 0.6169, Danube3-4B 0.6046.
# Base: models/Mistral-7B-v0.3 from the public Kaggle model alexchilton/mistral-7b-v0-3-base (weight shards checked
# against the sha256 published by mistralai/Mistral-7B-v0.3); see scripts/run_mistral7b_l24_pilot.sh for the download.
# Expected duration: 5h25 to 6h on the RTX 3090 (from the Llama-3.1-8B L24 epoch, same layer shape: 10.9 rows/s).
#
# To read in the first minutes of the log: the load report (score.weight missing and lm_head.weight unexpected, as
# for Llama; nothing else), the "optimizer: schedule-free AdamW ..." line, the "longest batch ok" line and the
# "speed ... rows/s -> ... min" line.
#
# Adapter in models/Mistral-7B-v0.3-L24-lora-full-sf/, train.csv predictions in
# val_Mistral-7B-v0.3-L24-lora-full-sf.npy (and _step<N>.npy at each evaluation), evaluations in
# logs/Mistral-7B-v0.3-L24-lora-full-sf.jsonl. Safe to rerun after a crash (--resume, checkpoint every 500 steps).
#
# Run 2026-11-26 12:49-19:45 (415 min, 8.9 rows/s): 0.6184 at the eighth evaluation, 0.6195 at the last step (saved).
#
#   nohup setsid scripts/run_mistral7b_l24_full_sf.sh > logs/mistral7b_l24_full_sf.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

[ -s models/Mistral-7B-v0.3/model-00003-of-00003.safetensors ] || { echo "missing models/Mistral-7B-v0.3: see scripts/run_mistral7b_l24_pilot.sh"; exit 1; }
$PY -c "import schedulefree" || { echo "missing package: uv pip install --python $PY --no-deps schedulefree"; exit 1; }

$PY src/sensor_log.py logs/sensors_mistral7b_l24_full_sf.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Mistral-7B-v0.3 L24 pool epoch, schedule-free AdamW: start $(date '+%F %T')"
$PY src/train_qwen_lora.py models/Mistral-7B-v0.3 --keep_layers 24 --rows 0 --epochs 1 --evals 8 --opt sf \
    --tag=-full-sf --ckpt_every 500 --resume
echo "== Mistral-7B-v0.3 L24 pool epoch, schedule-free AdamW: done $(date '+%F %T')"
