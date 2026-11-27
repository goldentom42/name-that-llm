#!/usr/bin/env bash
# Qwen2.5-1.5B: one epoch on the open pool (Version 15, 212,623 rows, 13,289 steps) with schedule-free AdamW
# (--opt sf, schedulefree 1.4.1) in place of AdamW + cosine schedule. Pool stage only: train.csv is never trained on.
# Everything else as the reference: LoRA r16, lr 1e-4, weight decay 0.01, warm-up 5% of the steps (664), gradient
# clipping 1.0, bs 16, maxlen 384, last-token head, seed 0 (same batches), 8 evaluations on train.csv, no extra or
# new rows. Evaluations and the saved adapter use the optimizer's averaged weights.
# Reference: models/Qwen2.5-1.5B-lora-full, the same command without --opt sf (README step 1): 0.5765 on train.csv at
# the eighth evaluation (0.3979 / 0.4461 / 0.4761 / 0.5320 / 0.5443 / 0.5632 / 0.5665 / 0.5765 at 12...100%), 148 min.
# One run against one run: a difference under about 0.01 at the end is not evidence either way (the pool + new rows
# run of 2026-11-26, same optimizer as the reference, ended at 0.5776).
# Expected duration: about 140-150 min on the RTX 3090 (25.9 rows/s measured on 2026-11-26 with AdamW; the
# schedule-free step is not measured).
#
# Run 2026-11-26 10:05-12:26 (140 min, 26.2 rows/s): 0.5743 at the eighth evaluation against 0.5765 for the
# reference, no gain. To read in the first minutes of the log: the load report (only score.weight missing), the line
# "optimizer: schedule-free AdamW, lr 0.0001, weight decay 0.01, warm-up 664 steps, no schedule", and the
# "speed ... rows/s -> ... min" line.
#
# Adapter in models/Qwen2.5-1.5B-lora-full-sf/, train.csv predictions in val_Qwen2.5-1.5B-lora-full-sf.npy (and
# _step<N>.npy at each evaluation), evaluations in logs/Qwen2.5-1.5B-lora-full-sf.jsonl.
# Safe to rerun after a crash (--resume, checkpoint every 500 steps, optimizer state included).
#
#   nohup setsid scripts/run_qwen15_full_sf.sh > logs/qwen15_full_sf.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY -c "import schedulefree" || { echo "missing package: uv pip install --python $PY --no-deps schedulefree"; exit 1; }

$PY src/sensor_log.py logs/sensors_qwen15_full_sf.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen2.5-1.5B pool epoch with schedule-free AdamW: start $(date '+%F %T')"
$PY src/train_qwen_lora.py Qwen/Qwen2.5-1.5B --rows 0 --epochs 1 --evals 8 --opt sf \
    --tag=-full-sf --ckpt_every 500 --resume
echo "== Qwen2.5-1.5B pool epoch with schedule-free AdamW: done $(date '+%F %T')"
