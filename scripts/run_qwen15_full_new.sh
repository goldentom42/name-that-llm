#!/usr/bin/env bash
# Qwen2.5-1.5B: one epoch on the open pool (Version 15, 212,623 rows) plus the 10,207 public passages found on
# 2026-11-25 (data/ext/new_rows.parquet, built by src/build_new_rows.py: claude_panel 5,955, panel 1,745, blocks1 1,747,
# pool_latest 760; none near a train.csv passage) = 222,830 rows, 13,927 steps. Pool stage only: train.csv is never
# trained on. Not the 43,828 earlier extra rows (--extra): the question is what the new rows add to the pool.
# Reference: models/Qwen2.5-1.5B-lora-full, the same command on the pool alone (README step 1): 57.65% on train.csv
# at the end of the epoch (39.79 / 44.61 / 47.61 / 53.20 / 54.43 / 56.32 / 56.65 / 57.65% at 12...100%), 148 min at
# 24.8 rows/s. Same recipe and seed: LoRA r16, lr 1e-4, bs 16, maxlen 384, last-token head, 8 evaluations on train.csv.
# One run against one run: a difference under about a point at the end is not evidence either way.
# Expected duration: about 155 min on the RTX 3090.
#
# Run 2026-11-26 06:57-09:26 (147 min): 0.5776 at the eighth evaluation (saved adapter) against 0.5765 for the pool
# alone, no gain. To read in the first minutes of the log: the load report (only score.weight missing), the line
# "new rows added to the 212623 pool rows: claude_panel 5955, panel 1745, blocks1 1747, pool_latest 760", and the
# "speed ... rows/s -> ... min" line.
#
# Adapter in models/Qwen2.5-1.5B-lora-full-new/, train.csv predictions in val_Qwen2.5-1.5B-lora-full-new.npy (and
# _step<N>.npy at each evaluation), evaluations in logs/Qwen2.5-1.5B-lora-full-new.jsonl.
# Safe to rerun after a crash (--resume, checkpoint every 500 steps).
#
#   nohup setsid scripts/run_qwen15_full_new.sh > logs/qwen15_full_new.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

[ -s data/ext/new_rows.parquet ] || { echo "missing data/ext/new_rows.parquet: run $PY src/build_new_rows.py"; exit 1; }

$PY src/sensor_log.py logs/sensors_qwen15_full_new.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen2.5-1.5B pool epoch with the new rows: start $(date '+%F %T')"
$PY src/train_qwen_lora.py Qwen/Qwen2.5-1.5B --rows 0 --epochs 1 --evals 8 --new claude_panel,panel,blocks1,pool_latest \
    --tag=-full-new --ckpt_every 500 --resume
echo "== Qwen2.5-1.5B pool epoch with the new rows: done $(date '+%F %T')"
