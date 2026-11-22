#!/usr/bin/env bash
# Pairwise reader pilot on Qwen2.5-1.5B: the 50,000 pool rows of the single-passage pilot (47.87% on train.csv,
# 35.5 min), each read after a random other passage of its prompt group (88.6% of rows have one; the others alone).
# lr 1e-4, LoRA r16, bs 16, 384 tokens per passage, 4 evaluations on train.csv: every row alone (`single`) and with a
# partner of its prompt (`pair`). About 1h15-1h30 on the RTX 3090 (estimate: twice the tokens of the single pilot).
# Adapter in models/Qwen2.5-1.5B-lora-pair-pilot/, evaluations in logs/Qwen2.5-1.5B-lora-pair-pilot.jsonl.
#
#   nohup setsid scripts/run_qwen15_pair_pilot.sh > logs/qwen15_pair_pilot.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_qwen15_pair_pilot.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen2.5-1.5B pairwise pilot: start $(date '+%F %T')"
$PY src/train_qwen_pair.py Qwen/Qwen2.5-1.5B --tag=-pilot
echo "== Qwen2.5-1.5B pairwise pilot: done $(date '+%F %T')"
