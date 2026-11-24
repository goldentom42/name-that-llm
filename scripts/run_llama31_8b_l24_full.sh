#!/usr/bin/env bash
# Llama-3.1-8B (Meta base, models/Llama-3.1-8B from the public Kaggle model alexchilton/llama-3-1-8b-base) cut to its
# first 24 layers: one epoch on the whole open pool (Version 15, 212,623 rows) plus the 43,828 public passages the pool
# does not have (do-it-next.md step 7: prvsiyan's 18-LLM prompt blocks, dhruvtibarewal's rows, the rows new in open
# pool Version 18; never the regenerations of the train.csv prompts, which belong to the fold-aware mixing stage).
# Same recipe as the pilot (53.87% on train.csv with 50,000 rows): lr 1e-4, LoRA r16, bs 16, maxlen 384, last-token
# head; 8 evaluations on train.csv (never trained on). About 7 h on the RTX 3090 (10.3 rows/s in the pilot).
# Adapter in models/Llama-3.1-8B-L24-lora-full-x/, train.csv predictions in val_Llama-3.1-8B-L24-lora-full-x.npy,
# evaluations in logs/Llama-3.1-8B-L24-lora-full-x.jsonl. Safe to rerun after a crash (--resume, checkpoint every 500 steps).
#
#   nohup setsid scripts/run_llama31_8b_l24_full.sh > logs/llama31_8b_l24_full.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_llama31_8b_l24_full.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Llama-3.1-8B L24 pool epoch with extra rows: start $(date '+%F %T')"
$PY src/train_qwen_lora.py models/Llama-3.1-8B --keep_layers 24 --rows 0 --epochs 1 --evals 8 --extra blocks,dhruv,v18 \
    --tag=-full-x --ckpt_every 500 --resume
echo "== Llama-3.1-8B L24 pool epoch with extra rows: done $(date '+%F %T')"
