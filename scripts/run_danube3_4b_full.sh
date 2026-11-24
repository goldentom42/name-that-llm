#!/usr/bin/env bash
# H2O Danube3-4B base (models/h2o-danube3-4b-base, from the public Hugging Face repository h2oai/h2o-danube3-4b-base,
# Apache 2.0; 24 layers, hidden 3840, 32k Mistral tokenizer), all 24 layers kept: one epoch on the whole open pool
# (Version 15, 212,623 rows) plus the 43,828 public passages the pool does not have (prvsiyan's 18-LLM prompt blocks,
# dhruvtibarewal's rows, the rows new in open pool Version 18; never the regenerations of the train.csv prompts).
# Same data, seed and recipe as the Llama-3.1-8B pool epoch (scripts/run_llama31_8b_l24_full.sh), so the two compare
# directly: lr 1e-4, LoRA r16, bs 16, maxlen 384, last-token head; 8 evaluations on train.csv (never trained on).
# No pilot was run for this model: the duration is an estimate (5-6 h on the RTX 3090, from the layer sizes).
# Adapter in models/h2o-danube3-4b-base-lora-full-x/, train.csv predictions in val_h2o-danube3-4b-base-lora-full-x.npy
# (and _step<N>.npy at each evaluation), evaluations in logs/h2o-danube3-4b-base-lora-full-x.jsonl.
# Safe to rerun after a crash (--resume, checkpoint every 500 steps).
#
#   nohup setsid scripts/run_danube3_4b_full.sh > logs/danube3_4b_full.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_danube3_4b_full.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Danube3-4B pool epoch with extra rows: start $(date '+%F %T')"
$PY src/train_qwen_lora.py models/h2o-danube3-4b-base --rows 0 --epochs 1 --evals 8 --extra blocks,dhruv,v18 \
    --tag=-full-x --ckpt_every 500 --resume
echo "== Danube3-4B pool epoch with extra rows: done $(date '+%F %T')"
