#!/usr/bin/env bash
# Gemma-2-9B (Google base model, not the -it one; 42 layers, hidden 3584, MLP 14336, 256k SentencePiece vocabulary)
# cut to its first 24 layers: one epoch on the whole open pool (Version 15, 212,623 rows) plus the 43,828 public
# passages the pool does not have (prvsiyan's 18-LLM prompt blocks, dhruvtibarewal's rows, the rows new in open pool
# Version 18; never the regenerations of the train.csv prompts). Pool stage only: train.csv is never trained on.
# Same data, seed and recipe as the Llama-3.1-8B and Danube3-4B pool epochs (scripts/run_llama31_8b_l24_full.sh,
# scripts/run_danube3_4b_full.sh), so the three compare directly: lr 1e-4, LoRA r16, bs 16, maxlen 384, last-token
# head; 8 evaluations on train.csv.
#
# NOT TESTED: no Gemma run has been made on this machine. To read in the first minutes of the log:
#   - the load report (only score.weight missing, lm_head.weight unexpected);
#   - "longest batch ok, peak ... GiB": Gemma-2 cannot use the fast attention path (its attention scores are
#     soft-capped, so transformers computes them the plain way), which costs memory and speed. If the 24 layers do
#     not fit the RTX 3090 at bs 16, the run stops there: lower KEEP below.
#   - "speed ... rows/s -> ... min": the duration. Guess from the layer sizes: about 7 h, more if the plain
#     attention path is slow.
#
# Base: models/gemma-2-9b. The weights are licence-gated. After accepting the Gemma licence on the Kaggle account
# (https://www.kaggle.com/models/google/gemma-2, the copy the Kaggle notebook would attach):
#   kaggle models instances versions download google/gemma-2/transformers/gemma-2-9b/2 -p models/gemma-2-9b --untar
# (version number not verified: the listing was refused before the licence was accepted). Or, with a Hugging Face
# token whose account accepted the licence: huggingface-cli download google/gemma-2-9b --local-dir models/gemma-2-9b
#
# Adapter in models/gemma-2-9b-L24-lora-full-x/, train.csv predictions in val_gemma-2-9b-L24-lora-full-x.npy (and
# _step<N>.npy at each evaluation), evaluations in logs/gemma-2-9b-L24-lora-full-x.jsonl.
# Safe to rerun after a crash (--resume, checkpoint every 500 steps).
#
#   nohup setsid scripts/run_gemma2_9b_l24_full.sh > logs/gemma2_9b_l24_full.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BASE=models/gemma-2-9b
KEEP=24  # decoder layers kept (of 42)

[ -f "$BASE/config.json" ] || { echo "missing $BASE/config.json: download the base first (see the header)"; exit 1; }

$PY src/sensor_log.py logs/sensors_gemma2_9b_l24_full.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Gemma-2-9B L$KEEP pool epoch with extra rows: start $(date '+%F %T')"
$PY src/train_qwen_lora.py $BASE --keep_layers $KEEP --rows 0 --epochs 1 --evals 8 --extra blocks,dhruv,v18 \
    --tag=-full-x --ckpt_every 500 --resume
echo "== Gemma-2-9B L$KEEP pool epoch with extra rows: done $(date '+%F %T')"
