#!/usr/bin/env bash
# Second pool epoch for Gemma-2-9B cut to its first 24 layers: continue the epoch-1 adapter
# (models/gemma-2-9b-L24-lora-full-x, 62.39% on train.csv) for one more pass over the same data (open pool Version 15,
# 212,623 rows, plus the 43,828 extra public passages: --extra blocks,dhruv,v18), new batch order (seed 1), peak lr
# 5e-5, 5% warm-up, cosine to 0, 8 evaluations on train.csv. Pool stage only: train.csv is never trained on.
# The recipe of the Qwen3-8B's second epoch (scripts/run_qwen3_8b_ep2.sh: 60.09% -> 61.75% on train.csv).
# Epoch 1 took 434 min at 10.0 rows/s (peak 14.5 GiB): expect about 7h15 on the RTX 3090.
#
# To read in the first minutes of the log: the load report (only score.weight missing, lm_head.weight unexpected),
# the adapter check line (the continued adapter's weights compared with its file), "longest batch ok, peak ... GiB",
# then "speed ... rows/s -> ... min".
#
# Adapter in models/gemma-2-9b-L24-lora-full-x-ep2/, train.csv predictions in val_gemma-2-9b-L24-lora-full-x-ep2.npy
# (and _step<N>.npy at each evaluation), evaluations in logs/gemma-2-9b-L24-lora-full-x-ep2.jsonl.
# Safe to rerun after a crash (--resume, checkpoint every 500 steps).
# Next, if it gains: 5-fold mixing without pool rows from this adapter (scripts/run_gemma2_9b_l24_nopool_folds.sh
# with POOL_ADAPTER changed), then the full-train fit.
#
#   nohup setsid scripts/run_gemma2_9b_l24_ep2.sh > logs/gemma2_9b_l24_ep2.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BASE=models/gemma-2-9b
INIT=models/gemma-2-9b-L24-lora-full-x

[ -f "$BASE/config.json" ] || { echo "missing $BASE/config.json"; exit 1; }
[ -s "$INIT/adapter_model.safetensors" ] || { echo "missing epoch-1 adapter $INIT"; exit 1; }

$PY src/sensor_log.py logs/sensors_gemma2_9b_l24_ep2.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Gemma-2-9B L24 pool epoch 2: start $(date '+%F %T')"
$PY src/train_qwen_lora.py $BASE --keep_layers 24 --init_adapter $INIT --rows 0 --epochs 1 --evals 8 \
    --extra blocks,dhruv,v18 --lr 5e-5 --seed 1 --tag=-full-x-ep2 --ckpt_every 500 --resume
echo "== Gemma-2-9B L24 pool epoch 2: done $(date '+%F %T')"
