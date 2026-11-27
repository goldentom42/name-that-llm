#!/usr/bin/env bash
# Mistral-7B-v0.3 (first 24 layers): 5-fold cross-validation of the full-train recipe (scripts/run_mistral7b_l24_final.sh).
# For each of the 5 prompt folds (GroupKFold by prompt_id, the standard split), the pool adapter
# (models/Mistral-7B-v0.3-L24-lora-full-sf: one epoch on the open pool alone with schedule-free AdamW, 0.6195 on
# train.csv) is continued on the other 4 folds' train.csv rows x5 without pool rows, one pass at lr 3e-5 with AdamW +
# cosine schedule (675 steps), then predicts the held fold. Same recipe as for Llama (0.6169 -> 0.6443), Gemma
# (0.6239 -> 0.6347) and Danube (0.6046 -> 0.6183).
# Expected duration: about 1h55 (Llama took 95 min; Mistral ran 18% slower on the pool epoch).
#
# Out-of-fold predictions in oof_mix_Mistral-7B-v0.3-L24-sf-nopool_full.npy (and _half.npy at mid-schedule),
# comparable with val_Mistral-7B-v0.3-L24-lora-full-sf.npy; each fold's adapter and predictions in
# models/Mistral-7B-v0.3-L24-lora-mix-sf-nopool-fold<k>/; evaluations appended to logs/qwen_mix.jsonl.
# Safe to rerun after a crash: finished folds are skipped (--save_folds).
#
# Run 2026-11-27 07:52, stopped after 2 folds (0.600 -> 0.600, 0.622 -> 0.591): see run_mistral7b_l24_sfmix_folds.sh.
#
#   nohup setsid scripts/run_mistral7b_l24_nopool_folds.sh > logs/mistral7b_l24_nopool_folds.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BASE=models/Mistral-7B-v0.3
POOL_ADAPTER=models/Mistral-7B-v0.3-L24-lora-full-sf

[ -f "$BASE/config.json" ] || { echo "missing $BASE/config.json"; exit 1; }
[ -s "$POOL_ADAPTER/adapter_model.safetensors" ] || { echo "missing pool adapter $POOL_ADAPTER"; exit 1; }
[ -s "val_$(basename $POOL_ADAPTER).npy" ] || { echo "missing val_$(basename $POOL_ADAPTER).npy (read by qwen_mix_folds.py)"; exit 1; }

$PY src/sensor_log.py logs/sensors_mistral7b_l24_nopool_folds.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Mistral-7B-v0.3 L24 mixing, no pool rows, 5 folds: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base $BASE --keep_layers 24 --adapter $POOL_ADAPTER \
    --folds 5 --save_folds --repeat 5 --pool_rows 0 --lr 3e-5 --tag=-sf-nopool
echo "== done $(date '+%F %T')"
