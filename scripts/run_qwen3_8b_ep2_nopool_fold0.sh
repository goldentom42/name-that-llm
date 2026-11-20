#!/usr/bin/env bash
# Fold 0 only: mixing of the Qwen3-8B second-pool-epoch adapter (models/Qwen3-8B-Base-lora-full-ep2) on train.csv x5
# with NO pool rows; everything else as the 5-fold run (lr 3e-5, bs 16, same fold split). Compare with fold 0 of that
# run: 60.37% after mixing with 20k pool rows, 61.30% for the pool adapter alone. About 25 min on the RTX 3090.
# Adapter and predictions in models/Qwen3-8B-Base-lora-mix-ep2-nopool-fold0/, scores in logs/qwen_mix.jsonl.
#
#   nohup setsid scripts/run_qwen3_8b_ep2_nopool_fold0.sh > logs/qwen3_8b_ep2_nopool_fold0.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_qwen3_8b_ep2_nopool_fold0.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen3-8B epoch-2 mixing, no pool rows, fold 0: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base Qwen/Qwen3-8B-Base --adapter models/Qwen3-8B-Base-lora-full-ep2 \
    --folds 5 --only_folds 0 --save_folds --repeat 5 --pool_rows 0 --lr 3e-5 --tag=-ep2-nopool
echo "== done $(date '+%F %T')"
