#!/usr/bin/env bash
# 5-fold mixing of the Qwen3-8B second-pool-epoch adapter (models/Qwen3-8B-Base-lora-full-ep2) on train.csv x5 with NO
# pool rows; everything else as the 20k-pool 5-fold run (lr 3e-5, bs 16, same fold split). Fold 0 was done by
# run_qwen3_8b_ep2_nopool_fold0.sh (62.41% vs 60.37% with 20k pool rows) and is skipped. Compare the 5-fold OOF with
# 61.31% (20k pool rows) and 61.75% (pool adapter alone). About 1h50 for folds 1-4 on the RTX 3090.
# Per-fold adapters in models/Qwen3-8B-Base-lora-mix-ep2-nopool-fold<k>/, OOF in
# oof_mix_Qwen3-8B-Base-ep2-nopool_{half,full}.npy, scores in logs/qwen_mix.jsonl.
#
#   nohup setsid scripts/run_qwen3_8b_ep2_nopool_folds.sh > logs/qwen3_8b_ep2_nopool_folds.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_qwen3_8b_ep2_nopool_folds.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen3-8B epoch-2 mixing, no pool rows, 5 folds: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base Qwen/Qwen3-8B-Base --adapter models/Qwen3-8B-Base-lora-full-ep2 \
    --folds 5 --save_folds --repeat 5 --pool_rows 0 --lr 3e-5 --tag=-ep2-nopool
echo "== done $(date '+%F %T')"
