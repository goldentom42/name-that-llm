#!/usr/bin/env bash
# Full-train fit of GLM-4-9B (first 20 layers) for the submission: the lr 5e-5 pool adapter trained further on all of
# train.csv x5 + 20k pool rows (same recipe as the 5-fold mixing, whose OOF sets the blend weights). About 50 min.
# Adapter saved to models/glm-4-9b-hf-L20-lora-mix-lr5e-5-final/. Sensors in logs/sensors_glm4_9b_final.csv.
#
#   nohup setsid scripts/run_glm4_9b_final.sh > logs/glm4_9b_final.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_glm4_9b_final.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== GLM full-train fit: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base zai-org/glm-4-9b-hf --keep_layers 20 --adapter models/glm-4-9b-hf-L20-lora-full-lr5e-5 \
    --final --repeat 5 --pool_rows 20000 --lr 3e-5 --tag=-lr5e-5-final
echo "== GLM full-train fit: done $(date '+%F %T')"
