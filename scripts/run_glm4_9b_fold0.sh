#!/usr/bin/env bash
# Fold 0 of the 5-fold mixing for GLM-4-9B (first 20 layers), started once the pool run (src/train_qwen_lora.py) ends.
# About 40 min. Fold adapter + predictions in models/glm-4-9b-hf-L20-lora-mix-5fold-fold0/; folds 1-4 can be added later
# with the same command without --only_folds (fold 0 is then skipped). Sensors in logs/sensors_glm4_9b_fold0.csv.
#
#   nohup setsid scripts/run_glm4_9b_fold0.sh > logs/glm4_9b_fold0.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

while pgrep -f "^.venv/bin/python src/train_qwen_lora.py zai-org/glm-4-9b-hf" > /dev/null; do sleep 30; done
if ! grep -q "^done, best select" logs/glm4_9b_L20_full.out; then
    echo "the GLM pool run did not finish (no 'done' line in logs/glm4_9b_L20_full.out)" >&2; exit 1
fi

$PY src/sensor_log.py logs/sensors_glm4_9b_fold0.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== GLM fold 0: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base zai-org/glm-4-9b-hf --keep_layers 20 --adapter models/glm-4-9b-hf-L20-lora-full \
    --folds 5 --save_folds --only_folds 0 --repeat 5 --pool_rows 20000 --lr 3e-5 --tag=-5fold
echo "== GLM fold 0: done $(date '+%F %T')"
