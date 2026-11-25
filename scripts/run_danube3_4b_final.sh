#!/usr/bin/env bash
# H2O Danube3-4B base: full-train fit for the submission. The pool adapter (models/h2o-danube3-4b-base-lora-full-x, one epoch on the
# open pool + 43,828 extra public passages, 60.47% on train.csv) is continued on all of train.csv x5 without pool
# rows, one pass at lr 3e-5: the recipe of the Qwen3-8B's submission adapter (scripts/run_qwen3_8b_ep2_nopool_final.sh).
# 13,495 rows, 844 steps; the 8B took 32 min, expect 25-35 min on the RTX 3090.
#
# NOT TESTED: src/qwen_mix_folds.py has never been run on this model. To read in the first minute of the log: the
# load report (only score.weight missing) and the adapter check line, then "fold 0: train rows 2699 x5 + pool 0".
# NO SCORE: every train.csv row is trained on, so this adapter cannot be evaluated locally, and the recipe has not
# been cross-validated for this model (the 5-fold version is 5 such fits; it took the 8B from 61.76% to 62.50%).
#
# Adapter in models/h2o-danube3-4b-base-lora-mix-x-nopool-final/, copied (hard links) to upload/ntl-danube3-4b-mix-final/ with its
# Kaggle metadata. The upload is NOT done here:
#   .venv/bin/kaggle datasets create -p upload/ntl-danube3-4b-mix-final --dir-mode zip
# To use it, src/latest_predict_six_center.py needs this adapter and dataset in LLM_MEMBERS in place of the pool one.
#
#   nohup setsid scripts/run_danube3_4b_final.sh > logs/danube3_4b_final.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BASE=models/h2o-danube3-4b-base
POOL_ADAPTER=models/h2o-danube3-4b-base-lora-full-x
NAME=h2o-danube3-4b-base-lora-mix-x-nopool-final
OUT=upload/ntl-danube3-4b-mix-final

[ -f "$BASE/config.json" ] || { echo "missing $BASE/config.json"; exit 1; }
[ -s "$POOL_ADAPTER/adapter_model.safetensors" ] || { echo "missing pool adapter $POOL_ADAPTER"; exit 1; }
[ -s "val_$(basename $POOL_ADAPTER).npy" ] || { echo "missing val_$(basename $POOL_ADAPTER).npy (read by qwen_mix_folds.py)"; exit 1; }
[ ! -e "models/$NAME" ] || { echo "models/$NAME already exists: move it away to refit"; exit 1; }

$PY src/sensor_log.py logs/sensors_danube3_4b_final.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== H2O Danube3-4B base full-train fit: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base $BASE --adapter $POOL_ADAPTER \
    --final --repeat 5 --pool_rows 0 --lr 3e-5 --tag=-x-nopool-final
echo "== fit done $(date '+%F %T')"

test -s models/$NAME/adapter_model.safetensors
mkdir -p $OUT/$NAME
cp -al models/$NAME/adapter_config.json models/$NAME/adapter_model.safetensors $OUT/$NAME/
cat > $OUT/dataset-metadata.json <<'JSON'
{
  "title": "NTL Danube3-4B mix final LoRA",
  "id": "ogrellier/ntl-danube3-4b-mix-final",
  "licenses": [{"name": "apache-2.0"}],
  "description": "LoRA adapter (r=16, alpha 32) plus trained 18-class score head for h2oai/h2o-danube3-4b-base (dataset ogrellier/ntl-danube3-4b-base) as a sequence classifier: one epoch on the open pool (Version 15) plus 43,828 public passages, then continued on all of train.csv x5 without pool rows (lr 3e-5, one pass). Applied by forward hooks in the Name That LLM submission script (no peft needed)."
}
JSON
echo "== upload folder ready: $OUT (not uploaded)"
