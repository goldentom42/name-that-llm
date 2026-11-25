#!/usr/bin/env bash
# Llama-3.1-8B (first 24 layers): full-train fit for the submission. The pool adapter (models/Llama-3.1-8B-L24-lora-full-x, one epoch on the
# open pool + 43,828 extra public passages, 61.69% on train.csv) is continued on all of train.csv x5 without pool
# rows, one pass at lr 3e-5: the recipe of the Qwen3-8B's submission adapter (scripts/run_qwen3_8b_ep2_nopool_final.sh).
# 13,495 rows, 844 steps; the 8B took 32 min, expect 25-35 min on the RTX 3090.
#
# NOT TESTED: src/qwen_mix_folds.py has never been run on this model. To read in the first minute of the log: the
# load report (only score.weight missing) and the adapter check line, then "fold 0: train rows 2699 x5 + pool 0".
# NO SCORE: every train.csv row is trained on, so this adapter cannot be evaluated locally, and the recipe has not
# been cross-validated for this model (the 5-fold version is 5 such fits; it took the 8B from 61.76% to 62.50%).
#
# Adapter in models/Llama-3.1-8B-L24-lora-mix-x-nopool-final/, copied (hard links) to upload/ntl-llama31-8b-l24-mix-final/ with its
# Kaggle metadata. The upload is NOT done here:
#   .venv/bin/kaggle datasets create -p upload/ntl-llama31-8b-l24-mix-final --dir-mode zip
# To use it, src/latest_predict_six_center.py needs this adapter and dataset in LLM_MEMBERS in place of the pool one.
#
#   nohup setsid scripts/run_llama31_8b_l24_final.sh > logs/llama31_8b_l24_final.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BASE=models/Llama-3.1-8B
POOL_ADAPTER=models/Llama-3.1-8B-L24-lora-full-x
NAME=Llama-3.1-8B-L24-lora-mix-x-nopool-final
OUT=upload/ntl-llama31-8b-l24-mix-final

[ -f "$BASE/config.json" ] || { echo "missing $BASE/config.json"; exit 1; }
[ -s "$POOL_ADAPTER/adapter_model.safetensors" ] || { echo "missing pool adapter $POOL_ADAPTER"; exit 1; }
[ -s "val_$(basename $POOL_ADAPTER).npy" ] || { echo "missing val_$(basename $POOL_ADAPTER).npy (read by qwen_mix_folds.py)"; exit 1; }
[ ! -e "models/$NAME" ] || { echo "models/$NAME already exists: move it away to refit"; exit 1; }

$PY src/sensor_log.py logs/sensors_llama31_8b_l24_final.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Llama-3.1-8B (first 24 layers) full-train fit: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base $BASE --keep_layers 24 --adapter $POOL_ADAPTER \
    --final --repeat 5 --pool_rows 0 --lr 3e-5 --tag=-x-nopool-final
echo "== fit done $(date '+%F %T')"

test -s models/$NAME/adapter_model.safetensors
mkdir -p $OUT/$NAME
cp -al models/$NAME/adapter_config.json models/$NAME/adapter_model.safetensors $OUT/$NAME/
cp -al models/Llama-3.1-8B/LICENSE models/Llama-3.1-8B/USE_POLICY.md $OUT/$NAME/
cat > $OUT/dataset-metadata.json <<'JSON'
{
  "title": "NTL Llama-3.1-8B L24 mix final LoRA",
  "id": "ogrellier/ntl-llama31-8b-l24-mix-final",
  "licenses": [{"name": "other"}],
  "description": "Built with Llama. LoRA adapter (r=16, alpha 32) plus trained 18-class score head for Llama-3.1-8B (base, not Instruct) cut to its first 24 layers as a sequence classifier: one epoch on the open pool (Version 15) plus 43,828 public passages, then continued on all of train.csv x5 without pool rows (lr 3e-5, one pass). Applied by forward hooks in the Name That LLM submission script (no peft needed). The Llama 3.1 Community License (LICENSE file) applies."
}
JSON
echo "== upload folder ready: $OUT (not uploaded)"
