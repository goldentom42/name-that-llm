#!/usr/bin/env bash
# Mistral-7B-v0.3 (first 24 layers): full-train fit for a submission, with schedule-free AdamW in the mixing. The pool
# adapter (models/Mistral-7B-v0.3-L24-lora-full-sf, 0.6195 on train.csv) is continued on all of train.csv x5 without
# pool rows, one pass at lr 3e-5 constant after 42 warm-up steps (qwen_mix_folds.py --final --opt sf); the saved
# adapter holds the averaged weights. 13,495 rows, 844 steps, about 25 min on the RTX 3090 (1.78 s/step measured).
# This is the recipe scored by scripts/run_mistral7b_l24_sfmix_folds.sh: OOF 0.6147 alone (pool-only 0.6195), nested
# blend of the six mixed members 0.6617 -> 0.6672 with it.
#
# To read in the first minutes of the log: the load report (score.weight missing, lm_head.weight unexpected), the
# adapter check line, the "optimizer: schedule-free AdamW ..." line, "fold 0: train rows 2699 x5 + pool 0" and the
# step-50 / step-200 speed lines.
# NO SCORE: every train.csv row is trained on, so this adapter cannot be evaluated locally.
#
# Adapter in models/Mistral-7B-v0.3-L24-lora-mix-sfmix-nopool-final/, copied (hard links) to
# upload/ntl-mistral7b-l24-mix-final/ with its Kaggle metadata. The upload is NOT done here, and
# src/latest_predict_six_center.py does not know Mistral yet.
#
# Run 2026-11-27 10:35-11:01 (26 min); adapter uploaded as ogrellier/ntl-mistral7b-l24-mix-final.
#
#   nohup setsid scripts/run_mistral7b_l24_sfmix_final.sh > logs/mistral7b_l24_sfmix_final.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
BASE=models/Mistral-7B-v0.3
POOL_ADAPTER=models/Mistral-7B-v0.3-L24-lora-full-sf
NAME=Mistral-7B-v0.3-L24-lora-mix-sfmix-nopool-final
OUT=upload/ntl-mistral7b-l24-mix-final

[ -f "$BASE/config.json" ] || { echo "missing $BASE/config.json"; exit 1; }
[ -s "$POOL_ADAPTER/adapter_model.safetensors" ] || { echo "missing pool adapter $POOL_ADAPTER"; exit 1; }
[ -s "val_$(basename $POOL_ADAPTER).npy" ] || { echo "missing val_$(basename $POOL_ADAPTER).npy (read by qwen_mix_folds.py)"; exit 1; }
[ ! -e "models/$NAME" ] || { echo "models/$NAME already exists: move it away to refit"; exit 1; }

$PY src/sensor_log.py logs/sensors_mistral7b_l24_sfmix_final.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Mistral-7B-v0.3 (first 24 layers) full-train fit: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base $BASE --keep_layers 24 --adapter $POOL_ADAPTER \
    --final --repeat 5 --pool_rows 0 --lr 3e-5 --opt sf --tag=-sfmix-nopool-final
echo "== fit done $(date '+%F %T')"

test -s models/$NAME/adapter_model.safetensors
mkdir -p $OUT/$NAME
cp -al models/$NAME/adapter_config.json models/$NAME/adapter_model.safetensors $OUT/$NAME/
cat > $OUT/dataset-metadata.json <<'JSON'
{
  "title": "NTL Mistral-7B L24 mix final LoRA",
  "id": "ogrellier/ntl-mistral7b-l24-mix-final",
  "licenses": [{"name": "apache-2.0"}],
  "description": "LoRA adapter (r=16, alpha 32) plus trained 18-class score head for Mistral-7B-v0.3 (base, not Instruct) cut to its first 24 layers as a sequence classifier: one epoch on the open pool (Version 15) with schedule-free AdamW, then continued on all of train.csv x5 without pool rows (lr 3e-5, one pass, schedule-free AdamW). Applied by forward hooks in the Name That LLM submission script (no peft needed)."
}
JSON
echo "== upload folder ready: $OUT (not uploaded)"
