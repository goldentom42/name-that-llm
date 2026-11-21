#!/usr/bin/env bash
# Full-train fit of the submission's 8B member: the Qwen3-8B second-pool-epoch adapter (models/Qwen3-8B-Base-lora-full-ep2)
# continued on all of train.csv x5, no pool rows, lr 3e-5, one pass (the recipe of the 5-fold run, 62.50% CV), then
# uploaded as the private Kaggle dataset "NTL Qwen3-8B ep2 nopool final LoRA" (ogrellier/ntl-qwen3-8b-ep2-nopool-final).
# About 35 min fit + upload. Adapter in models/Qwen3-8B-Base-lora-mix-ep2-nopool-final/.
#
#   nohup setsid scripts/run_qwen3_8b_ep2_nopool_final.sh > logs/qwen3_8b_ep2_nopool_final.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
NAME=Qwen3-8B-Base-lora-mix-ep2-nopool-final
OUT=upload/ntl-qwen3-8b-ep2-nopool-final

$PY src/sensor_log.py logs/sensors_qwen3_8b_ep2_nopool_final.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Qwen3-8B epoch-2 no-pool full-train fit: start $(date '+%F %T')"
$PY src/qwen_mix_folds.py --base Qwen/Qwen3-8B-Base --adapter models/Qwen3-8B-Base-lora-full-ep2 \
    --final --repeat 5 --pool_rows 0 --lr 3e-5 --tag=-ep2-nopool-final
echo "== fit done $(date '+%F %T')"

test -s models/$NAME/adapter_model.safetensors
mkdir -p $OUT/$NAME
cp models/$NAME/adapter_config.json models/$NAME/adapter_model.safetensors $OUT/$NAME/
cat > $OUT/dataset-metadata.json <<'JSON'
{
  "title": "NTL Qwen3-8B ep2 nopool final LoRA",
  "id": "ogrellier/ntl-qwen3-8b-ep2-nopool-final",
  "licenses": [{"name": "other"}],
  "description": "LoRA adapter (r=16, alpha 32, all attention/MLP projections) plus trained 18-class score head for Qwen3-8B-Base as a sequence classifier: two epochs on the open pool, then continued on all of train.csv x5 without pool rows (lr 3e-5, one pass). Applied by forward hooks in the Name That LLM submission script (no peft needed)."
}
JSON
echo "== upload: start $(date '+%F %T')"
.venv/bin/kaggle datasets create -p $OUT --dir-mode zip
echo "== upload done $(date '+%F %T')"
