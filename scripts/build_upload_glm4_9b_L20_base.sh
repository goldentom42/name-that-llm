#!/usr/bin/env bash
# Build the 20-layer GLM-4-9B base (src/build_truncated_base.py, CPU) and upload it as a private Kaggle dataset
# ogrellier/ntl-glm4-9b-l20-base ("GLM-4-9B first 20 layers NTL base"). The upload starts only if the check passes.
#
#   nohup setsid scripts/build_upload_glm4_9b_L20_base.sh > logs/build_upload_glm4_9b_L20_base.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
OUT=upload/ntl-glm4-9b-l20-base

echo "== build: start $(date '+%F %T')"
.venv/bin/python src/build_truncated_base.py zai-org/glm-4-9b-hf 20 $OUT
cat > $OUT/dataset-metadata.json <<'JSON'
{
  "title": "GLM-4-9B first 20 layers NTL base",
  "id": "ogrellier/ntl-glm4-9b-l20-base",
  "licenses": [{"name": "other"}],
  "description": "glm-4-9b (zai-org/glm-4-9b-hf) cut to its first 20 decoder layers, saved as GlmForSequenceClassification (18 labels, score head untrained: the LoRA adapter dataset carries the trained one), bf16. Built with glm-4; the glm-4-9b License (LICENSE file) applies. Used by the Name That LLM GLM-4-9B L20 LoRA classifier."
}
JSON
echo "== upload: start $(date '+%F %T')"
.venv/bin/kaggle datasets create -p $OUT
echo "== uploads done $(date '+%F %T')"
