#!/usr/bin/env bash
# Local check of the Mistral member of src/latest_predict_seven_center.py through the Kaggle script's own loader:
# fp16, LoRA by forward hooks, 24 layers cut at load, tokenizer fingerprint. The script is run with train.csv as its
# test set (no SVM, no centred head, Mistral only), twice:
#   1. with the POOL adapter (models/Mistral-7B-v0.3-L24-lora-full-sf, never saw train.csv): its probabilities are
#      compared with the ones the training run saved (val_Mistral-7B-v0.3-L24-lora-full-sf.npy, bf16 with peft).
#      Expected, as for Llama / Danube / Gemma: balanced accuracy within about 0.002, same argmax on 99% of rows.
#   2. with the FULL-TRAIN adapter read from the upload folder (upload/ntl-mistral7b-l24-mix-final, the files sent
#      to Kaggle): no reference, it has seen train.csv; its accuracy there must simply be far above the pool one.
# GPU: about 2,700 texts x 2 passes on the RTX 3090, a few minutes each.
#
# Run 2026-11-27: see logs/check_seven_center_local.out.
#
#   scripts/check_seven_center_local.sh > logs/check_seven_center_local.out 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
ln -s "$PWD/train.csv" "$D/train.csv"
$PY -c "import pandas as pd; pd.read_csv('train.csv')[['id', 'text']].to_csv('$D/test.csv', index=False)"
COMMON="NTL_DATA_DIR=$D NTL_SKIP_SVM=1 NTL_CENTER=0 NTL_ONLY=mistral NTL_GPU_MEM=${NTL_GPU_MEM:-22GiB}"

echo "== 1. pool adapter"
env $COMMON NTL_OUT=$D/pool.parquet NTL_ADAPTER_MISTRAL=models/Mistral-7B-v0.3-L24-lora-full-sf $PY src/latest_predict_seven_center.py
echo "== 2. full-train adapter from the upload folder"
env $COMMON NTL_OUT=$D/final.parquet NTL_TF_DIR=upload/ntl-mistral7b-l24-mix-final $PY src/latest_predict_seven_center.py

$PY - "$D" <<'PYEOF'
import sys, numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bas
d = sys.argv[1]; train = pd.read_csv('train.csv'); labels = sorted(train.model.unique())
y = train.model.map({l: i for i, l in enumerate(labels)}).values
P, R = np.load(f'{d}/pool_probs_mistral.npy'), np.load('val_Mistral-7B-v0.3-L24-lora-full-sf.npy'); assert P.shape == R.shape == (len(y), 18), (P.shape, R.shape)
print(f'mistral, pool adapter: balanced accuracy {bas(y, P.argmax(1)):.4f} here, {bas(y, R.argmax(1)):.4f} in training; '
      f'same argmax on {(P.argmax(1) == R.argmax(1)).mean():.4f} of rows; probability difference mean {np.abs(P - R).mean():.5f}, max {np.abs(P - R).max():.4f}')
F = np.load(f'{d}/final_probs_mistral.npy'); assert F.shape == (len(y), 18)
print(f'mistral, full-train adapter from the upload folder: accuracy on train.csv (seen in training) {bas(y, F.argmax(1)):.4f}; same argmax as the pool adapter on {(F.argmax(1) == P.argmax(1)).mean():.4f} of rows')
PYEOF
