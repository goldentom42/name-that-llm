#!/usr/bin/env bash
# Local check of the three new members of src/latest_predict_six_center.py (Llama-3.1-8B L24, Danube3-4B, Gemma-2-9B
# L24) through the Kaggle script's own loader: fp16, LoRA by forward hooks, layers cut at load. The script is run with
# train.csv as its test set (no SVM, no centred head, no Qwen3-8B, no GLM) and each member's probabilities are compared
# with the ones its training run saved for the same adapter (val_<adapter>.npy, computed in bf16 with peft).
# Expected: the same balanced accuracy to a few hundredths of a point, argmax agreement above 99%, and few or no
# rows redone in bf16 (the "rows redone" line of each member; many for Gemma would make the T4 pass slow).
# GPU: about 2,700 texts x 3 models on the RTX 3090, a few minutes each. One model in memory at a time.
#
#   scripts/check_six_center_local.sh > logs/check_six_center_local.out 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
ln -s "$PWD/train.csv" "$D/train.csv"
$PY -c "import pandas as pd; pd.read_csv('train.csv')[['id', 'text']].to_csv('$D/test.csv', index=False)"

NTL_DATA_DIR=$D NTL_OUT=$D/sub.parquet NTL_SKIP_SVM=1 NTL_CENTER=0 NTL_ONLY=${NTL_ONLY:-llama,danube,gemma} \
NTL_GPU_MEM=${NTL_GPU_MEM:-22GiB} $PY src/latest_predict_six_center.py

$PY - "$D" <<'PYEOF'
import os, sys, numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bas
d = sys.argv[1]; train = pd.read_csv('train.csv'); labels = sorted(train.model.unique())
y = train.model.map({l: i for i, l in enumerate(labels)}).values
ref = {'llama': 'val_Llama-3.1-8B-L24-lora-full-x.npy', 'danube': 'val_h2o-danube3-4b-base-lora-full-x.npy', 'gemma': 'val_gemma-2-9b-L24-lora-full-x.npy'}
for k, f in ref.items():
    p = f'{d}/sub_probs_{k}.npy'
    if not os.path.exists(p): continue
    P, R = np.load(p), np.load(f); assert P.shape == R.shape == (len(y), 18), (P.shape, R.shape)
    print(f'{k}: balanced accuracy {bas(y, P.argmax(1)):.4f} here, {bas(y, R.argmax(1)):.4f} in training; '
          f'same argmax on {(P.argmax(1) == R.argmax(1)).mean():.4f} of rows; probability difference mean {np.abs(P - R).mean():.5f}, max {np.abs(P - R).max():.4f}')
PYEOF
