#!/usr/bin/env bash
# Pseudo-labelling test for the n-gram SVM (src/svm_pseudo_folds.py): three variants (all fold rows / the more
# confident half / that half at weight 3), each as 5 fold fits run in parallel (one thread each, ~6 min per fit when
# run alone), then the hill-climbing blend with the 8B no-pool mix and the GLM mix for the plain SVM and each variant.
# CPU only. Results in logs/svm_pseudo.out, OOF in oof_ngram_svm-pl-<variant>.npy.
#
#   nohup setsid scripts/run_svm_pseudo.sh > logs/svm_pseudo.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
Q=oof_mix_Qwen3-8B-Base-ep2-nopool_full.npy
G=oof_mix_glm-4-9b-hf-L20-lr5e-5-5fold_full.npy

echo "== start $(date '+%F %T')"
for V in all half half3; do
    echo "== variant $V: start $(date '+%F %T')"
    pids=()
    for K in 0 1 2 3 4; do $PY src/svm_pseudo_folds.py fold $K --variant $V & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p"; done
    $PY src/svm_pseudo_folds.py collect --variant $V
done
echo "== blends $(date '+%F %T')"
for S in oof_ngram_svm-C0.1.npy oof_ngram_svm-pl-all.npy oof_ngram_svm-pl-half.npy oof_ngram_svm-pl-half3.npy; do
    echo "-- $S"; OMP_NUM_THREADS=2 $PY src/blend_hill_climb.py $Q $G $S --quiet
done
echo "== done $(date '+%F %T')"
