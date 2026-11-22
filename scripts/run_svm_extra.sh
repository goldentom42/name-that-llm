#!/usr/bin/env bash
# Extra-data test for the n-gram SVM (src/svm_extra_folds.py): prep (vectorisers refitted on the pool and checked
# against the cached matrices, ~15-20 min), then five variants (regen / blocks / dhruv / v18 / all), each as 5 fold
# fits run in parallel (one thread each, ~7 min), then the hill-climbing blend with the 8B no-pool mix and the GLM
# mix for the plain SVM and each variant. CPU only. Results in logs/svm_extra.out, OOF in oof_ngram_svm-extra-<v>.npy.
#
#   nohup setsid scripts/run_svm_extra.sh > logs/svm_extra.out 2>&1 < /dev/null &
#   SKIP_PREP=1 scripts/run_svm_extra.sh all      # one variant, prep already done
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
Q=oof_mix_Qwen3-8B-Base-ep2-nopool_full.npy
G=oof_mix_glm-4-9b-hf-L20-lr5e-5-5fold_full.npy
VS="${*:-regen blocks dhruv v18 all}"  # variants to run (arguments), all five by default

echo "== start $(date '+%F %T')"
if [ "${SKIP_PREP:-0}" = 1 ]; then echo "prep skipped (already done)"; else $PY src/svm_extra_folds.py prep; fi
for V in $VS; do
    echo "== variant $V: start $(date '+%F %T')"
    pids=()
    for K in 0 1 2 3 4; do $PY src/svm_extra_folds.py fold $K --variant $V & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p"; done
    $PY src/svm_extra_folds.py collect --variant $V
done
echo "== blends $(date '+%F %T')"
for S in oof_ngram_svm-C0.1.npy $(for V in $VS; do echo oof_ngram_svm-extra-$V.npy; done); do
    echo "-- $S"; OMP_NUM_THREADS=2 $PY src/blend_hill_climb.py $Q $G $S --quiet
done
echo "== done $(date '+%F %T')"
