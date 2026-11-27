#!/usr/bin/env bash
# Specialist for the pair gemini-3.7-flash / gemini-3.8-flash: Llama-3.1-8B cut to 24 layers, fresh LoRA and a
# 2-output head, trained on the pool rows of these two classes only (--classes): 26,049 rows (3,541 + 22,508),
# 1,629 steps, one epoch. Pool stage only: train.csv is never trained on, so the predictions on its 300 passages of
# the pair (150 + 150) are on unseen text. Recipe of the pool epochs: LoRA r16, lr 1e-4, AdamW + cosine schedule,
# bs 16, maxlen 384, last-token head, seed 0, class-balanced weights (a 3.7 row weighs 6.4 times a 3.8 row),
# 4 evaluations.
# Why: in the seven-member blend (0.6654) gemini-3.7-flash has 0.30 recall and half of its passages go to 3.8-flash.
# Planned use: after the blend, on the passages whose top class is one of the two, new gap = blend gap + lambda x
# specialist gap, lambda chosen nested on the folds. Not built yet.
# Scores to beat on the 300 passages (pair accuracy = the two classes' columns only): blend 0.617, 8B mix OOF 0.650,
# Qwen3-8B pool-only 0.630, Gemma 0.600, SVM 0.593, Llama 0.580, Mistral 0.570. With 300 passages, a difference under
# about 0.05 is not evidence. The pool-only models all lean to 3.8-flash (3.7 recall 0.27-0.43); the one that saw
# train.csv does not (0.62 / 0.68).
# Expected duration: about 45 min on the RTX 3090 (Llama L24 epoch: 10.9 rows/s).
#
# Run 2026-11-27 07:01-07:50 (48 min): 0.520 / 0.517 / 0.567 / 0.577 on the pair, below every existing model; no
# use. To read in the first minutes of the log: the line "specialist on 2 classes: 26049 of the 212623 rows
# kept: gemini-3.7-flash 3541, gemini-3.8-flash 22508", the load report (score.weight missing and lm_head.weight
# unexpected), "scores below: the 300 train.csv passages of these classes (240 in the selection prompts)", the
# "longest batch ok" line and the "speed ... rows/s -> ... min" line.
#
# Adapter in models/Llama-3.1-8B-L24-lora-spec-gem37-38/, predictions in val_Llama-3.1-8B-L24-lora-spec-gem37-38.npy
# (2,699 rows x 2 columns: every train.csv passage, columns gemini-3.7-flash, gemini-3.8-flash), evaluations in
# logs/Llama-3.1-8B-L24-lora-spec-gem37-38.jsonl ("all" = accuracy on the 300 passages). Resumable.
#
#   nohup setsid scripts/run_llama31_8b_l24_spec_gem37_38.sh > logs/llama31_8b_l24_spec_gem37_38.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

$PY src/sensor_log.py logs/sensors_llama31_8b_l24_spec_gem37_38.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Llama-3.1-8B L24 specialist gemini-3.7-flash / 3.8-flash: start $(date '+%F %T')"
$PY src/train_qwen_lora.py models/Llama-3.1-8B --keep_layers 24 --rows 0 --epochs 1 --evals 4 \
    --classes gemini-3.7-flash,gemini-3.8-flash --tag=-spec-gem37-38 --ckpt_every 500 --resume
echo "== Llama-3.1-8B L24 specialist gemini-3.7-flash / 3.8-flash: done $(date '+%F %T')"
