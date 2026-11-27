#!/usr/bin/env bash
# Pilot of Phi-4-mini (Microsoft, 3.8B, 32 layers, width 3072; instruction-tuned, there is no base version), all
# layers, on the 50,000 pool rows of every other pilot: default --rows 50000 and --seed 0 (same pool rows, same
# batches), lr 1e-4, LoRA r16, bs 16, maxlen 384, last-token head, AdamW + cosine schedule, 4 evaluations on
# train.csv (never trained on). A new family with its own tokenizer (200k vocabulary).
# To compare with the pilots of Llama-3.1-8B L24 (0.5387), Qwen3-14B L24 (0.5291), Qwen3-8B (0.5220), GLM-4-9B L20
# (0.5180), Qwen3-4B (0.4969, the same size class) and Qwen2.5-1.5B (0.4787), and for agreement / blends with them.
# Base: models/Phi-4-mini-instruct, from Hugging Face microsoft/Phi-4-mini-instruct at commit cfbefacb (MIT, not
# gated; weights and tokenizer only, the repo's custom code files are not downloaded and not needed: transformers has
# Phi3ForSequenceClassification). Not on Kaggle Models: a submission would need the base uploaded as a dataset.
# LoRA targets for this model: qkv_proj, o_proj, gate_up_proj, down_proj (Phi fuses the attention projections).
# Expected duration: about 1h20 on the RTX 3090 (the Qwen3-4B pilot took 82 min; not measured for this model).
#
# Run 2026-11-27 12:55-13:57 (62 min, 14.9 rows/s): 0.4824, the lowest pilot after the 1.5B; pilot blends lose with
# it. To read in the first minutes of the log: the "LoRA targets: ['qkv_proj', 'o_proj', 'gate_up_proj',
# 'down_proj']" line, the load report (only score.weight missing; lm_head may be listed as unexpected), the "longest
# batch ok" line and the "speed ... rows/s -> ... min" line.
#
# Adapter in models/Phi-4-mini-instruct-lora-pilot/, train.csv predictions in val_Phi-4-mini-instruct-lora-pilot.npy,
# evaluations in logs/Phi-4-mini-instruct-lora-pilot.jsonl. Resumable.
#
#   nohup setsid scripts/run_phi4_mini_pilot.sh > logs/phi4_mini_pilot.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python

[ -s models/Phi-4-mini-instruct/model-00002-of-00002.safetensors ] || { echo "missing models/Phi-4-mini-instruct (Hugging Face microsoft/Phi-4-mini-instruct)"; exit 1; }

$PY src/sensor_log.py logs/sensors_phi4_mini_pilot.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

echo "== Phi-4-mini pilot: start $(date '+%F %T')"
$PY src/train_qwen_lora.py models/Phi-4-mini-instruct --tag=-pilot --ckpt_every 500 --resume
echo "== Phi-4-mini pilot: done $(date '+%F %T')"
