# Do it next

Rules: choose on local 5-fold CV (GroupKFold by prompt_id, same splits everywhere, `logs/cv_scores.csv`), never on
data a model has seen, never on the public LB. Each new member must bring its OOF predictions for the blend.

## Where we stand (2026-11-13)

| Model | 5-fold CV | Public LB |
|---|---|---|
| Qwen3-8B, mixing, 5-fold average | **61.09%** | **0.593** |
| Qwen3-8B, mixing, full-train fit | | 0.591 |
| Qwen3-4B, mixing, 5-fold average | 60.35% | 0.578 |
| Qwen3-8B, pool only | 60.09% | 0.569 |
| Qwen3-Embedding-8B, pool only (train.csv, unseen) | 58.73% | 0.564 |
| 50/50 Qwen3-8B + Qwen3-Embedding-8B full-train fits | | 0.591 |
| Qwen2.5-1.5B, mixing, 5-fold average | 58.65% | 0.560 |
| ModernBERT LoRA, 5-fold average | 57.05% | 0.554 |
| 4-view n-gram LinearSVC, C=0.1, full-train fit (LB) | 51.93% | 0.444 |

Qwen3-8B mix folds: .609 .617 .617 .611 .601 (std 0.006). Plain average of the 4B and 8B OOF: 62.17% (agreement 72%).
SVM folds: .474 .513 .539 .524 .547. 4B + 8B + SVM, nested weights: **64.05%** (folds .622 .620 .644 .650 .665).

## Done 2026-11-13

1. **Qwen3-8B 5-fold mixing** (`src/qwen_mix_folds.py --base Qwen/Qwen3-8B-Base --adapter models/Qwen3-8B-Base-lora-full
   --folds 5 --save_folds --repeat 5 --pool_rows 20000 --lr 3e-5 --tag=-5fold`): CV + OOF for the blend, fold adapters
   for a Kaggle fold average (needs a fold-average 8B script: folds run one after another on the model split over 2 T4s).
   Fold adapters in models/Qwen3-8B-Base-lora-mix-5fold-fold{0..4}, OOF in oof_mix_Qwen3-8B-Base-5fold_full.npy.

## Next, cheapest first (ideas from the public 0.678 notebook, mathleteutd/0-678-embedding-expert-lora-pool)

1. **GLM-4-9B, first 20 layers** (`src/train_qwen_lora.py zai-org/glm-4-9b-hf --keep_layers 20`): pilot 51.8% on train.csv
   (Qwen3-4B pilot 49.7%), agreement with Qwen pilots 64-65% (Qwen 4B vs 8B: 71%), 50/50 with the Qwen3-4B pilot 53.2%.
   Full pool run started 2026-11-17 09:15 (~4h45); eval 4 (step 6,644) 51.7% vs Qwen3-4B 55.5% at the same step, but
   blending it with the 8B mix OOF already gives +1.3 points (agreement 60%). Then 5-fold mixing
   (`src/qwen_mix_folds.py --base zai-org/glm-4-9b-hf --keep_layers 20 --adapter models/glm-4-9b-hf-L20-lora-full`)
   and a Kaggle script (truncated base uploaded as a dataset, ~9 GB).
2. **Clean the pool**: drop refusals, chat preambles, cut-off and multi-paragraph text, near-copies of train passages;
   audit kimi-k3 labels by source (kimi-k3 recall is 0.48 in our 4B OOF).
3. **Multi-depth readout**: hidden states at 8 depths with a plain and a prompt-centred head, instead of last token of
   the last layer. Needs retraining.
4. **Other families at 4B scale**, if GLM pays off: Phi-4-mini (open), WeMM-Embedding-4B (Qwen3.5 backbone, custom code),
   SmolLM3-3B-Base; Gemma-3-4B / Llama-3.2-3B are gated on HF.
5. **Hard classes** (4B OOF recall): GLM/Fable group (glm-5.3 0.28, glm-5.3-flash 0.35, claude-fable-5 0.45),
   gemini-3.7-flash 0.31 (vs 3.8, likely near its limit), GPT-5.6 luna/sol/terra ~0.55, kimi-k3 0.48 / gpt-5.5 0.63.
   Raising the 4 worst to the median recall would give +6.4 points. Options: specialist model per family
   (probabilities replace the main model's within the family), family style re-ranking that keeps the family total,
   typography rules (e.g. spaced em dash only from models that use it in train).
6. **Pseudo-labelling the test set** inside the submission run (ModernBERT / 1.5B scale on T4s); test first on a held-out fold.

## Later

- **Final blend: OOF hill climbing per fold.** For each fold k, hill climbing (greedy forward selection with
  replacement) on the OOF of the 4 other folds gives weights w_k; fold k is scored with w_k (nested CV score), and the
  submission uses the mean of the 5 w_k on the full-train fits (every member refitted on all of train.csv: 8B mix
  final done, SVM refits inside its Kaggle script, GLM needs `qwen_mix_folds.py --final --keep_layers 20`, ~50 min). Log-probabilities (2026-11-17, grid search, nested:
  8B mix + GLM pool + SVM 63.94% in log space vs 63.09% in probabilities; 4B and Embedding-8B add nothing once GLM is
  in). One committed blend script for every number: today's 8B + 4B + SVM gives 62.24% nested vs 64.05% above (method
  not the same).
- **Final submission**: each member refitted on all of train.csv (8B fit ~1h20), blended on Kaggle with the OOF weights.
- Done: n-gram SVM C sweep (C=0.1 best) and Kaggle refit script (LB 0.444, large CV-LB drop: weight it with care).
- Already tried, no gain: Qwen3-Embedding-8B (pool 58.73%, 80% agreement with the 8B, LB 0.564; 50/50 full-train
  blend with the 8B LB 0.591 = 8B alone), marginal / class balancing, gemini-3.7 fixes, prompt grouping (Hungarian), DeBERTa mixing.

## Machine

- 2026-11-14, after the BIOS changes and tighter cooler mounting (AVX2 test): 4 threads 56 C, 8 threads 62 C,
  12 threads 64 C for 2 min, 24 threads 64-65 C for 10 min, no reset, fans quiet (yesterday 12 threads hit 95 C in
  45 s). Logs: logs/cpu_stress_bios*.out. All-core CPU jobs are fine again.
- After each reboot, `sudo modprobe nct6775` for board voltages and fans in `src/sensor_log.py`.
