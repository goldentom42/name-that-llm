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
| Qwen2.5-1.5B, mixing, 5-fold average | 58.65% | 0.560 |
| ModernBERT LoRA, 5-fold average | 57.05% | 0.554 |
| 4-view n-gram LinearSVC, C=0.1 | 51.93% | |

Qwen3-8B mix folds: .609 .617 .617 .611 .601 (std 0.006). Plain average of the 4B and 8B OOF: 62.17% (agreement 72%).
SVM folds: .474 .513 .539 .524 .547. 4B + 8B + SVM, nested weights: **64.05%** (folds .622 .620 .644 .650 .665).

## Done 2026-11-13

1. **Qwen3-8B 5-fold mixing** (`src/qwen_mix_folds.py --base Qwen/Qwen3-8B-Base --adapter models/Qwen3-8B-Base-lora-full
   --folds 5 --save_folds --repeat 5 --pool_rows 20000 --lr 3e-5 --tag=-5fold`): CV + OOF for the blend, fold adapters
   for a Kaggle fold average (needs a fold-average 8B script: folds run one after another on the model split over 2 T4s).
   Fold adapters in models/Qwen3-8B-Base-lora-mix-5fold-fold{0..4}, OOF in oof_mix_Qwen3-8B-Base-5fold_full.npy.

## Next, cheapest first (ideas from the public 0.678 notebook, mathleteutd/0-678-embedding-expert-lora-pool)

1. **n-gram SVM follow-ups**: C sweep (~15 min each); Kaggle version that refits the views and SVM on CPU (~20-30 min).
2. **Clean the pool**: drop refusals, chat preambles, cut-off and multi-paragraph text, near-copies of train passages;
   audit kimi-k3 labels by source (kimi-k3 recall is 0.48 in our 4B OOF).
3. **Multi-depth readout**: hidden states at 8 depths with a plain and a prompt-centred head, instead of last token of
   the last layer. Needs retraining.
4. **Qwen3-Embedding-8B as a base**: their best single model (0.65 OOF; with WeMM-Embedding-4B 0.66). Full pool run + folds.
5. **Hard classes** (4B OOF recall): GLM/Fable group (glm-5.3 0.28, glm-5.3-flash 0.35, claude-fable-5 0.45),
   gemini-3.7-flash 0.31 (vs 3.8, likely near its limit), GPT-5.6 luna/sol/terra ~0.55, kimi-k3 0.48 / gpt-5.5 0.63.
   Raising the 4 worst to the median recall would give +6.4 points. Options: specialist model per family
   (probabilities replace the main model's within the family), family style re-ranking that keeps the family total,
   typography rules (e.g. spaced em dash only from models that use it in train).
6. **Pseudo-labelling the test set** inside the submission run (ModernBERT / 1.5B scale on T4s); test first on a held-out fold.

## Later

- **Nested blend**: weights chosen on 4 folds, scored on the 5th, over the OOF of all members.
- **Final submission**: each member refitted on all of train.csv (8B fit ~1h20), blended on Kaggle with the OOF weights.
- Already tried, no gain: marginal / class balancing, gemini-3.7 fixes, prompt grouping (Hungarian), DeBERTa mixing.

## Machine

- CPU overheats under all-core load even with the new Thermalright cooler (AVX2: 12 threads reach 95 C in 45 s).
  Check the BIOS (Ai Tweaker): MultiCore Enhancement -> Disabled (Enforce All Limits), power limits ~165 W, Vcore Auto,
  AVX offset Auto or 2-3; then rerun `OPENBLAS_CORETYPE=Haswell python src/cpu_stress_test.py --stages 4:60,8:120,12:120`.
- Until then: no all-core CPU jobs. GPU training with 2 CPU threads is fine.
- After each reboot, `sudo modprobe nct6775` for board voltages and fans in `src/sensor_log.py`.
