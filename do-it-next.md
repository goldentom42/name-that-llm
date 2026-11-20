# Do it next

Rules: choose on local 5-fold CV (GroupKFold by prompt_id, same splits everywhere, `logs/cv_scores.csv`), never on
data a model has seen, never on the public LB. Each new member must bring its OOF predictions for the blend.

## Where we stand (2026-11-13)

| Model | 5-fold CV | Public LB |
|---|---|---|
| 8B mix + GLM L20 mix + n-gram SVM, full-train fits, log-prob weights 1 / 0.8 / 2.6 | 64.42% (nested) | **0.613** |
| Qwen3-8B, mixing, 5-fold average | **61.09%** | **0.593** |
| Qwen3-8B, mixing, full-train fit | | 0.591 |
| Qwen3-4B, mixing, 5-fold average | 60.35% | 0.578 |
| GLM-4-9B first 20 layers, mixing (from the lr 5e-5 pool adapter) | 59.87% | |
| Qwen3-8B, pool only, 2nd epoch (lr 5e-5 from the epoch-1 adapter, seed 1; never saw train.csv) | **61.75%** | |
| Qwen3-8B, mixing from the 2nd-epoch adapter, 5-fold | 61.31% | |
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

1. **GLM-4-9B, first 20 layers: finish it.** Pool runs at peak lr 1e-4 and 5e-5 both 59.02% on train.csv (both dip at
   eval 5, same batches; block 5 composition ordinary except a little more gemini-3.7-flash weight). 5-fold mixing from
   the 5e-5 adapter: 59.87% (folds .583 .581 .622 .609 .597), agreement with the 8B 67.5% (4B: 72.3%). Nested blends
   (log-probabilities, grid to 3): 8B + GLM 63.46%, 8B + 4B 61.16%, **8B + GLM + SVM 64.42%** (folds .624 .631 .659
   .656 .651); the 4B gets weight 0 once GLM is in. Done 2026-11-18: full-train fit
   (`scripts/run_glm4_9b_final.sh`, 44 min) -> models/glm-4-9b-hf-L20-lora-mix-lr5e-5-final; 20-layer base built
   (`src/build_truncated_base.py`, hidden states identical to the cut-at-load model) and uploaded as the private
   dataset "GLM-4-9B first 20 layers NTL base" (ogrellier/ntl-glm4-9b-l20-base). 2026-11-19: adapter uploaded as "GLM-4-9B L20 NTL
   mix final LoRA" (ogrellier/ntl-glm4-9b-l20-mix-final); Kaggle script `src/latest_predict_8b_glm_svm.py` (8B + GLM +
   SVM full-train fits, log-prob weights 1 / 0.8 / 2.6 = mean of per-fold grid weights, input check up front). Submitted
   2026-11-19: **public LB 0.613** (8B alone 0.593). **Attach the open pool at Kaggle Version 15** (2026-11-05, notes "v13",
   212,623 rows, md5 41adf896405fccc93176f0171f6879a3: the one all CV used); later versions 16 (11-09), 17 (11-13), 18
   (11-18, 231,036 rows) add and remove rows.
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

## Done 2026-11-19 / 20

- **Qwen3-8B second pool epoch** (`scripts/run_qwen3_8b_ep2.sh`, 8h40): 61.75% on train.csv (folds .613 .609 .635 .619
  .612) vs 60.09% after epoch 1. **5-fold mixing from it** (`scripts/run_qwen3_8b_ep2_folds.sh`, 6h10, same settings as
  epoch 1): 61.31% (folds .604 .611 .633 .617 .601), below the pool-only adapter: mixing gains ~0 (epoch 1: +1.0),
  training loss 0.37 vs 0.65. To test on fold 0: gentler mixing (fewer repeats, lower lr), no pool rows, or the ~18.7k
  rows new in pool versions 16-18 as replay instead of 20k already-seen rows.
- **Qwen3-14B-Base in 4-bit NF4** (`--nf4`, `scripts/run_qwen3_14b_nf4_pilot.sh`): 50k-row pilot 53.65% vs 52.20% for
  the 8B pilot (4.3 rows/s, 3h30); agreement with the 8B pilot 70.5% (GLM 64.8%), equal blend with the 8B 54.4% (GLM
  54.6%). A full run would be ~14 h pool + ~10 h folds and 4-bit on the T4s; not started.
- **Hill-climbing blend** `src/blend_hill_climb.py` (port of the Home Credit stacker_std.py: balanced accuracy, log-prob
  blend, weights in [-1, 1], GroupKFold by prompt, mean of the 5 fold weights). 8B + GLM mix + SVM, stacked OOF: 8B
  epoch-2 pool **65.24%** (weights 0.20 / 0.20 / 0.60), epoch-1 mix 64.65%, epoch-2 mix 64.79%; the ranking changes with
  the method (grid and an earlier climber put the epoch-2 mix first), gaps 0.1-0.6 within fold std ~1.6. All 14 models
  together: 65.31%, no better.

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
