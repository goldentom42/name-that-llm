# Do it next

Rules: choose on local 5-fold CV (GroupKFold by prompt_id, same splits everywhere, `logs/cv_scores.csv`), never on
data a model has seen, never on the public LB. Each new member must bring its OOF predictions for the blend.

## Where we stand (2026-11-21)

| Model | 5-fold CV | Public LB |
|---|---|---|
| The row below with the blend weights refitted after the stage (qwen8b .128, glm .088, svm .294, llama .103, danube .132, gemma .175, mistral .080; `src/latest_predict_seven_center_glm2.py` as committed in 592f550) | 0.7076 without the head (.694 .687 .713 .711 .732), +0.0029 over the row below | **0.685** (2026-11-30; best so far; +0.008 over the row below, about 1.5 times the paired noise of these two submissions) |
| Seven members, head weight 0.75, + second version of the GLM likelihood stage (public 0.716 notebook; `src/latest_predict_seven_center_glm2.py` as committed in 26d3d5d, previous blend weights) | 0.7046 without the head (.702 .683 .713 .709 .716); 0.705 to 0.716 with it on the simulated test sets | **0.677** (2026-11-29; +0.013 over the row below) |
| Seven members, head weight 0.75, + GLM likelihood stage of the public 0.702 notebook (`src/latest_predict_seven_center_glm.py`) | none (stage head fitted by its authors on all of train.csv) | **0.664** (2026-11-28; +0.020 over the row below, about twice the ±0.009 noise) |
| Seven members, same as the row below but head weight 0.75 (`src/latest_predict_seven_center.py` as committed) | 0.6672 without the head; head at 0.75 vs 0.5: +0.0000 to +0.0045 on the simulated test sets | **0.644** (2026-11-27; +0.003 over the same blend at 0.5, +0.002 over six members, both inside the ±0.009 noise) |
| Seven members: the six below + Mistral-7B-v0.3 L24 (schedule-free mixing), all full-train fits, weights fitted on the seven-member all-mixed OOF (`src/latest_predict_seven_center.py`), head weight still 0.5 (the 0.75 re-tune not yet submitted) | 0.6672 without the head (six members 0.6617: +0.0055) | 0.641 (2026-11-27; six members 0.642: -0.001, inside the ±0.009 noise) |
| Six members, all LLMs fitted on train.csv, weights fitted on the all-mixed OOF (SVM .457; `src/latest_predict_six_center.py`, FULL_TRAIN_NEW = True) | 0.6617 without the head (stacked, all-mixed OOF) | **0.642** (2026-11-26) |
| Six members, all LLMs fitted on train.csv: same adapters but the weights fitted on the pool-only OOF (SVM .397) (`src/latest_predict_six_center.py`, FULL_TRAIN_NEW = True) | weights not matched to these adapters | **0.639** (2026-11-25) |
| Six members: 8B + GLM full-train fits, Llama L24 / Danube / Gemma L24 pool-only adapters, SVM, pair-centred head (`src/latest_predict_six_center.py`) | 0.6624 without the head (stacked; three-member blend 0.6554) | **0.633** (2026-11-25, run just under 3 h) |
| The same + pair-centred head on the 8B features, TF-IDF pairs, weight 0.5 (`src/latest_predict_8b_glm_svm_center.py`) | 0.669 if 2 passages per prompt, 0.658 if 80% are alone (simulated test sets, nested) | **0.624** (2026-11-22) |
| 8B epoch-2 no-pool mix + GLM L20 mix + n-gram SVM, full-train fits, hill-climbing weights 0.219 / 0.223 / 0.558 (`src/latest_predict_8b_nopool_glm_svm.py`) | **0.6554** (stacked OOF) | **0.613** |
| 8B mix + GLM L20 mix + n-gram SVM, full-train fits, log-prob weights 1 / 0.8 / 2.6 | 0.6442 (nested) | **0.613** |
| Qwen3-8B, mixing from the 2nd-epoch adapter without pool rows, 5-fold | **0.6250** | |
| Qwen3-8B, mixing, 5-fold average | **0.6109** | **0.593** |
| Qwen3-8B, mixing, full-train fit | | 0.591 |
| Qwen3-4B, mixing, 5-fold average | 0.6035 | 0.578 |
| GLM-4-9B first 20 layers, mixing (from the lr 5e-5 pool adapter) | 0.5987 | |
| Qwen3-8B, pool only, 2nd epoch (lr 5e-5 from the epoch-1 adapter, seed 1; never saw train.csv) | **0.6175** | |
| Qwen3-8B, mixing from the 2nd-epoch adapter, 5-fold | 0.6131 | |
| Qwen3-8B, pool only | 0.6009 | 0.569 |
| Qwen3-Embedding-8B, pool only (train.csv, unseen) | 0.5873 | 0.564 |
| 50/50 Qwen3-8B + Qwen3-Embedding-8B full-train fits | | 0.591 |
| Qwen2.5-1.5B, mixing, 5-fold average | 0.5865 | 0.560 |
| ModernBERT LoRA, 5-fold average | 0.5705 | 0.554 |
| 4-view n-gram LinearSVC, C=0.1, full-train fit (LB) | 0.5193 | 0.444 |

Scores are written as on the leaderboard (0.642 = 64.2% balanced accuracy) in this table and the comparison below;
the detailed notes further down still use percent.

Three members -> six members, same scale on both sides:

| | Three members | Six members | Gain | Noise |
|---|---|---|---|---|
| Public LB | 0.624 | 0.642 | +0.018 | ±0.009 (same model resubmitted) |
| 5-fold CV | 0.6554 | 0.6617 | +0.0063 | ±0.013 to 0.018 (spread between folds; the fold-by-fold gain is not computed) |

Qwen3-8B mix folds: .609 .617 .617 .611 .601 (std 0.006). Plain average of the 4B and 8B OOF: 62.17% (agreement 72%).
SVM folds: .474 .513 .539 .524 .547. 4B + 8B + SVM, nested weights: **64.05%** (folds .622 .620 .644 .650 .665).

## Done 2026-11-13

1. **Qwen3-8B 5-fold mixing** (`src/qwen_mix_folds.py --base Qwen/Qwen3-8B-Base --adapter models/Qwen3-8B-Base-lora-full
   --folds 5 --save_folds --repeat 5 --pool_rows 20000 --lr 3e-5 --tag=-5fold`): CV + OOF for the blend, fold adapters
   for a Kaggle fold average (needs a fold-average 8B script: folds run one after another on the model split over 2 T4s).
   Fold adapters in models/Qwen3-8B-Base-lora-mix-5fold-fold{0..4}, OOF in oof_mix_Qwen3-8B-Base-5fold_full.npy.

## Plan (2026-11-21), in this order

From our own history and from reading the public 0.702 stack (alexchilton/name-that-llm-0-702-all-public-what-failed,
in `ext_kernels/alexchilton-0702/`; read for ideas, not forked). Each step is judged on 5-fold CV and starts only on
the user's go.

1. **Multi-depth readout on truncated backbones.** Every strong reader in the 0.702 stack reads hidden states at 8
   depths (layers 2, 4, 6, 8, 12, 16, 20, 24) of a truncated model (Qwen3-8B 24 layers, Qwen3-14B 27 layers,
   Llama-3.1-8B 24 layers) instead of the last token of the last layer. Truncation also lets a 14B fit the T4s
   without 4-bit and cuts training time. First test: the 8B at 24 layers with the multi-depth head on the 50k-row
   pilot, against the 8B pilot (52.20%).
   **Done 2026-11-21** (`scripts/run_qwen3_8b_l24_pilots.sh`, 50k pool rows, 84 min each vs 133 for 36 layers),
   balanced accuracy on train.csv, never trained on it: 36 layers last-token 52.20% (folds .515 .524 .515 .543 .513),
   **24 layers last-token 51.83%** (.511 .520 .517 .500 .543), 24 layers multi-depth 51.31% (.478 .509 .507 .515
   .556). The cut costs nothing measurable and trains 1.6x faster; the multi-depth head (`--depths`, mean over tokens
   at 8 depths, LayerNorm per depth, one linear layer) brings no gain at pilot scale. Agreement 24-last vs 36-last
   73.6% (equal blend 53.79%), 24-md vs 24-last 70.0% (52.79%), all three 54.09%; with the GLM pilot: 36-last 54.61%,
   24-last 54.35%, 24-md 54.01%. Not pursued as is; the 24-layer cut is the useful result (cheaper pool epochs, and
   a 14B cut the same way could fit the T4s without 4-bit).
   **Qwen3-14B cut to 24 of 40 layers, full precision, same pilot** (`scripts/run_qwen3_14b_l24_pilot.sh`, 7.0
   rows/s, ~2h10, peak 21.1 GiB; 27 layers do not fit the 3090 at bs 16; needs `--eval_bs 16`): **52.91%** (folds .519
   .522 .533 .513 .558) vs 53.64% for the 40-layer 4-bit pilot and 52.20% for the 8B. Agreement with the 8B pilot
   68.3%, with the GLM pilot 66.1%. Equal blends of pilots: 8B + GLM 54.61%, 14B-L24 + 8B + GLM 55.61%, 14B-4bit +
   8B + GLM 55.83%. A full pool epoch would take ~9 h.
2. **Centring inside test-time prompt clusters.** The stack embeds the test texts, clusters them into pseudo-prompts
   (similarity 0.70, at most 18 per cluster) and adds centred heads for rows in clusters of 2 or more. Their board
   results: plain heads 0.560, clusters + centred heads 0.567, "twin" rule (plain + 1.5 x centred) 0.588; Hungarian
   assignment lost every time (-0.009 to -0.017, as we found). **Score it on 2 passages per prompt**, not 18: their
   blend had 68.65% nested CV with full groups and 0.56 on the board; a forum comment (GoPain, discussion 753177)
   reports that 2-per-prompt OOF tracks the board (correlation 0.91 vs 0.13).
   **Set aside 2026-11-21**: we tried centred features early on (`src/center_sim.py`, Qwen2.5-1.5B features centred
   within the true prompts, all 18 passages) and it brought nothing (user's recollection; no log kept), so the
   weaker few-passages-per-prompt case is not worth testing.
   **Probe 2026-11-22, positive** (`src/center_probe_extract.py`, `src/center_probe.py`, `logs/center_probe.out`;
   12 min of GPU for the features, 1 min for the heads). Features of the existing 8B no-pool fold adapters (mean
   pooling at depths 8/16/24/30/36 + last token, 24,576 values), L2 logistic regression fitted on 4 prompt folds, its
   log-probabilities added to a base with a weight; L2 and weight chosen on the 4 other folds. Features taken from
   the adapter that did not train on the row ("heldout"):
   | head input | 8B alone 62.50% | 3-member blend 65.53% (.657 .624 .685 .667 .643) |
   |---|---|---|
   | raw features (control) | 62.87% (+0.37) | 65.38% (-0.15) |
   | centred in true pairs (2 per prompt) | 65.10% (+2.61) | **67.35% (+1.82)** (.672 .656 .702 .673 .663) |
   | centred in the full prompt (17-18) | 67.54% (+5.04) | 70.17% (+4.63) (.702 .681 .730 .694 .701) |
   With each fold's own adapter for its training rows the figures are the same within 0.25 (pairs: 64.96% / 67.58%).
   Limits: the pairs are the true prompt-mates (the notebook must find them by clustering, and test rows without a
   partner get nothing); for the 8B alone the chosen weight and L2 sit at the edge of the grid (2.5, 1e-4), so the
   grid is too narrow there.
   **Clustering test 2026-11-22: most of the gain survives** (`src/center_probe_cluster.py`,
   `logs/center_probe_cluster.out`, 92 s after 16 min of feature extraction for the distractors). Simulated test sets
   of ~4,000 passages, 2 per prompt: ~300 train.csv rows + 3,700 pool passages (1,850 prompt groups x 2), 9 sets
   covering train.csv once, 2 random splits. Pairs = mutual nearest neighbours; the head is applied with the partner
   found, right or wrong. Blend, nested, base 65.53%:
   | pairing | right | wrong | unpaired | blend |
   |---|---|---|---|---|
   | true partner | 100% | 0 | 0 | 67.28% (+1.74) (.668 .650 .696 .681 .669) |
   | TF-IDF (words + word pairs), no threshold | 81.8% | 2.0% | 16.2% | **66.89% (+1.36)** (.667 .646 .693 .679 .660) |
   | 8B features, depth 16, no threshold | 76.8% | 3.8% | 19.5% | 66.92% (+1.39) (.675 .650 .691 .676 .655) |
   | 8B features, depth 8 | 54.2% | 5.3% | 40.5% | 66.57% (+1.04) |
   | 8B features, depth 24 | 43.2% | 10.2% | 46.6% | 65.53% (+0.00) |
   A similarity threshold only removes right pairs here (TF-IDF at 0.2: 47.5% right, +0.52). Limits: every simulated
   passage but one has a partner in its set, so the cost of pairing passages that have none is not measured (if the
   test set has many, a threshold will be needed); the distractor prompts come from the pool, test prompts may be
   closer to one another.
   **Singleton test 2026-11-22: the gain shrinks with the share of passages that have a prompt-mate, and never turns
   negative with TF-IDF pairing** (same script, scenarios added, `logs/center_probe_cluster_singletons.out`, 193 s).
   Blend, nested, base 65.53%; split-to-split noise about 0.2:
   | test set | true partner | TF-IDF, no threshold | TF-IDF, sim >= 0.1 | TF-IDF, margin 0.02 | lone rows wrongly paired (none / margin) |
   |---|---|---|---|---|---|
   | 2 per prompt | 67.11% (+1.58) | 66.92% (+1.39) | 66.79% (+1.26) | 66.72% (+1.19) | - |
   | half of the passages alone | 66.25% (+0.72) | 65.92% (+0.39) | 65.99% (+0.46) | 66.05% (+0.52) | 22% / 10% |
   | 80% alone | 65.96% (+0.43) | 65.76% (+0.22) | 65.76% (+0.22) | 66.20% (+0.67) | 33% / 16% |
   | 3 per prompt, paired two by two | 66.70% (+1.17) | 66.35% (+0.82) | 66.35% (+0.82) | 66.00% (+0.47) | - |
   (margin = each row's similarity to its partner exceeds the one to its second neighbour by 0.02.) With 3 per prompt
   the pair head on 8B depth-16 similarity gives 66.78% (+1.24). What we do not know is the share of test passages
   with a prompt-mate: it decides whether this is worth +1.4 or +0.3.
   **Pairwise head on the same features 2026-11-22: no gain over the linear head** (`src/center_probe_pairhead.py`,
   `logs/center_probe_pairhead.out`, 94 s). Blend, nested, base 65.53%, 2 per prompt, TF-IDF pairs: linear head on
   the difference 66.92%; the same on 256 PCA components 67.16%; MLP on the difference 67.15%; MLP on both passages
   and their difference 65.29% (the best alone on paired rows, 58.5% vs 55.5%, but it repeats what the blend already
   has). Half of the passages alone: 65.92% / 66.11% / 65.83% / 65.74%. All within the 0.2 split-to-split noise
   except the two-passage MLP, which is worse. More from pairs would need a reader that sees both texts
   (cross-encoder: 50k-pair pilot ~3-3.5 h on the 24-layer 8B, full run 2-3 days; not started).
   **Pairwise reader pilot on Qwen2.5-1.5B 2026-11-22: +1.2 over the single-passage pilot, not the several-fold
   gain that would justify days on the 8B** (`src/train_qwen_pair.py`, `scripts/run_qwen15_pair_pilot.sh`,
   `logs/qwen15_pair_pilot.out`, `logs/Qwen2.5-1.5B-lora-pair-pilot.jsonl`; 65 min, 14.0 rows/s, same 50,000 pool
   rows and settings as the single pilot, input = partner passage of the prompt group + separator + target, 90.2% of
   rows with a partner). Balanced accuracy on train.csv: with a true partner of the prompt **49.08%** (.476 .476 .502
   .494 .506); the same model on rows alone 43.14% (.437 .411 .435 .433 .440); single-passage pilot 47.87% (.489
   .456 .474 .483 .492). Equal log blend of the single pilot and the pair mode 50.16%. For scale, the linear centred
   head adds 2.6 to the 8B alone with true pairs, at no training cost. Not tested: longer training (both pilots are
   far from converged), a 50/50 mix of paired and lone rows.
   **Label spreading among test passages 2026-11-22: no gain** (`src/label_spread_probe.py`,
   `logs/label_spread_probe.out`, 25 s, CPU; the idea behind a "same LLM or not" model: use the test set's own
   structure). Predicted probabilities spread over a k-nearest-neighbour graph of the 8B features (same-prompt
   neighbours excluded), configuration chosen on the 4 other folds. Each held-out fold on its own: 8B alone 62.50% ->
   62.28%, blend 65.53% -> 65.90% (.656 .630 .689 .669 .653); all 2,699 passages at once: 8B 62.50% -> 61.72%, blend
   65.53% -> 65.68%. The more it spreads the worse it gets (alpha 0.8: -1 to -3 points). Reason: only 37-48% of a
   passage's 10 nearest neighbours have its label, against 62-66% for its own prediction. A trained same-LLM model
   is not worth a pilot on this evidence.
   **End-to-end local run 2026-11-22: the script works** (`logs/center_e2e_fold0.out`,
   `logs/center_e2e_fold0_score.out`; fold-0 adapters, test set = 540 fold-0 rows + 3,700 pool rows, SVM skipped,
   5.8 min, fp16, no row redone in bf16). The 8B and GLM probabilities match their OOF (same argmax 99.4% / 98.9%);
   pairing and head give the same figures as on the saved bf16 features (47.2% of fold-0 rows paired, 18 per prompt
   here). Fold 0: 8B + GLM .644 -> .665 with the head; with the SVM OOF added .656 -> .663. Not tested locally: the
   memory of the hidden-state pass on two T4s.
   **Submitted 2026-11-22: public LB 0.624** (0.613 without the head): +0.011, just above the +/-0.009 resubmission
   noise, in the range the simulations gave (+0.2 to +1.4 points depending on how many test passages have a
   prompt-mate). The run fits the two T4s and the time limit.
   **Kaggle script written 2026-11-22**: `src/latest_predict_8b_glm_svm_center.py` = the
   0.613 script + the head (same inputs, no new dataset; the 8B pass also covers train.csv for the head's features;
   TF-IDF mutual nearest neighbours without threshold, L2 1e-4, weight 0.5; `NTL_CENTER=0` turns it off; the log
   prints the share of test texts paired). Its `find_pairs` and `centred_head` were run on the saved fold-0 features
   (`logs/center_script_functions_fold0.out`: fold-0 blend .656 -> .665). Not tested: the hidden-state pooling inside
   the fp16 forward pass (`pooled`, `fill`) and its memory on the T4s. To do: a local end-to-end run with the fold-0
   adapters (about 10 min of GPU), then the Kaggle run.
3. **Llama-3.1-8B as a third family** (24 layers, same recipe as GLM). The base is a public Kaggle model
   (alexchilton/llama-3-1-8b-base); gated on HF for the local download.
   **Pilot done 2026-11-22: the best pilot so far** (`scripts/run_llama31_8b_l24_pilot.sh`,
   `logs/llama31_8b_l24_pilot.out`, `logs/Llama-3.1-8B-L24-lora-pilot.jsonl`; base downloaded from the public Kaggle
   model into `models/Llama-3.1-8B` with the kaggle CLI, no HF token needed; 291 tensors checked, load report clean;
   10.3 rows/s, 90 min, peak 14.6 GiB). Same 50,000 pool rows and settings as the other pilots, train.csv never
   trained on: **53.87%** (folds .524 .515 .543 .546 .566) vs Qwen3-8B 36 layers 52.20%, Qwen3-8B 24 layers 51.83%,
   Qwen3-14B 24 layers 52.91%, GLM 51.79%. Agreement with the 8B pilot 65.1% (the lowest of all pairs; GLM 67.8%,
   14B-L24 65.6%). Equal log blends of pilots: 8B + GLM 54.60%, **Llama + 8B + GLM 55.94%** (.550 .543 .554 .570
   .580), 14B-L24 + 8B + GLM 55.61%, all four 56.05%. Weak classes as elsewhere (gemini-3.7-flash 0.17, glm-5.3
   0.18, glm-5.3-flash 0.32 recall). Next: the full pool epoch (212,623 rows: about 5h45 at this speed; about 7 h
   with the 43,828 extra rows of step 7), then the 5-fold mixing with the regenerations.
   **Pool epoch launched 2026-11-23 06:52** (`scripts/run_llama31_8b_l24_full.sh`, `logs/llama31_8b_l24_full.out`;
   `train_qwen_lora.py --extra blocks,dhruv,v18`): 212,623 pool rows + 43,828 extra rows = 256,451, match_weight 1.0
   for the prvsiyan and dhruvtibarewal rows, the open pool's own for the Version 18 rows; lr 1e-4, 8 evaluations;
   9.8 rows/s, 438 min projected, end expected about 14:25. Adapter: models/Llama-3.1-8B-L24-lora-full-x.
   On train.csv during the epoch: 40.61% (12%), 50.91% (25%), 49.43% (37%), 53.46% (50%), 57.98% (62%), 60.21% (75%).
   Hill-climbing blend with the 75% checkpoint (Llama has not seen train.csv): mixed 8B + mixed GLM + SVM 65.54% ->
   **66.43%** (.654 .646 .698 .659 .664, Llama weight 0.191); pool-only 8B (ep2) + pool-only GLM + SVM 64.20% ->
   65.32% (.637 .635 .674 .648 .671). Earlier checkpoints (12% to 62%) gave no gain.
   **H2O Danube3-4B prepared as a further family (2026-11-23), not launched**: base in models/h2o-danube3-4b-base
   (public Hugging Face repository h2oai/h2o-danube3-4b-base, Apache 2.0; Llama-style block, 24 layers, hidden 3840,
   32k Mistral tokenizer, trained from scratch by H2O.ai). `scripts/run_danube3_4b_full.sh`: all 24 layers, same
   pool + extra rows, seed and recipe as the Llama pool epoch. No pilot: 5-6 h is an estimate. For Kaggle the base
   would have to be attached (look for a public Kaggle copy, else upload ours as a dataset).
   **Llama pool epoch done 2026-11-23 14:20** (446 min): 61.62% at the last step; the saved adapter is the 87%
   checkpoint (step 14,021, 61.69%, best on the selection split). Blend with it: mixed 8B + mixed GLM + SVM 65.54% ->
   66.17% (.657 .641 .694 .657 .658); pool-only 8B + GLM, + SVM 64.20% -> 65.50% (.637 .637 .683 .648 .669).
   **Danube pool epoch launched 2026-11-23 14:26** (11.0 rows/s, 389 min, end about 21:05; no public Kaggle copy of
   the 4B base found). On train.csv: 42.20% (12%), 46.28% (25%), 49.24% (37%), 54.65% (50%), 57.76% (62%), 57.84%
   (75%). Blend on top of the four members above, 75% checkpoint: mixed 66.17% -> 66.76% (.657 .635 .698 .674 .673),
   pool-only 65.50% -> 65.54%; earlier checkpoints no gain.
   **Danube pool epoch done 2026-11-23 20:59** (391 min): 60.47% at 87% (the saved adapter, step 14,021), 60.21% at
   the last step. Blend on top of mixed 8B + mixed GLM + SVM + Llama (66.17%): 66.06% with the saved adapter, 66.54%
   with the last step (.659 .643 .689 .661 .675); pool-only version (65.50%): 65.46% / 65.28%. No reliable gain over
   eight checkpoints. Same-class agreement on train.csv (pool-only checkpoints): the four LLMs agree with each other
   on 69-74% (Danube-Llama 74.0%, 8B-GLM 68.9%), the SVM with each LLM on about 53%.
   **Plan decided 2026-11-23 (user):** the new families stay pool-only (no mixing for now); train Gemma on the pool
   on 2026-11-24; build a Kaggle script that runs end to end with SVM + 8B + GLM + Llama + Danube + Gemma and the
   centred head, and submit it to see whether what train.csv shows transfers to the test. Gemma: licence-gated
   weights (accept on the Kaggle account before the download), 42 layers so a layer cut for the 3090; fp16 check per
   new model before the Kaggle run; uploads: Llama adapter (base public on Kaggle), Danube adapter + base, Gemma
   adapter. Estimated notebook time for the six members: about 2 h of the 9 (inference only, one adapter per LLM).
   **Gemma script prepared 2026-11-23, not tested** (`scripts/run_gemma2_9b_l24_full.sh`: Gemma-2-9B base, first 24
   of 42 layers, same rows and recipe as Llama and Danube; expects models/gemma-2-9b). Base not downloaded: the
   Kaggle CLI answers 403 on google/gemma-2 until the licence is accepted on the account. Gemma-2 has no fast
   attention path in transformers (soft-capped scores): memory and speed to read at the start of the run.
   Licence accepted on Kaggle 2026-11-23; base downloaded (google/gemma-2/transformers/gemma-2-9b, version 2, 37 GB
   fp32) and checked (`logs/gemma_check.out`: files match the index; own pad token, start token added, no train.csv
   passage over 384 tokens). **Pool epoch launched 2026-11-24 06:51**: clean load report, 256,451 rows, longest
   batch peak 14.5 GiB, 10.0 rows/s, 428 min projected, end about 14:10.
   **Done 2026-11-24 14:07 (434 min).** On train.csv at 12…100%: 40.35 / 47.68 / 48.57 / 55.39 / 57.76 / 59.13 /
   61.36 / **62.39%** (saved adapter = last step, 16,029): the best pool-only model so far (8B 61.76%, Llama 61.69%,
   Danube 60.47%, GLM 59.01%). Blends with the saved adapter (nested hill climbing, 5 folds):
   - mixed 8B + mixed GLM + SVM + Llama: 66.17% -> 66.13% (.659 .646 .681 .650 .669), Gemma weight 0.142;
   - the same + Danube (six members): 66.06% -> 66.24% (.661 .648 .687 .650 .666), Gemma weight 0.172;
   - pool-only 8B + GLM, + SVM + Llama: 65.50% -> 65.76% (.644 .652 .680 .646 .666), Gemma weight 0.143, GLM's
     weight falls to 0.005.
   No reliable blend gain (−0.04 to +0.26, fold spread ±1.3); over the eight checkpoints the five-member blend moved
   between 65.65% and 66.95%.
   **Six-member Kaggle script prepared 2026-11-24, not run** (`src/latest_predict_six_center.py`, from
   `src/latest_predict_8b_glm_svm_center.py`): 8B and GLM full-train adapters as before, Llama / Danube / Gemma
   pool-only adapters, SVM, centred head unchanged (weight 0.5, not re-tuned); Llama and Gemma attached whole and cut
   to 24 layers at load; weights 8B .135, GLM .113, SVM .397, Llama .092, Danube .092, Gemma .172 (stacked 66.24%).
   Only the input checks were run locally (CPU). Still to do, in order:
   - `scripts/check_six_center_local.sh` (GPU, a few minutes per model): the three new members through the script's
     fp16 hook loader against the training runs' own train.csv predictions; Gemma-2 may overflow in fp16;
     **Run 2026-11-24 15:37** (`logs/check_six_center_local.out`): clean load reports (only score.weight missing),
     0 rows redone in bf16 for all three, 1.2-1.5 min per model. Balanced accuracy here / in training, same argmax:
     Llama 61.50 / 61.69%, 99.07%; Danube 60.39 / 60.46%, 99.37%; Gemma 62.20 / 62.39%, 99.30%;
   - uploads 2026-11-24 15:40 as private datasets: "NTL Llama-3.1-8B L24 pool LoRA" (ogrellier/ntl-llama31-8b-l24-pool),
     "NTL Danube3-4B pool LoRA" (ogrellier/ntl-danube3-4b-pool), "NTL Gemma-2-9B L24 pool LoRA"
     (ogrellier/ntl-gemma2-9b-l24-pool): all three ready. "H2O Danube3-4B base" (ogrellier/ntl-danube3-4b-base,
     7.4 GB): uploaded 15:40-15:45, ready, 9 files (`logs/kaggle_upload_danube3_4b_base.out`);
   - on Kaggle: accept the Llama 3.1 licence, attach Llama-3.1-8B (base) and Gemma-2-9B (base) as Models.
   **Six-member script submitted: public LB 0.633** (reported 2026-11-25; 0.624 for the three-member blend with the
   head): +0.009, the size of the resubmission noise, for +0.70 on the 5 folds. The Kaggle run took just under 3 h
   of the 9 (my estimate was about 2 h). First attempt stopped at the input check: the open pool was attached at
   its latest version (231,036 rows) instead of Version 15.
   **Full-train fits run 2026-11-24 16:32-17:37** (Llama 23 min, Danube 20 min, Gemma 22 min; clean load reports,
   all 337 adapter tensors matched; last-500 train loss 0.38 / 0.53 / 0.34): adapters in
   models/<name>-lora-mix-x-nopool-final/, upload folders built (ntl-llama31-8b-l24-mix-final,
   ntl-danube3-4b-mix-final, ntl-gemma2-9b-l24-mix-final), not in any submission. **Uploaded 2026-11-25 08:45** as a new version of the three existing adapter datasets (ntl-llama31-8b-l24-pool, ntl-danube3-4b-pool, ntl-gemma2-9b-l24-pool: each now holds the pool adapter and the full-train one, <name>-lora-mix-x-nopool-final; `logs/kaggle_upload_six_adapters_v2.out`). `src/latest_predict_six_center.py` still names the pool adapters. Preparation notes (`scripts/run_llama31_8b_l24_final.sh`,
   `scripts/run_danube3_4b_final.sh`, `scripts/run_gemma2_9b_l24_final.sh`): each pool adapter continued on all of
   train.csv x5 without pool rows, lr 3e-5 (the 8B's recipe, 844 steps, about 30 min each). `src/qwen_mix_folds.py`
   has never run on these models, and the recipe is not cross-validated for them (5 folds = 5 such fits per model).
   Each script builds its upload folder but does not upload; the Kaggle script would then need the new adapter
   names in `LLM_MEMBERS` and weights from OOF files that do not exist yet.
   **Gemma 5-fold mixing 2026-11-25 08:47-10:19 (92 min)** (`scripts/run_gemma2_9b_l24_nopool_folds.sh`; pool
   adapter continued on the 4 other folds x5, no pool rows, lr 3e-5): **63.47%** OOF (folds .619 .641 .635 .639 .640;
   pool-only 62.39%, folds .606 .620 .652 .619 .623; mid-schedule 63.39%), the best single model so far (8B 62.50%).
   OOF in `oof_mix_gemma-2-9b-L24-x-nopool_full.npy`. Six-member blend with it instead of the pool-only Gemma:
   66.24% -> 66.46% (.659 .646 .696 .663 .658; weights 8B .139, GLM .041, SVM .328, Llama .213, Danube .132, Gemma
   .147); five members without Danube 66.72% (.661 .644 .683 .667 .681). Inside the fold spread.
   **Llama 5-fold mixing 2026-11-25 10:24-11:59 (95 min)** (`scripts/run_llama31_8b_l24_nopool_folds.sh`, same
   recipe): **64.43%** OOF (folds .648 .633 .652 .635 .653; pool-only 61.69%, folds .594 .607 .648 .596 .638;
   mid-schedule 62.90%), the best single model. OOF in `oof_mix_Llama-3.1-8B-L24-x-nopool_full.npy`. Blends (8B,
   GLM, SVM always mixed/fold versions): + mixed Llama 66.32% (pool Llama 66.17%); + mixed Llama + mixed Gemma
   66.39% (pool Llama + mixed Gemma 66.72%, both pool 66.13%); six members with pool Danube: mixed Llama + mixed
   Gemma 65.79% (.641 .646 .670 .657 .675), pool Llama + mixed Gemma 66.46%, all pool 66.24%. The single models gain
   +1.1 and +2.7 from train.csv, the blends do not: all between 65.8% and 66.7%, inside the fold spread.
   **Second submission 2026-11-25 scored the same 0.633**: the script still named the pool adapters (the datasets'
   Version 2 holds both); switch FULL_TRAIN_NEW added to `src/latest_predict_six_center.py` afterwards.
   **Danube 5-fold mixing 2026-11-25 13:20-14:43 (83 min)** (`scripts/run_danube3_4b_nopool_folds.sh`): **61.83%**
   OOF (folds .600 .583 .657 .609 .642; pool-only 60.46%, folds .570 .587 .648 .606 .612; mid-schedule 61.50%). OOF
   in `oof_mix_h2o-danube3-4b-base-x-nopool_full.npy`. Six-member blend with Llama, Danube and Gemma all mixed:
   **66.17%** (.656 .639 .683 .659 .671; weights 8B .121, GLM .105, SVM .457, Llama .116, Danube .093, Gemma .108)
   against 66.24% all pool-only; pool Llama + mixed Danube + pool Gemma 67.02% (.659 .646 .696 .665 .684). All inside
   the fold spread. `src/latest_predict_six_center.py`: FULL_TRAIN_NEW = True now also selects the all-mixed weights.
   **Submitted with the full-train fits of Llama, Danube and Gemma: public LB 0.639** (2026-11-25; 0.633 with the
   pool-only adapters, 0.624 for the three-member blend): +0.006 over the pool-only version, inside the +/-0.009
   resubmission noise, for -0.07 on the 5 folds; +0.015 over the three-member blend, above the noise. That run
   used the pool-fitted weights (SVM .397; read from the notebook source and log, kernel ogrellier/model-blend-6-centered):
   the all-mixed weights (SVM .457) have not been submitted. In its 77 min save run, 25 min went to loading the GLM
   base and 29 min to the Danube base (both attached as datasets); the Kaggle Models loaded in under a minute.
   **New public data inspected 2026-11-25** (downloads in `data/ext/`, latest open pool in `data/open_pool_latest/`,
   238,750 rows; compared with pool Versions 15 + 18 and `extra_rows.parquet`): 10,260 unique passages new to us.
   - tadeuhayashida/ntl-gen003-claude-panel: 5,955 (claude-opus-4-6 / 4-8 / 5, claude-sonnet-5, ~1,490 each; a system
     prompt was used; all opus-4-8 rows fail the author's audit flag); 5,927 of them are in the latest open pool;
   - coltondowning/ntl-panel-completion: 1,745 (gemini-3.7-flash 1,134, qwen3.8-max 611: the two scarcest pool
     classes, +32% and +13%; OpenRouter with the provider pinned, no system prompt); not in the open pool;
   - ankiteshtiwari/ntl-blocks-v1: 1,800 (claude-sonnet-5 900, gemini-3.6-flash 900; Kaggle proxy);
   - latest open pool, other new rows: 760 (beroli generated panels; Kaggle proxy);
   - Hugging Face HLDKNotFound/name-that-llm-dataset: nothing new (open pool rows + train.csv itself).
   Nothing new for claude-fable-5, glm-5.3, glm-5.3-flash, kimi-k3. Not used in any training yet.
   **SVM test with the Panel Completion rows, 2026-11-25** (`src/svm_panel_folds.py`, `logs/svm_panel_folds.out`;
   all 1,745 rows kept, weight 0.5, none near a train.csv passage): SVM 51.93% -> 51.97% (.472 .507 .543 .528 .548);
   gemini-3.7-flash recall 27.3% -> 30.7% (5 passages), qwen3.8-max 71.3% -> 68.0%; three-member blend 65.54% ->
   65.02%, six-member all-mixed blend 66.17% -> 66.31% (.659 .643 .681 .665 .668). No gain: the LLM test with these
   rows was conditional on this one and is not run.
   **1.5B pool epoch with the new rows, run 2026-11-26 06:57-09:26 (147 min): no gain** (`scripts/run_qwen15_full_new.sh`,
   `logs/qwen15_full_new.out`): 0.5776 on train.csv at the eighth evaluation (the saved adapter) against 0.5765 for the pool
   alone, +0.001; at the very last step 0.5769 against 0.5765. Same argmax on 81% of rows. At 12...100% of the epoch: 0.3442 / 0.4516 /
   0.4880 / 0.5098 / 0.5376 / 0.5598 / 0.5721 / 0.5776 (pool alone 0.3979 / 0.4461 / 0.4761 / 0.5320 / 0.5443 / 0.5632 /
   0.5665 / 0.5765). Recall of the classes that got rows: sonnet-5 0.673 -> 0.700, opus-4-6 0.807 -> 0.820, opus-4-8
   0.647 -> 0.653, opus-5 0.787 -> 0.793, qwen3.8-max 0.733 -> 0.747, gemini-3.7-flash 0.227 -> 0.213, gemini-3.6-flash
   0.687 -> 0.660; classes without new rows move as much (gpt-5.5 +0.053, gpt-5.6-luna -0.053). One run against one
   run. Adapter models/Qwen2.5-1.5B-lora-full-new, predictions val_Qwen2.5-1.5B-lora-full-new.npy. Preparation:
   `src/build_new_rows.py` -> `data/ext/new_rows.parquet`, 10,207 rows (claude_panel 5,955, panel 1,745, blocks1 1,747
   after 23 rows near a train.csv passage and 30 outside 36-275 words were dropped, pool_latest 760);
   `train_qwen_lora.py --new <groups>`; pool Version 15 + new rows = 222,830 rows, 13,927 steps, about 155 min.
   Reference: models/Qwen2.5-1.5B-lora-full (pool alone, 57.65% on train.csv, 148 min).
   **Optimizer test, run 2026-11-26 10:05-12:26 (140 min): no gain** (`scripts/run_qwen15_full_sf.sh`,
   `logs/qwen15_full_sf.out`): Qwen2.5-1.5B pool epoch with schedule-free AdamW (`train_qwen_lora.py --opt sf`,
   schedulefree 1.4.1) in place of AdamW + cosine schedule; same lr 1e-4, weight decay, 664 warm-up steps, seed and
   data (pool alone, 13,289 steps). 0.5743 on train.csv at the eighth evaluation against 0.5765 for the reference
   (last step 0.5739 vs 0.5765). At 12...100%: 0.4383 / 0.4805 / 0.5124 / 0.5446 / 0.5546 / 0.5572 / 0.5654 / 0.5743
   (reference 0.3979 / 0.4461 / 0.4761 / 0.5320 / 0.5443 / 0.5632 / 0.5665 / 0.5765): ahead by 0.03-0.04 in the first
   third (averaged weights), level from 75% on. Same speed as AdamW (26.2 rows/s). One run against one run; lr 2e-4
   not tried. Adapter models/Qwen2.5-1.5B-lora-full-sf, predictions val_Qwen2.5-1.5B-lora-full-sf.npy.
   **Mistral-7B-v0.3 pilot prepared 2026-11-26, not run** (`scripts/run_mistral7b_l24_pilot.sh`): new family, base
   model, first 24 of 32 layers (same shape as Llama-3.1-8B: width 4096, MLP 14336), the 50,000 pool rows and settings
   of the other pilots, about 1h30-1h40. Base in models/Mistral-7B-v0.3 from the public Kaggle model
   alexchilton/mistral-7b-v0-3-base (the three weight shards and tokenizer.model have the sha256 published by
   mistralai/Mistral-7B-v0.3 on HF; the HF repo is gated; the official mistral-ai/mistral on Kaggle is v0.1 only).
   CPU checks: MistralForSequenceClassification known to transformers 5.22.1, tokenizer loads (no pad token -> eos,
   BOS first, no EOS), train.csv 168 tokens on average (0.4% at the 384 limit). Pilots to beat: Llama L24 0.5387,
   Qwen3-14B L24 0.5291, Qwen3-8B 0.5220, GLM L20 0.5180. Kaggle availability reported by the user 2026-11-26: Mistral
   and Ministral 3 yes, Gemma-3 yes, Phi-3 yes; Phi-4, Yi and SmolLM would need a dataset upload. Next candidate:
   Phi-4-mini.
   **Mistral-7B-v0.3 L24 pool epoch done 2026-11-26 12:49-19:45 (415 min, 8.9 rows/s, peak 13.8 GiB)**
   (`scripts/run_mistral7b_l24_full_sf.sh`, `logs/mistral7b_l24_full_sf.out`; pool alone, 212,623 rows, no extra and
   no new rows, schedule-free AdamW lr 1e-4, no pilot first): **0.6184** on train.csv at the eighth evaluation, 0.6195
   at the last step (the saved adapter). At 12...100%: 0.4920 / 0.5521 / 0.5658 / 0.5847 / 0.5950 / 0.6028 / 0.6121 /
   0.6184. Pool-only scores of the others: Gemma 0.6239, Llama 0.6169, Danube 0.6046, Qwen3-8B 0.6009 (the first
   three with the extra rows and AdamW + cosine, so not like for like). Agreement with Llama 0.749, Gemma 0.739,
   Danube 0.728, 8B mix 0.675, GLM mix 0.674, SVM 0.550. Weakest classes as elsewhere (glm-5.3 0.21,
   gemini-3.7-flash 0.22). Nested hill-climbing blend, six pool-only members + Mistral: 0.6624 -> **0.6654**
   (.657 .637 .698 .656 .679 vs .661 .648 .687 .650 .666), inside the fold spread; weights 8B .130, GLM .119,
   SVM .324, Llama .107, Danube .073, Gemma .109, Mistral .139. Not done: mixing on train.csv (full-train fit and
   5-fold OOF, as for the other three), Kaggle loader support for Mistral, upload of the adapter.
   **Weak classes, seven-member blend OOF (2026-11-26, diagnostic)**: recall glm-5.3 0.28, gemini-3.7-flash 0.30,
   glm-5.3-flash 0.46, claude-fable-5 0.50 (0.040 / 0.039 / 0.030 / 0.028 of the score lost). 50% of gemini-3.7-flash
   goes to 3.8-flash (predicted 0.55x / 1.44x as often as they should be); glm-5.3 goes 28% to glm-5.3-flash and 17%
   to claude-fable-5. A nested per-class bias does not help (0.6654 -> 0.6617 on 3.7-flash, 0.6665 on glm-5.3): the
   blend barely separates the pairs (AUC 0.68 and 0.64). Pair accuracy 3.7 vs 3.8 on the 300 train.csv passages:
   blend 0.617, 8B mix OOF 0.650, Qwen3-8B pool 0.630, Gemma 0.600, SVM 0.593, Llama 0.580, Mistral 0.570; pool-only
   models lean to 3.8-flash (3.7 recall 0.27-0.43), the model that saw train.csv does not (0.62 / 0.68).
   **Specialist gemini-3.7-flash / 3.8-flash, run 2026-11-27 07:01-07:50 (48 min): no use**
   (`scripts/run_llama31_8b_l24_spec_gem37_38.sh`, `train_qwen_lora.py --classes`, `logs/llama31_8b_l24_spec_gem37_38.out`):
   Llama-3.1-8B L24, 2-output head, the 26,049 pool rows of the two classes (3,541 + 22,508), one epoch. Pair accuracy
   on the 300 train.csv passages at 25 / 50 / 75 / 100%: 0.520 / 0.517 / 0.567 / 0.577 (saved adapter: the 75% one,
   0.567), below every existing model. Training loss 1.15 / 0.96 / 0.77 / 0.66 per quarter (0.69 = guessing): it
   barely fits its own pool rows. The re-split after the blend was not built. Every model before -> after mixing on
   train.csv, pair accuracy (3.7 / 3.8 recall): Qwen3-8B 0.603 (0.40 / 0.81) -> 0.650 (0.62 / 0.68), GLM 0.577 ->
   0.600, Llama 0.580 (0.29 / 0.87) -> 0.660 (0.69 / 0.63), Gemma 0.600 -> 0.640, Danube 0.580 -> 0.633: the pool
   leans every model to 3.8-flash, train.csv removes the lean, nobody passes 0.66.
   **Mistral mixing on train.csv, started 2026-11-27 07:52, stopped by the user at 08:42 after 2 of 5 folds**
   (`scripts/run_mistral7b_l24_nopool_folds.sh`, then `scripts/run_mistral7b_l24_final.sh`, which never started;
   usual recipe: train.csv x5, no pool rows, lr 3e-5, AdamW + cosine; 20 min per fold): fold 0 pool-only 0.600 ->
   0.600, fold 1 0.622 -> 0.591; at mid-fit 0.552 and 0.569, below the starting adapter (Llama, Gemma and Danube were
   above theirs at mid-fit and gained +0.054 / +0.013 / +0.030 on fold 0). Unverified suspect: the hand-over from the
   schedule-free adapter (averaged weights) to a fresh AdamW run. Folds 0 and 1 are saved in
   models/Mistral-7B-v0.3-L24-lora-mix-sf-nopool-fold{0,1} (a rerun would skip them); no OOF file, no final adapter.
   **Mistral 5-fold mixing with schedule-free AdamW, done 2026-11-27 08:43-10:30 (107 min)**
   (`scripts/run_mistral7b_l24_sfmix_folds.sh`, `qwen_mix_folds.py --opt sf`, `logs/mistral7b_l24_sfmix_folds.out`;
   same recipe, lr 3e-5 constant, averaged weights): OOF **0.6147** against 0.6195 pool-only; per fold pool-only ->
   mixed 0.600 -> 0.602, 0.622 -> 0.585, 0.643 -> 0.637, 0.619 -> 0.615, 0.614 -> 0.635. Mixing does not help this
   adapter with either optimizer (the mid-fit drop is smaller with schedule-free: 0.593 / 0.593 vs 0.552 / 0.569).
   On folds 0-3, 595 of 2,160 passages change prediction (193 fixed, 217 broken): gemini-3.8-flash 0.750 -> 0.475
   (predicted 195 -> 100 times), qwen3.8-max 0.792 -> 0.667, gemini-3.7-flash 0.250 -> 0.483, glm-5.3 0.208 -> 0.350.
   Nested blend, six all-mixed members 0.6617 (.656 .639 .683 .659 .671): + mixed Mistral **0.6672** (.648 .654 .706
   .659 .669; weights 8B .249, GLM .101, SVM .242, Llama .073, Danube .089, Gemma .125, Mistral .120); + pool-only
   Mistral 0.6605 (.659 .644 .689 .652 .658). Both inside the fold spread. OOF file
   oof_mix_Mistral-7B-v0.3-L24-sfmix-nopool_full.npy.
   **Full-train fit with the same recipe done 2026-11-27 10:35-11:01 (26 min)** (`scripts/run_mistral7b_l24_sfmix_final.sh`):
   models/Mistral-7B-v0.3-L24-lora-mix-sfmix-nopool-final, copied to upload/ntl-mistral7b-l24-mix-final (not uploaded).
   **Seven-member Kaggle script prepared 2026-11-27, not run on Kaggle** (`src/latest_predict_seven_center.py`: the
   six members with their full-train adapters, no switch, plus Mistral L24; weights 8B .249, GLM .101, SVM .242,
   Llama .073, Danube .089, Gemma .125, Mistral .120; input check also refuses Mistral v0.1 (vocabulary) and Instruct
   (path) and compares Mistral's tokenizer ids with training's). **Adapter uploaded**: private dataset "NTL Mistral-7B
   L24 mix final LoRA" (`ogrellier/ntl-mistral7b-l24-mix-final`, ready, `logs/kaggle_upload_mistral7b_mix_final.out`).
   New notebook inputs: that dataset and the Kaggle Model alexchilton/mistral-7b-v0-3-base. Input check passes locally
   on CPU with the upload folder. **Local check of Mistral through the Kaggle loader, run
   2026-11-27, passed** (`scripts/check_seven_center_local.sh`, `logs/check_seven_center_local.out`; fp16, hooks, cut
   at load, 1.5 min per pass on the 3090): pool adapter 0.6198 here against 0.6194 in training, same argmax on 99.15%
   of rows, 0 rows redone in bf16; full-train adapter read from the upload folder 0.9893 on train.csv (seen).
   **Phi-4-mini pilot, run 2026-11-27 12:55-13:57 (62 min, 14.9 rows/s, peak 9.9 GiB): not worth a full epoch**
   (`logs/phi4_mini_pilot.out`): 0.3134 / 0.3931 / 0.4591 / **0.4824** on train.csv, the lowest pilot after the 1.5B
   (Qwen3-4B 0.4969, GLM 0.5180, Qwen3-8B 0.5220, Qwen3-14B L24 0.5291, Llama 0.5387). Agreement with the other pilots
   0.61-0.64 (lower than they have with each other) but equal log blends of pilots lose with it: 8B + GLM 0.5461 ->
   0.5439, Llama + 8B + GLM 0.5595 -> 0.5498. Preparation (`scripts/run_phi4_mini_pilot.sh`): Microsoft, 3.8B, 32 layers
   (all kept), width 3072, instruction-tuned (no base version), 200k-vocabulary tokenizer; the 50,000 pool rows and
   settings of the other pilots (AdamW + cosine), about 1h20 (Qwen3-4B pilot: 82 min, 0.4969). Base in
   models/Phi-4-mini-instruct from HF microsoft/Phi-4-mini-instruct at commit cfbefacb (MIT, not gated, weights and
   tokenizer only, 7.7 GB, sha256 of the two shards as published); not on Kaggle Models: a submission needs it
   uploaded as a dataset. `train_qwen_lora.py` now also targets qkv_proj (Phi fuses the attention projections) and
   prints the LoRA targets. CPU checks: Phi3ForSequenceClassification native in transformers 5.22.1 (no remote code),
   tokenizer loads (pad = eos = 199999, no BOS, never inside a train.csv text), train.csv 145 tokens on average.
   A full pool epoch would be about 6 h (Qwen3-4B 5h50, Danube 6h30), not the 3.5 h first quoted.
   **Pair-centred head re-tuned on the seven-member blend, 2026-11-27** (`src/center_probe_retune.py seven`,
   `logs/center_probe_retune_seven.out`, 127 s; same head, features and simulated test sets as
   `src/center_probe_cluster.py`, base 0.6672). The head is worth as much as on the three-member blend: nested, TF-IDF
   pairs without threshold, 2 per prompt +0.0137 (0.6809), 3 per prompt +0.0096, half alone +0.0037, 80% alone
   +0.0011. Blend at fixed head weight a (L2 1e-4, not nested), 2 per prompt / half alone / 80% alone / 3 per prompt:
   a=0.5 (current) .6815 / .6716 / .6689 / .6755; a=0.75 .6809 / .6741 / .6698 / .6785; a=1.0 .6817 / .6729 / .6717 /
   .6800; a=1.5 .6830 / .6681 / .6654 / .6756. 0.75-1.0 is at or above 0.5 in every scenario by at most 0.0045
   (split-to-split noise about 0.002); above 1.0 it falls under the base when many passages are alone.
   `src/latest_predict_seven_center.py` now uses CENTER_A = 0.75; the six-member script keeps 0.5.
4. **GLM second pool epoch, then mixing without pool rows**: the recipe that took the 8B from 61.09% to 62.50%.
   About a night on the 3090.
5. **Pseudo-labelling the test set inside the notebook** (~4,000 in-domain rows vs 2,699 in train.csv; the run leaves
   most of the 9 h unused). Start with the SVM (CPU, minutes; it lost 7.5 points from CV to board and carries 0.56 of
   the blend): per fold, pseudo-label the held-out fold with the blend, refit, score. If it holds, a short 8B mixing
   pass on the T4s (estimated 3-4 h, not measured).
   **SVM test done 2026-11-21, no gain** (`src/svm_pseudo_folds.py`, `scripts/run_svm_pseudo.sh`, 22 min on 5 cores;
   pseudo-labels of fold k = the 3-member blend with weights fitted on the 4 other folds). Stacked OOF of 8B no-pool
   + GLM + SVM: plain SVM **65.54%** (folds .657 .624 .685 .667 .643); all fold rows added 65.54% (.657 .624 .683
   .669 .643); confident half 65.05% (.656 .622 .676 .661 .638); confident half at weight 3 64.98% (.654 .626 .669
   .661 .640). The refitted SVM repeats its pseudo-labels on 96-99.6% of the added rows (its own score, 65.05% /
   58.08% / 57.67%, is the blend's echo), and on the 1,349 fold rows it did not train on it is worse than the plain
   SVM: 31.1% (weight 1) and 29.5% (weight 3) vs 33.8%. Limit: 540 rows per fold, the test has ~4,000.
   The LLM version is untested.
6. **Real GLM-5.3 likelihood** for our two worst classes (glm-5.3 recall 0.28, glm-5.3-flash 0.35). GLM-5.3 and
   GLM-5.3-Flash have open weights; the stack runs them 3-bit quantised (IQ3_XXS GGUF segments, llama.cpp runner
   `ntl-segrun`) on the 15% of test texts with the most GLM probability and feeds likelihood features (mean log-prob,
   entropy, Fast-DetectGPT curvature, token ranks) to a small classifier; that lineage moved from 0.684 to about 0.69.
   Heaviest to build: the runner plus GLM-5.3 run locally over the training texts.

7. **More in-domain data.** The 0.70 public stacks attach text datasets beyond the open pool.
   **Inventory 2026-11-22** (downloads in `data/ext/`, open pool Version 18 in `data/open_pool_v18/`; rows compared
   by normalised text with our pool, Version 15, 212,623 rows, and with train.csv):
   | dataset | rows | already in our pool | new |
   |---|---|---|---|
   | seyitkaangunes/ntl-extra-api-passages | 4,998 | 4,886 | 112 |
   | abdullah1afify/ntl-generations (3 files) | 14,763 | 14,314 | 449 |
   | dophuchung/ntl-proxy-generations | 1,029 | 963 | 66 |
   | lucasboesen/ntl-free-proxy-generations | 7,906 | 6,779 | 1,127 |
   | dhruvtibarewal/nlm-matched-clean, `nlm_pool_v5.parquet` | 119,899 | 97,598 | 22,301 (17,030 neither in pool Version 18 nor in prvsiyan) |
   | prvsiyan/prvsiyans-extended-name-that-llm-dataset, `passages.csv` | 15,226 | 969 | 14,257 |
   | open pool Version 18 | 231,036 | 212,339 | 18,697 (14,779 through the Kaggle Benchmarks proxy) |
   The first four are in the pool already (the pool lists 62 source datasets); what is left of them is what the
   pool's filters removed. Three sources are new:
   - **prvsiyan, splits `train_regen` (2,700 rows: the 150 train prompts as reconstructed by the community, answered
     once by each of the 18 LLMs) and `train_regen_w1` (1,726 rows, 135 of those prompts, direct APIs / OpenRouter,
     all pass the author's quality filter).** `source_prompt_id` is the train.csv `prompt_id` (all 150 match), so
     each row can be put in its prompt's fold. No pool version has them (the pool drops rows near train prompts). In
     `train_regen` 1,200 rows went through the Kaggle proxy and 444 have markdown (77% pass the filter).
   - **prvsiyan, splits `new` (5,400 rows, 300 prompts x 18 LLMs, 99% pass) and `new2` (4,210 rows, 300 prompts in
     the register of the train prompts, 82% pass)**: complete 18-model prompt blocks; the pool holds 266 of them.
   - **dhruvtibarewal `nlm_pool_v5`**: 17,030 rows found nowhere else, mostly maniceet/name-that-llm-openrouter-
     openai-generations (7,548) and weighted towards our weak classes (gemini-3.7-flash 3,499, glm-5.3-flash 2,911,
     glm-5.3 1,990, GPT-5.6 luna/sol/terra 4,240). Caution: the open pool removed 10,838 gemini-3.7 rows as "route
     unverified" and 7,492 rows as "tested, no gain"; these may be the same rows (the pool's removed list has ids
     only, so it cannot be checked by text).
   **SVM test 2026-11-22: no gain** (`src/svm_extra_folds.py`, `scripts/run_svm_extra.sh`, `logs/svm_extra.out`; 7
   min of preparation + 8.5 min for the 5 fits). All 47,711 extra rows added at once (regenerations 3,883 at weight
   1, used only for folds that do not hold their prompt; prompt blocks 8,514, dhruvtibarewal 16,617, pool Version
   18 rows 18,697 at weight 0.5; no other extra row is within cosine 0.3 of a train.csv passage). SVM alone 51.93%
   (.474 .513 .539 .524 .547) -> **52.30%** (.493 .507 .524 .541 .550); stacked OOF of 8B no-pool + GLM + SVM
   **65.54%** (.657 .624 .685 .667 .643) -> **65.50%** (.652 .626 .698 .663 .636). 22% more rows for the SVM and
   nothing for the blend. Not run: the four single-source variants (script arguments `regen`, `blocks`, `dhruv`,
   `v18`; the prepared features are in `cache/ngram_svm/*_extra.npz`), and the LLM readers, which may use the rows
   differently from a bag of n-grams.
   **Decided 2026-11-22 (user): use the new data when training the Llama-3.1-8B reader (step 3), planned for
   2026-11-23.** To settle before that run: (a) the regenerations of the train prompts cannot go in the pool stage
   (the pool adapter is shared by the 5 folds, so it would have read answers to every held-out prompt); they belong
   in the fold-aware mixing stage, each row only in folds that do not hold its prompt; (b) the other 43,828 rows
   (prompt blocks, dhruvtibarewal, pool Version 18) can join the pool stage, with a `match_weight` to choose since
   only the Version 18 rows have one. No with/without comparison of the data (user): Llama is judged on what it
   brings to the blend.

Not doing: the 14B in 4-bit, more Qwen variants (4B and Embedding-8B add nothing once GLM is in; in the 0.702 stack
extra LoRA members moved the board by at most 0.004), hard-class specialists, and the stack's typography rules (spaced
em dash only from claude-opus-4-6 / claude-opus-5 / GLM, curly apostrophe never from Claude or GLM, em dash never
from Gemini): they hold in train.csv but change 1 of 2,699 rows of our blend OOF (65.91% -> 65.87%), our models
already learned them. Identical code spread over 0.012 on the board in their resubmissions (0.682 to 0.694).

**2026-11-28, two post-processing ideas of the 0.702 public notebook re-tested on the seven-member blend with the
head at 0.75** (`src/postproc_probe.py`, `logs/postproc_probe.out`; scores as on the leaderboard):
- Typography rules as a soft veto (forbidden classes x 0.05): 0 rows of 2,699 change, 0.6672 -> 0.6672; hard veto
  1 row, now wrong. The rules do hold on the open pool too (true class forbidden on 275 of 212,623 rows).
- "Two passages of one prompt have different authors" (true in train.csv: at most 1 passage per prompt and model),
  applied to the pairs the Kaggle script finds: joint decision +0.0000 to +0.0007 (20 to 32 rows change, as many
  made wrong as right); the notebook's rescaling at strength 0.35 -0.0002 to +0.0006, at 1.0 -0.0002 to +0.0011
  (2 to 10 rows change). With the true mates: at most +0.0015. Nothing to gain; not added to the Kaggle script.
Left from that notebook: likelihood under the open GLM-5.3 / GLM-5.3-Flash weights (their claim: +0.03 on their
OOF; our two weakest classes), a large build (25 quantised segments of 12-15 GB, about 2 h of the Kaggle run).

**2026-11-28, GLM likelihood stage as a public-LB test (user's choice: no local CV first).**
`src/latest_predict_seven_center_glm.py` = our seven-member script (embedded unchanged, run as its own process,
new option NTL_SAVE_SCORES) + that notebook's stage copied as is (its four files, its fitted head, its segment list).
Extra Kaggle inputs: datasets jamesliebel/glm53-iq3xxs-segs-a-mirror, -b-mirror, glm53-flash-iq3xxs-segs-mirror and
the output of the notebook estopadilla/ntl-glm-likelihood-train. The head saw all of train.csv: no CV number, the
only measure is the LB against 0.644. A stage failure fails the notebook on purpose. Checked here on CPU with
stand-ins for the segments, the tool and the features (commit-size test: blend kept; 2,699 rows: 404 scored, weight
0.93); NOT checked: the real tool and models, and the blend run as a child process. LB result: **0.664** (2026-11-28), +0.020 over the same blend without the stage (0.644), about twice the ±0.009 noise; best so far.

**Second version of the stage (`src/latest_predict_seven_center_glm2.py`, 2026-11-29): LB 0.677** (reported 2026-11-29; best so far; +0.013 over the first version's 0.664, +0.033 over the blend without the stage, 0.644; run with the previous blend weights, as committed in 26d3d5d). Stage
files and head copied unchanged from the public notebook "0.716 | Robust GLM-5.3 Likelihood + User Prefix"
(estopadilla). Differences from the first version: a user-turn prefix before each passage ("Write a single paragraph
of about N words…", Reasoning Effort: Low) with the head refitted on it, weight 1.5 instead of 1.0, up to 30% of the
test instead of 15% (as much as fits before 8.8 h), and on a slow model the stage keeps the top passages instead of
giving up. Their figures against the first version: +0.014 out of fold on a proxy base, +0.012 to +0.015 on the LB on
two public stacks. Kaggle input change: add the output of the notebook `estopadilla/ntl-glm-prefix-ab` (the tool,
checked by sha256). Compare with 0.664. A fall-back on a full-size test fails the notebook on purpose. Checked here on
CPU with stand-ins only (3 rows: blend kept; 2,699 rows: 809 passages blended; shrink case: 485); NOT checked: the
new tool on Kaggle (the commit run does a GPU smoke test on the first Flash segment). From the 0.717 notebook
("…Two Bases + What Failed"): gain saturates at 25–30% cover; longer cuts, GLM-vs-Flash token contrast, pool texts in
the head, pseudo-labels: no gain; pool-trained sibling specialists + soft typography: −0.011 LB; train features of
both models are in the output of `ntl-glm-prefix-ab` (`flash_features.csv`, `glm53_features.csv`; not downloaded),
which would allow a per-fold head and a CV number here.

**5-fold CV of the second version of the stage (`src/glm_stage_cv.py`, `logs/glm_stage_cv.out`, 2026-11-29).** The
public train features (versions 1 and 2 of `ntl-glm-prefix-ab`, 800 + 1,899 = all of train.csv; saved in
`data/ext/glm_prefix_features/`) are those of the published head (same means and scales; a refit reproduces it).
Head refitted without the scored fold, on the seven-member blend without the pair-centred head:
- base 0.6672 (.648 .654 .706 .659 .669);
- stage as submitted (cover 0.30, W 1.5, C 0.05): **0.7046** (.702 .683 .713 .709 .716), +0.0374; recall glm-5.3
  0.35 -> 0.71, glm-5.3-flash 0.43 -> 0.76, claude-fable-5 0.48 -> 0.50; 287 labels changed, 147 now right, 46 now wrong;
- nested choice of (cover, W, C): 0.7031 (.696 .678 .724 .707 .710): tuning brings nothing, the grid is flat
  (+0.037 to +0.044 for cover >= 0.15 and W 1 to 1.5); below cover 0.15 the gain drops (0.10: +0.028);
- 98-100% of the GLM passages are inside the top 30% of our ranking, so coverage is not the limit;
- the published head (which has seen every row) gives 0.7109 on the same protocol: optimism about 0.006.
Not covered: the first version of the stage, the head's effect on the ranking, the Kaggle time limit.

**Stage with the pair-centred head, and what is left (`src/glm_stage_head_cv.py`, `logs/glm_stage_head_cv.out`,
2026-11-29).** Simulated test sets, TF-IDF pairs, head 0.75, stage at its submitted settings:

| scenario | blend | + head | + stage | + head + stage |
|---|---|---|---|---|
| 2 per prompt | 0.6672 | 0.6809 | 0.7067 | **0.7161** (.709 .688 .726 .729 .729) |
| half alone | 0.6672 | 0.6741 | 0.7046 | **0.7128** (.710 .694 .716 .722 .721) |
| 80% alone | 0.6672 | 0.6698 | 0.7054 | **0.7050** (.707 .676 .715 .712 .715) |
| 3 per prompt | 0.6672 | 0.6785 | 0.7043 | **0.7148** (.707 .701 .720 .723 .722) |

The two gains add up almost fully (together +0.038 to +0.049); the head does not disturb the stage's ranking (98% of
the true GLM passages in the kept 30% with or without it).
After the stage (blend + stage, 797 errors, 61% inside the true class's lab): glm-5.3 vs glm-5.3-flash is solved
(3 errors). Ceilings if all errors inside a block were fixed: GPT (5 classes) +0.069, Gemini (4) +0.067 (the three
Flash alone +0.054), kimi-k3 against everything +0.045, Claude (5) +0.043, GPT-5.6 luna/sol/terra +0.039,
claude-fable-5 + the two GLMs +0.031 (82 errors, the largest cross-lab block). Weakest classes: gemini-3.7-flash 0.45,
claude-fable-5 0.50, gpt-5.6-sol 0.56, kimi-k3 0.59.

**Blend weights refitted on the score after the stage (`src/glm_stage_reweight.py`, `logs/glm_stage_reweight.out`,
2026-11-29): no usable gain.** Same hill climbing, objective = balanced accuracy after the stage, nested. After the
stage: 0.7076 (.694 .687 .713 .711 .732) against 0.7046 (.702 .683 .713 .709 .716) with the current weights:
+0.0029, per fold -0.007 +0.004 +0.000 +0.002 +0.017 (one fold carries it); 148 labels differ, 59 right with the new
weights, 51 with the current ones. The weights move (qwen8b 0.249 -> 0.128, svm 0.242 -> 0.294, gemma 0.125 -> 0.175)
but vary a lot from fold to fold under both objectives. On the user's decision the new weights (mean of the five folds: qwen8b 0.128, glm 0.088, svm 0.294, llama 0.103,
danube 0.132, gemma 0.175, mistral 0.080) are now in `src/latest_predict_seven_center_glm2.py`, the previous ones kept
in a comment; `src/latest_predict_seven_center.py` (no stage) keeps the previous ones. The notebook queued on
2026-11-29 still has the previous weights.
**LB with the new weights: 0.685** (reported 2026-11-30), +0.008 over 0.677 with the previous weights, for +0.0029 in
CV. The two weight sets differ on 148 of 2,699 out-of-fold labels, 110 of them in correctness (59 right with the new,
51 with the previous), so the paired noise of the difference is about 0.005 for a public set of 1,400 passages: +0.008
is about 1.5 times that. Favourable, not proven; the new weights stay.

**GLM segment datasets (2026-11-30).** jamesliebel's three mirrors (`glm53-iq3xxs-segs-a-mirror`, `-b-mirror`,
`glm53-flash-iq3xxs-segs-mirror`) were emptied on 2026-11-30 00:22 UTC: still public, but each now holds only a
98-byte README. Four other accounts hold all 25 segment files with the same names and the same sizes in bytes as our
script's list (checked from the file listings; contents not hashed): jinghengwu (the originals, 2026-11-01:
`ntl-glm53-iq3xxs-segs-a`, `ntl-glm53-iq3xxs-segs-b`, `ntl-flash-iq3xxs-segs`), tbn12321 (2026-11-25, `...-mirror2`),
xerneas and chiakiichimura (copies made on 2026-11-30). `src/latest_predict_seven_center_glm2.py` finds the segments
by file name and size anywhere under /kaggle/input, so any of these sets works without a code change; with none
attached the notebook stops at its input check.
Our own copies (private datasets, 2026-11-30; `src/fetch_glm_segments.py`, logs `fetch_flash_segments.out`,
`upload_flash_segments.out`, sha256 list `logs/segments_sha256_ntl-flash-iq3xxs-segs.txt`):
- "NTL ntl-segrun binary (copy)" (`ogrellier/ntl-segrun-bin`, 679 MB): `ntl-segrun` (sha256 a9e071e1...f25b0, the one
  the script checks) and its three CUDA libraries in `lib/`, from the output of `estopadilla/ntl-glm-prefix-ab`;
  replaces that notebook output as an input.
- "NTL GLM-5.3-Flash IQ3_XXS segments (copy)" (`ogrellier/ntl-glm53-flash-iq3xxs-segs`, 117.6 GB): the six Flash
  segments from `jinghengwu/ntl-flash-iq3xxs-segs`, sizes checked after upload; download 24 min (three streams,
  109 MB/s), upload 70 min (18 to 40 MB/s). Kaggle accepted it as private.
- The 19 GLM-5.3 segments (`jinghengwu/ntl-glm53-iq3xxs-segs-a` 145.1 GB, `-b` 133 GB) are NOT copied to Kaggle:
  **the private quota does not allow it.** `scripts/copy_glm53_segments.sh` (log `logs/copy_glm53_segments.out`)
  downloaded part A (10 files, 27 min, sizes right, sha256 list `logs/segments_sha256_ntl-glm53-iq3xxs-segs-a.txt`)
  and uploaded its files (66 min), then Kaggle refused to create the dataset: "The size of your files is 135.108 GB,
  it exceeds the 28.207 GB of remaining private quota" (Kaggle counts in GiB). No dataset was created; the script
  stopped there, part B was not downloaded. The Flash copy alone takes 109.5 GiB of the quota. Parts A and B are
  135.1 + 123.9 = 259 GiB, more than the whole private quota (about 200 GiB, deduced from what is used and what is
  left), so they cannot both be private on this account whatever is deleted. Ways left: upload them as PUBLIC
  datasets (no quota; what the four other accounts did; `kaggle datasets create -u`), or keep relying on the public
  copies with part A (and B, to download) on our disk as a backup to upload if they disappear.
  **Decision (user, 2026-11-30): public.** The script now creates the two datasets with `-u` and was relaunched at
  11:50 (logs of the refused run kept as `logs/copy_glm53_segments_private_refused.out` and
  `logs/upload_glm53_segments_a_private_refused.out`). The Flash copy and the tool stay private.
  **Outcome: both parts are public datasets on our account, ready and checked (2026-11-30).**
  - "NTL GLM-5.3 IQ3_XXS segments A (copy)" (`ogrellier/ntl-glm53-iq3xxs-segs-a`): 10 segments + LICENSE, upload
    77 min, ready 13:16, the 10 sizes on Kaggle equal to our list.
  - "NTL GLM-5.3 IQ3_XXS segments B (copy)" (`ogrellier/ntl-glm53-iq3xxs-segs-b`): 9 segments + LICENSE, download
    24 min, hashing 14 min (`logs/segments_sha256_ntl-glm53-iq3xxs-segs-b.txt`), upload 68 min (13:54 to 15:02),
    ready 15:06, the 9 sizes on Kaggle equal to our list.
  So the notebook can now run on our own four datasets only (segments A, segments B, Flash segments, tool), with no
  code change: the script finds the 25 segments by name and size and the tool by its sha256. Contents on Kaggle are
  checked by size, not re-hashed after upload.
Local copies: `upload/ntl-glm53-flash-iq3xxs-segs/` (117.6 GB = 109.5 GiB), `upload/ntl-glm53-iq3xxs-segs-a/`
(145.1 GB = 135.1 GiB) and `upload/ntl-glm53-iq3xxs-segs-b/` (133.0 GB = 123.9 GiB), all hashed; 132 GiB free on the
disk.

**Scoring with the GLM models on this machine (2026-11-30, proposed, nothing run yet).** With the segments and the
tool on disk, what the public train features could not tell us becomes testable: (1) one pass over the 2,699 train
passages at full length keeping the per-token scores (the public features stop at 160 tokens and 38% of train
passages hit that limit, 29% to 46% by class; per-token scores give the whole curve of window lengths offline, new
features, and a check that our copies reproduce the public features at 160); (2) more labelled rows for the
likelihood head (the 5,962 public host-format passages; risk: generation settings unlike the host's); (3) other
prefixes (speculative). Public T4 timing for 1,899 passages: Flash 62 min, GLM-5.3 112 min; local GPU RTX 3090 24 GB.
Security: `ntl-segrun` is another competitor's binary, so it is only to be run through `scripts/sandbox_run.sh`
(bubblewrap: no network, no home directory or repo, host environment cleared, own process namespace, read-only
root; sees /usr, the tool, the segments and one output folder; GPU devices passed with `--gpu`).
`scripts/sandbox_check.sh` checks this with a harmless shell: 39 checks passed, 0 failed
(`logs/sandbox_check.out`); the tool was hashed, not executed, and the GPU only answered a status query, so real
CUDA use inside the sandbox is still untested (it may need more of /sys). Remaining exposure: the NVIDIA driver.
Item 1 is ready to launch, not launched: `scripts/run_glm_local_scores.sh prep|smoke|full [flash|glm53|both]` runs
the Kaggle stage's own pipeline (files written out from `STAGE_FILES` of `src/latest_predict_seven_center_glm2.py`,
prefix and user turn from its `ll_model.json`) inside the sandbox, with `--max-text-tokens 512`, and ends with
`src/glm_local_check.py` (160-token features rebuilt from the per-token scores against the public ones, time per
segment and per row). Outputs in `data/ext/glm_local/{smoke,train_full}/`. Sizes read from the segment headers and
estimated from train.csv: about 479,000 token rows (328,000 text tokens at 160, about 398,000 at full length, longest
passage about 372 tokens); state between segments about 29 GiB for Flash (16,384 values per row) and 11 GiB for
GLM-5.3 (6,144), about 385 GiB written in all; 1.5 to 2.5 h expected. Tested without running the tool: the prep
mode (6 of 6 Flash segments; GLM-5.3 waits for part B), the mounts and the pipeline's imports inside the sandbox,
the comparison script on synthetic scores. Plan on go: `smoke flash` first (16 passages, a few minutes: first real
use of CUDA in the sandbox), then `full`.
**Smoke run, 2026-11-30 12:17: failed at once, nothing computed** (`logs/glm_local_smoke.out`). The tool was built
on Kaggle's system and asks for GLIBC_2.38 and GLIBCXX_3.4.32; this machine (Ubuntu 22.04) has glibc 2.35 and
GLIBCXX_3.4.30, so the loader refused it at the first call (tokenize). Its CUDA libraries need only glibc 2.27 and
its OpenMP need (GOMP_4.5) is met here. Ways out, none taken yet: (1) give the sandbox a newer system instead of this
machine's /usr: the Ubuntu 24.04 base file tree from Canonical (glibc 2.39), unpacked in a folder without sudo, plus
this machine's NVIDIA driver libraries mounted in, which is what a container does; (2) rebuild the tool from source
(llama.cpp b12247 + the author's patch, needs the patch file, cmake and the CUDA 13 compiler, sudo); (3) run the
pass on Kaggle, where the tool is at home (about 5 h of GPU quota).
**Way (1) taken (user's go, 2026-11-30).** `data/ext/glm_local/rootfs-noble/`: the Ubuntu 24.04.5 base tree of
Canonical (`ubuntu-base-24.04.5-base-amd64.tar.gz`, 30 MB, signature of its SHA256SUMS good with this machine's
Ubuntu keyring, checksum OK; glibc 2.39, GLIBCXX_3.4.33; 84 MB unpacked, no sudo). `scripts/sandbox_run.sh --sysroot`
mounts its `/usr` in place of this machine's, and with `--gpu` adds in `/hostlib` this machine's NVIDIA driver
libraries 580.142 (they must match the kernel module; they ask for glibc 2.9 at most), `nvidia-smi` and
`libgomp.so.1`. This machine's own glibc is untouched. `scripts/sandbox_check.sh` on that tree: 44 checks passed, 0
failed (`logs/sandbox_check.out`), including glibc 2.39 in use, the driver libraries loading, and the system loader
resolving every library and version the tool asks for. Log of the refused first run:
`logs/glm_local_smoke_glibc_refused.out`.
**Smoke run on Flash, 2026-11-30 12:24 to 12:28: runs end to end in the sandbox** (`logs/glm_local_smoke.out`,
outputs in `data/ext/glm_local/smoke/`). 16 passages, 2,365 token rows, six segments, 224 s; CUDA works inside the
sandbox on the 24.04 tree. Per segment: load 4 to 34 s, compute 2.2 s in the steady segments (60 s and 10 s in the
first two, 14 s in the last one with the vocabulary scores): with 16 passages the time is one-off costs, so it says
nothing reliable about the time per row of the full pass. The per-token scores are saved and the summaries
recomputed from them equal the run's own CSV (5e-8).
Against the public features at 160 tokens: token count equal for 16 of 16 passages, features close but NOT equal:
correlations 0.974 (lp_q05) to 0.9997 over the 16 passages, typical gap 0.08 to 0.10 standard deviation of a
feature, largest 0.89 sd on one passage; lp_mean differs by 0.001 to 0.06 per passage, top1 by 0 to 3 tokens. The
gap is the same for the passages that fit in 160 tokens (0.098 sd) as for the three longer ones (0.075), so it does
not come from the longer window. The check printed "DIFFERENT" because its thresholds (correlation 0.999, gap below
1% of a sd) assumed near-exact reproduction, which was wrong: the author's own notes call GPU results "not exact"
when the batching changes. Not known yet: whether the gap is batching (other passages in the same decode, decode
size) or the GPU (3090 here, two T4 on Kaggle); a GPU effect would matter for any head fitted on local features and
applied on Kaggle. Two more 16-passage runs would tell (same passages cut at 160; another --seq-batch), about 4 min
each, comparing our own per-token scores. The real test of usability is the CV of the stage with local 160-token
features against 0.7046 with the public ones, after the full pass.
**Two diagnostic runs, 2026-11-30 12:39 to 12:44** (same 16 passages, Flash; `src/glm_local_diag.py`,
`logs/glm_local_diag.out`, outputs `data/ext/glm_local/smoke_cut160/` and `smoke_seqbatch4/`):
- Batching is not the cause. 8 against 4 passages per decode: every token's log-prob moves a little (mean 0.01 per
  token, a passage's mean log-prob by 0.000 to 0.003), features 0.01 sd apart on average. Same settings and same
  batching: bit-identical (the 13 passages under 160 tokens are equal to the last bit between the full-length run
  and the run cut at 160).
- Every local run is 0.093 to 0.098 sd from the public features, including the one with the public settings (cut at
  160, 8 per decode). So about 0.09 sd comes from something else, most likely the GPU setup (one RTX 3090 here, two
  T4 with the layers split on Kaggle; same tool build, same segments by size, same prefix, same token counts). Not
  proven. Consequence: features computed here and on Kaggle are not interchangeable passage by passage; a head fitted
  on local features and applied on Kaggle would see that mismatch. CV inside the local features is unaffected.
- The scores are not causal in this tool: for the three passages longer than 160 tokens, the log-probs of their first
  160 tokens differ between the full-length run and the cut run (mean 0.07 to 0.16 per token, up to 1.4, the first
  token included; their features 0.1 sd apart). So "any window length rebuilt offline from one full-length pass" is
  only an approximation; a true curve needs one pass per length. The clean comparison is full length (local pass)
  against the 160-token cut (public features, 0.7046).
Plan unchanged for the full pass (full length, both models), read differently: its CV against 0.7046 says whether
seeing the whole passage helps; if it does, the head for a submission should be fitted on features computed on
Kaggle's T4s (train scored in a Kaggle notebook, about 5 to 6 h of GPU quota), or the mismatch must first be shown
harmless (a local pass at the public settings, then fit local / test public).
**Full Flash pass, 2026-11-30 12:54 to 14:01: done** (`logs/glm_local_full_flash.out`, `_groups.out`; outputs
`data/ext/glm_local/train_full/flash_scores.npz`, `flash_features.csv`, `flash_timing.json`). 2,699 of 2,699
passages, 474,046 token rows, 395,617 scored tokens (median 130 per passage, longest 381; 1,024 passages, 37.9%,
beyond 160). 66.8 min against the 35 to 45 first projected: segments 4 and 5 took 1,182 s and 981 s because part B's
download (13:16 to 13:54 with its hashing) saturated the disk; the three segments before took 281, 602 and 415 s.
Clean speed: 278 s of compute for the first segment, 1.9 times Kaggle's two T4s. Lesson: no large download or
hashing on this disk during a scoring pass.
Against the public features at 160 tokens, all 2,699 passages: token count equal for every passage; no shift (signed
mean gap below 0.02 sd for every feature but z_mean, +0.023; lp_mean +0.004); random gap of 0.108 sd on average for
the 1,675 passages that fit in 160 tokens and 0.084 for the 1,024 longer ones; 68% of the values within 0.1 sd, 92%
within 0.25, 0.3% beyond 1 sd; correlation per feature 0.94 to 0.998 (z_mean 0.84, a few passages with a tiny
variance term). So the gap between this machine and Kaggle is noise without bias.
**Smoke run on GLM-5.3, 2026-11-30 15:02 to 15:10: clean** (`logs/glm_local_smoke_glm53.out`, outputs in
`data/ext/glm_local/smoke/`). 16 of 16 passages, the 19 segments load and chain, 477 s (first segment 79 s, the
others 7 to 27 s, about 20 s of it reading the file). Against the public features at 160 tokens: token count equal
for 16 of 16, mean |gap| 0.103 sd (Flash on the same passages: 0.089), correlations 0.969 (z_mean) to 0.999.
**Full GLM-5.3 pass launched 2026-11-30 15:12:02** (`logs/glm_local_full_glm53.out`, output
`data/ext/glm_local/train_full/glm53_*`): 2,699 passages, 474,046 token rows, estimated 1 h 30 to 1 h 45. Limit of
2 h 15 set with `timeout 8100` around the script, not with the pipeline's own `--budget-s`: that one projects the
rest as 19 times the first segment, and the first GLM-5.3 segment has 6 layers and a cold load against 4 layers for
the 18 others, so it would likely have stopped a run that fits (wrong fear: the first segment took 227 s, the
pipeline's budget would not have stopped it either).
**Full GLM-5.3 pass: done, 15:12 to 16:04, 52.8 min** (estimate was 1 h 30 to 1 h 45). 2,699 of 2,699 passages,
474,046 token rows; segments 227, 183, 181, 172 s then 135 to 159 s, last one (vocabulary scores) 410 s; 0.00668 s
per row all included against 0.01989 + 1,820 s fixed on Kaggle. GPU 81 °C, 331 W at full load.
Against the public features at 160 tokens (`logs/glm_local_full_glm53_groups.out`): token count equal for all 2,699;
typical gap as for Flash (per passage, mean over the 22 features: median 0.107 sd for the 1,675 that fit in 160
tokens, 0.087 for the 1,024 longer ones), **but 51 passages (1.9%) are far (above 0.5 sd), 17 for Flash, the 17
among the 51.** On every one of them our likelihood is HIGHER than the public one (lp_mean +0.31 to +2.53 for GLM-5.3,
+0.30 to +1.72 for Flash; the other passages: -0.08 to +0.12). Our values are ordinary for the passage's class (median
robust z +0.16, none beyond 3), the public ones are low (median z -1.78, 14 beyond 3): the public run is the odd one.
They come from both public runs (19 of 800, 32 of 1,899), any length, any class. Not the state precision (the public
runs used f32, 8 per decode, no packing, like us). Left as causes: the two T4 with the layers of a segment split
(`--split-mid`), the batch-mates (other passages in the same decode), the cut at 160 inside the run. Not known; if it
is Kaggle's setup, the same happens to about 2% of the passages our stage scores on the test.
**Test run, 2026-11-30 16:22 to 16:37 (user's go): the far passages come from Kaggle's side, not from the batch or
the cut.** The 800 passages of the first public run scored here on GLM-5.3 in the public order, cut at 160 inside
the run, 8 per decode (`NTL_CSV=data/ext/glm_local/pub800_texts.csv NTL_MAXTOK=160 NTL_OUT_NAME=pub800_cut160`, new
`NTL_CSV` option of `scripts/run_glm_local_scores.sh`; `logs/glm_local_pub800_cut160.out`; 115,980 token rows as in
the public run; 14.4 min). Comparison: `src/glm_local_far_passages.py`, `logs/glm_local_far_passages.out`.
- 20 of the 800 passages are far (our full pass more than 0.5 sd from the public features). On them the redo gives
  our full pass's values, not the public ones: lp_mean redo - full pass median +0.011 (-0.04 to +0.19), redo - public
  median +0.53 (up to +1.46); nearer to our full pass for 19 of 20 (the 20th is 0.34 sd from the public, 0.65 from our
  full pass: an ordinary large gap). So same passages, same order, same cut, same decode size on one RTX 3090 do not
  reproduce the public values: what is left is Kaggle's setup (two T4, the layers of a segment split over them).
- **On Kaggle the far passages are the first ones of a decode of 8.** First public run, place in the decode 0 to 7:
  6, 7, 5, 2, 0, 0, 0, 0 passages above 0.5 sd; second public run (against our full pass cut at 160): 22, 7, 3, 1,
  0, 0, 0, 0. 9 of 100 decodes hold one in the first run, 27 of 238 in the second (about 1 decode in 10), with 1 to 4
  passages touched, to different degrees (lp_mean lower by 0.2 to 1.5). Flash is hit in fewer decodes (3 and 8), all
  of them among GLM-5.3's and also in the first places: the trigger goes with the decode, not with chance. No link
  found with the decode's size (tokens in the decode, longest passage). Mechanism unknown: the tool is a closed
  binary (we have the patch's sha256, not the patch).
- Correction of the diagnostic of 12:39: the ordinary gap of 0.1 sd is NOT specific to Kaggle's GPUs. Two runs on
  this machine with the same passages in another order (redo against full pass) are 0.099 sd apart (median per
  passage), the same as redo against public (0.100) and full pass against public (0.102); per token, for the 538
  passages that fit in 160 tokens (same tokens in both runs), only 1.8% of the log-probs are equal, median
  |difference| 0.068, 99% 1.3. The 16-passage test (8 against 4 per decode: 0.01 sd) was too small and too mild a
  change. So a passage's features carry a noise of about 0.1 sd that depends on which passages share its decode, on
  any machine.
Consequences: (1) the published head was fitted on features where about 2% of the GLM-5.3 rows are degraded (20 of
800 and 33 of 1,899);
(2) our stage on Kaggle (same tool, same two T4) presumably degrades the first passages of 1 decode in 10 on the
test as well, i.e. about 2% of the scored passages; (3) nothing in our script causes it and nothing here shows how
to avoid it. Size of what is at stake: the CV difference between local and public features at 160 tokens (+0.0056 at
the submitted settings, +0.0024 over nearby settings) is an upper estimate of what clean test features could bring.

**Stage CV with the local features (`src/glm_stage_local_cv.py`, `logs/glm_stage_local_cv.out`, 2026-11-30).** Same
protocol as `src/glm_stage_cv.py` (stage as submitted: cover 0.30, W 1.5, C 0.05; head refitted without the scored
fold; base 0.6672); only the 54 features change. "12 nearby" = mean over cover 0.20 to 0.40 and W 1 to 2.

| features | stage, 5-fold | 12 nearby | recall glm-5.3 / flash / fable |
|---|---|---|---|
| public, 160 tokens (reference, reproduced) | 0.7046 (.702 .683 .713 .709 .716) | 0.7061 | 0.71 / 0.76 / 0.50 |
| local, cut at 160 | 0.7102 (.711 .700 .720 .704 .716) | 0.7085 | 0.77 / 0.75 / 0.51 |
| local, full length | 0.7124 (.709 .696 .728 .706 .723) | 0.7089 | 0.77 / 0.75 / 0.55 |

- **Full length against 160 tokens, same pass: no measurable gain.** +0.0022 at the submitted settings (49 labels
  differ, 19 right with full length, 13 with 160), +0.0004 over the 12 nearby settings, +0.0001 at C 0.01, -0.0007
  at C 0.25. Window curve (cut offline): 64: 0.6950, 96: 0.7031, 128: 0.7098, 160: 0.7102, 200: 0.7120, 256: 0.7120,
  320 and full: 0.7124: flat from 128 tokens on. Agrees with the public authors' "longer cuts: no gain". On the
  1,024 passages longer than 160 tokens: plain accuracy 0.7998 at 160, 0.8037 at full length (4 passages).
- **Local against public features at 160 tokens: +0.0056** (69 labels differ, 32 right with local, 17 with public;
  per fold +.009 +.017 +.007 -.005 .000); +0.0024 over the 12 nearby settings; +0.0022 at C 0.01, +0.0011 at C 0.25.
  Same sign everywhere, size within the noise of these comparisons (about 0.003 to 0.005).
- **Head fitted on local 160 features, applied to the public ones** (what a head fitted here would meet on Kaggle):
  0.7083 (.704 .691 .719 .709 .719) against 0.7046 for the head fitted on the public ones: +0.0037, no fold lower;
  12 nearby 0.7082 against 0.7061; 42 labels differ, 18 right against 8. The other way (fit public, test local):
  0.7057 against 0.7102 for fit local / test local. So fitting on our features does not hurt on Kaggle-like features,
  and may help a little; a head fitted on full-length features and applied at 160 gives 0.7046 (no gain, 26 / 26).
- Caveat: "local 160" is cut offline from the full-length pass, and the scores are not causal, so it is not exactly a
  pass cut at 160 (exact for the 62% of passages that fit).
**Local pass cut at 160 inside the run, both models, 2026-11-30 17:06 to 18:20 (user's go): done, 74.8 min**
(`logs/glm_local_train_cut160.out`, outputs `data/ext/glm_local/train_cut160/`; estimate 78 min). 2,699 of 2,699
passages, 406,048 token rows, train.csv order, 8 per decode; Flash 31.3 min (segments 271 to 419 s), GLM-5.3 43.3 min
(113 to 185 s, last one 346 s). Token counts equal to the public ones for every passage; mean |gap| with the public
features 0.099 sd (Flash) and 0.134 (GLM-5.3), as for the full pass. Stage CV with these features ("run 160", added
to `src/glm_stage_local_cv.py`; the first output is kept as `logs/glm_stage_local_cv_before_run160.out`, its
sections came out identical in the rerun):

| head fitted on | features of the scored fold | stage, 5-fold | 12 nearby | out-of-fold labels that differ |
|---|---|---|---|---|
| public 160 | public 160 (reference) | 0.7046 (.702 .683 .713 .709 .716) | 0.7061 | |
| run 160 | run 160 | 0.7105 (.709 .702 .722 .704 .716) | 0.7094 | against the reference: 70, right 33 / 17 |
| run 160 | public 160 | 0.7083 (.704 .691 .720 .709 .718) | 0.7078 | against the reference: 44, right 19 / 9 |
| public 160 | run 160 | 0.7065 (.709 .683 .717 .707 .716) | 0.7063 | against run / run: 40, right 8 / 19 |
| run 160 + local 160 (two copies of each row) | public 160 | 0.7061 (.704 .691 .713 .709 .714) | 0.7064 | against the reference: 54, right 22 / 18 |

- The offline cut was a good stand-in: "run 160" and "local 160" differ on 9 out-of-fold labels (0.7105 against
  0.7102), and the head fitted on either gives 0.7083 on the public features.
- **Head fitted on our clean features and applied to the public (Kaggle-like) ones: 0.7083 against 0.7046, +0.0037,**
  per fold +.002 +.008 +.007 .000 +.002; +0.0017 over the 12 nearby settings; at C 0.01 0.7090 against 0.7068
  (+0.0022), at C 0.25 0.7072 against 0.7061 (+0.0011). With both local copies of each training row: 0.7061
  (+0.0015). Same sign in every variant, size +0.001 to +0.004: inside the noise of these comparisons (0.003 to
  0.005), so favourable, not proven.
- **Script ready for a submission (user's request, 2026-11-30): `src/latest_predict_seven_center_glm2_localhead.py`**
  = the 0.685 script with the head's numbers (mean, scale, coef, intercept) refitted on all 2,699 rows of the
  "run 160" features; written by `src/build_glm2_local_head.py` (`logs/build_glm2_local_head.out`). Kept from the
  published head: features, classes, C 0.05, W 1.5, entropy_ref, tok_per_char, prefix, user turn. Kaggle inputs
  unchanged, no dataset to upload. To compare with 0.685 on the public LB; CV of the choice 0.7083 against 0.7046.
  Checks: (1) the recipe on the public features gives the published head back up to the solver's stopping point
  (same standardisation, coefficients within 0.0017 against 0.026 for a C 10% off, same top class on 99.56% of the
  rows; the published coefficients are 0.0007 above the minimum of sklearn's objective, ours 0.0005); (2) every
  top-level statement outside the header and the head is identical to the 0.685 script, the four stage files too;
  (3) the embedded head, read back and run through the stage's own `member_logp`, equals sklearn's log-probabilities
  (1.8e-15); (4) in the stage on the public features, in sample for both heads (NOT CV): refitted 0.7139 (.709 .696
  .726 .722 .716), published 0.7109 (.707 .687 .722 .715 .723); 294 labels changed of 2,699 (0.109, guard at 0.25);
  the two heads differ on 52 labels, 24 right with the refitted one, 16 with the published one. NOT done: an
  end-to-end run of the script (the code is the 0.685 script's, statement for statement). The scale of
  `glm53:z_mean` is 0.64 of the published one and seven others 0.79 to 0.87 (a few degraded rows inflate the public
  spread: z_mean -23.3 on Kaggle against -0.3 here for one passage), so a degraded test row weighs more with this
  head; the cross test (fit ours, test public) includes that effect.

Reading: the longer window is not worth its cost (474,046 token rows against 406,048 at 160 on train, 17% more, for
nothing measurable; a 128-token window would be 367,922 rows, 9% fewer than 160, for 0.7098 against 0.7102). The one
candidate for the submission is the head refitted on local 160-token features (+0.0037 in the cross test), small and
not proven; a clean version needs a local pass cut at 160 (about 80 min GPU for both models), which would also
give the head to put in `ll_model.json`. The 51 passages are the more interesting lead: if their cause is found and
avoidable on Kaggle, the test features get cleaner too.

**Extra head for claude-fable-5 against the two GLMs (`src/glm_stage_fable_head.py`, `logs/glm_stage_fable_head.out`,
2026-11-29): no gain.** On the 473 kept passages the stage labels as one of the three (82 errors inside the three,
ceiling +0.0305): 3-class head on the 54 likelihood features +0.0004 to +0.0019 over the whole grid, nested 0.7050
(.700 .681 .715 .709 .719) against 0.7046; fable-vs-GLM binary head 0 to -0.007; stacked head with the blend's three
log-probs +0.0026 at best (37 labels changed, 16 right, 9 wrong). The likelihood features do not separate fable from
the GLMs beyond what the 18-class member already uses (3-class accuracy on those passages 0.75).

**Shallow ExtraTrees stacker, 3,000 trees (`src/glm_stage_extratrees.py`, `logs/glm_stage_extratrees.out`,
2026-11-29): much worse than the blend.** Best cell depth 3, max_features sqrt: on the seven members' log-probs
0.6127 (.604 .600 .628 .604 .628) against 0.6672, then the stage 0.6524 against 0.7046; on members + the 54
likelihood features 0.6505 (.633 .644 .659 .646 .669; second seed 0.6501) against 0.7046. Depth 2 and more columns
per split are worse (down to 0.39 with all columns). With 18 classes a depth-3 tree (8 leaves) starves some classes
(claude-fable-5 recall 0.21-0.23).
**Weights fitted on all rows at once and equal weights (one-off run, same day):** the all-rows hill climbing is as
unsettled as the folds (SVM 0.31 or 0.23, Llama 0.00 or 0.10 depending on the objective). Equal weights (1/7 each),
nothing fitted: blend 0.6676 (.646 .654 .704 .659 .675), then the stage **0.7083** (.698 .689 .719 .713 .723), against
0.6672 / 0.7046 for the hill-climbed weights: the weights buy nothing measurable.

**Gemma-2-9B L24 second pool epoch (`scripts/run_gemma2_9b_l24_ep2.sh`, `logs/gemma2_9b_l24_ep2.out`, 2026-11-29,
08:13 -> 15:30, 435 min): no gain, not used.** Same recipe as the Qwen3-8B's second epoch (continue the epoch-1
adapter, seed 1, lr 5e-5). Accuracy on train.csv at the eight evaluations: 0.5835 0.5824 0.5976 0.5791 0.6113 0.5980
0.6099 **0.6084**, against **0.6239** after epoch 1; training loss 0.94 -> 0.64. The saved adapter
(`models/gemma-2-9b-L24-lora-full-x-ep2`, best selection score, step 10,015) is at 0.6113. The 8B gained +0.017 from
the same recipe; Gemma fits the pool better and train.csv worse. No mixing run from it; the blend keeps the epoch-1
Gemma. Not tried for Llama, Mistral, Danube, GLM.
In the blend (one-off run; equal weights, then the stage): Gemma = epoch 1 + mixing (current) 0.6676 / 0.7083; epoch 1
pool only 0.6661 / 0.7087; epoch 2 pool only (saved) 0.6691 / 0.7083; epoch 2 as an eighth member 0.6679 / 0.7083; no
Gemma at all 0.6665 / 0.7050. Hill-climbed versions within 0.007 of each other. Whichever Gemma is used, the blend
does not move; removing Gemma costs 0.003 after the stage.

## Research on next steps (2026-11-29)

Sources read: the public notebooks at 0.716-0.730 and their write-ups (alexchilton "What Moved the Board", goodpjw2008
"Paired LB Ablations", asteriospanoras "Error Map and Ideas", areebbb, lightningv08, yuna5577 "A Reference LM for the
GLM Head"), 27 forum threads, the competition pages, and the public datasets/models uploaded for the competition
(copies in `ext_kernels/r1129*`, `ext_kernels/forum1129`, `ext_kernels/ds1129`, all ignored by git).

**Facts.**
- Board 2026-11-29: leader 0.820, top 10 at 0.79-0.80, gold line about 0.76, best public notebook 0.730, us 0.677.
  Final deadline 2027-01-13.
- Host: the test has unequal numbers of passages per model, and the mix differs between public and private LB.
  Self-generated training data is allowed, need not be published, cost below the prize ($5k). Public LoRA adapters
  and public datasets are allowed. Test-time use of relationships between test passages is allowed.
- The host's request format is known (Open Pool `source_protocol.csv`, "host_exact"):
  `{prompt}\n\nWrite a single paragraph of about {N} words, with no title or headings.`, N log-uniform in 40-250.
- Four of the 18 classes have open weights: glm-5.3, glm-5.3-flash, kimi-k3 and qwen3.8-max (Qwen3.8-2.4T-A95B).
  Public uploads made for this competition: Kimi-K3 with INT3 experts for T4 (andy2709 = the LB leader), Kimi-K3 2-bit
  and GLM-5.3 int4 per-layer stores (rameshln), Qwen3.8-2.4T IQ2_XXS one GGUF per layer (kilupy, 4 datasets), Kimi-K3
  UD-Q1_0 segments for ntl-segrun (xerneas). No public train features yet for Qwen, or for Kimi above 1 bit.
- On our predictions (equal weights + stage, 0.7083), fixing every error that involves one of the four open-weight
  classes gives 0.8214 (+0.113): kimi-k3 +0.0445 (120 errors), qwen3.8-max +0.0196 (53), the two GLMs +0.0612 (165).
- The public line from 0.716 to 0.730 is small rule changes inside the noise; its authors say so. Paired LB tests of
  four ideas that were positive on train (prefix C, PB115 refit, reader mix, "keep every GLM move") all came out lower.
- Public single LoRA readers have OOF 0.605-0.611 (ours 0.60-0.63); the public Qwen3-Embedding-8B multi-depth expert
  0.650. Per-passage CV runs 2-3 points above the LB for others too.
- Gemini 3.7 vs 3.8 Flash: a public set of 8,748 matched Vertex passages (c0nn1e) leaves the pair at AUC 0.63-0.68;
  our blend is at 0.69. Near the floor.

**Measured here on our blend (one-off CPU runs, public train features in `data/ext/ref_lm_features/`).**
- Likelihood features of five small reference LMs (Qwen3.5-2B, Qwen3-4B, Qwen3-8B, Llama-3.1-8B, Gemma-4-12B) added
  to the stage head: -0.002 at 30% cover (one model +0.003), -0.003 to -0.009 at 100%. No gain.
- GLM features on pairs GLM did not write: AUC 0.55-0.69 alone, and they lower the blend's AUC when added. The
  likelihood signal exists only under the author's own weights (GLM vs Flash 0.97, fable vs GLM 0.88).
- Kimi-K3 UD-Q1_0 features (2,394 rows): kimi-vs-rest AUC 0.53 (the blend's own kimi score: 0.94); in the stage head
  +0.002 at 30%, -0.003 at 100%. The 1-bit model does not recognise its own writing.
- Public sibling residual (stylometric logistic regression inside each family): +0.0007 at its strength 0.10.
- Class balancing of the staged scores: +0.003 / +0.009 / +0.013 at strength 0.3 / 0.5 / 1.0 on balanced folds, but
  -0.002 / -0.006 / -0.049 on test sets with unequal class shares. Not used: the test is not balanced.
- Public Qwen3-Embedding-8B expert as an eighth member (its published OOF scores, which were calibrated with the true
  prompt groups and so are flattered): +0.007 at weight 1, +0.016 at weight 3 after the stage. Upper bound only.

**Ranked next steps.**
1. Own-model likelihood for kimi-k3 and qwen3.8-max (the stage extended to the two other open-weight classes), at a
   precision above 1 bit. Largest ceiling (+0.064 together) and the only evidence type with a proven large effect.
   Heavy: 0.6-1 TB of weights per model, a layer-streaming runner, train features computed on Kaggle. Cheapest
   route: graft public artifacts when they appear, each checked first with `src/glm_stage_cv.py` on its public train
   features, as for GLM. First own step if we do not wait: Qwen3.8-max features for a sample of train.csv.
2. Matched data for the readers' final stage: first with the public host-format sets (markbarney 4,964 rows for
   gemini-3.7 / glm / glm-flash / kimi / qwen; c0nn1e 8,748 Gemini rows), one member, 5-fold, about 2 h of GPU. If
   it moves the weak classes, own generation in the host format becomes worth pricing.
3. The GLM corner (claude-fable-5 vs GLM, 82 errors): a reconstructed topic prompt in the stage's prefix, or the
   int4 GLM store. Needs GLM runs on train.csv on Kaggle (about 6 h of T4), then our CV.
4. Small, cheap, CV-able here: PB115 token-aligned features from the public per-token scores (others: +0.002 LB,
   +0.006 train), GLM cover 20% instead of 30% to free about 45 min for a later Kimi/Qwen stage.
Not worth doing: more same-recipe members or second epochs, reference-LM features, Kimi at 1 bit, sibling residual,
typography rules, class balancing, tuning the stage's settings, Gemini 3.7/3.8 specialists.

**Step 2 tested: public host-format passages in the mixing stage, Gemma-2-9B L24 (2026-11-29, 16:18 -> 18:38,
140 min; `src/build_matched_rows.py`, `scripts/run_gemma2_9b_l24_matched_folds.sh`,
`logs/gemma2_9b_l24_matched_folds.out`): no gain, worse as is.** 5,962 passages (about 1,000 each for gemini-3.7-flash,
gemini-3.8-flash, glm-5.3, glm-5.3-flash, kimi-k3, qwen3.8-max; five-model set of markbarney + Gemini pairs of c0nn1e,
Gemini passages with an em dash dropped, 2 dropped for 8-gram overlap with train.csv) added once to every fold,
class weights equalising the total weight per class.
- Gemma alone: **0.5890** (.591 .556 .594 .624 .580) against 0.6345 (.619 .641 .635 .639 .639) without the rows and
  0.6238 pool only. The six classes get over-predicted (1,237 predictions for 900 passages) in spite of the class
  weights: their recall 0.513 -> 0.558, the twelve others 0.695 -> 0.605.
- With the same per-class correction applied to both runs (equal mean probability per class, per fold): 0.6264
  against 0.6338; the six classes 0.509 -> 0.488, the twelve 0.696 -> 0.696. The rows do not help the classes they
  were added for.
- In the blend (equal weights, then the stage): Gemma swapped 0.7039 (.700 .694 .713 .696 .716), added as an eighth
  member 0.7061, against 0.7083.
Reading: passages in the host's request format from public routes are still not host-like enough to add anything
after a pool epoch that already holds about 10k passages per class. Paying for our own generation with the same
recipe is not supported by this test. Fold adapters in `models/gemma-2-9b-L24-lora-mix-x-nopool-matched-fold<k>/`
(not used).

## Earlier list (2026-11-13 to 11-19; kept for the details, order replaced by the plan above)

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
- **Qwen3-8B epoch-2 mixing without pool rows** (`scripts/run_qwen3_8b_ep2_nopool_folds.sh`, `--pool_rows 0`): **62.50%**
  (folds .624 .613 .628 .652 .608; halfway checkpoint 62.69%) vs 61.31% with 20k pool rows: best single model.
  Hill-climbing blend with GLM mix + SVM: stacked OOF **65.54%** (folds .657 .624 .685 .667 .643), mean weights
  0.219 / 0.223 / 0.558. Full-train fit (`scripts/run_qwen3_8b_ep2_nopool_final.sh`, 32 min, last-500 loss 0.344)
  uploaded 2026-11-20 as the private dataset "NTL Qwen3-8B ep2 nopool final LoRA"
  (ogrellier/ntl-qwen3-8b-ep2-nopool-final). Kaggle script `src/latest_predict_8b_nopool_glm_svm.py` (input check
  requires the 212,623-row pool, Version 15): to submit.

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
- 2026-12-03, second NVMe (Lexar NM790 2 TB, ext4, `/data`, fstab with `nofail`; PCIe 3.0 x4 in that slot). Moved
  there with `scripts/move_to_data.sh` (log `logs/move_to_data.out`): `models` -> `/data/name-that-llm/models`,
  23 of the 25 `upload/<name>` folders -> `/data/name-that-llm/upload/<name>` (one symlink each; `upload/` itself
  stays), `~/.cache/huggingface` -> `/data/huggingface`. The old paths still work through the symlinks; hard links
  between `models/` and `upload/` were kept. Left on the root disk: `upload/ntl-pool-checkpoints` and
  `upload/ntl-qwen-lora` (2.0 GiB, each holds a git-tracked `dataset-metadata.json`; their files are now plain
  copies), `.venv`, `data/`, `cache/`. Copy checked file by file by checksum against the originals, the 25 GLM
  segments against their sha256 lists; originals then deleted. Root disk 88% -> 23% full (691 GiB free), `/data`
  31% (1.3 TiB free). The Intel 660p read at only 0.45-0.53 GB/s during the copy (100% busy): large downloads and
  new big files go to `/data`. If `/data` is not mounted the symlinks dangle and jobs fail at once.
