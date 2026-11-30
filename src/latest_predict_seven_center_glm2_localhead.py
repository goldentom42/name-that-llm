"""Name That LLM: the seven-member blend with the pair-centred head, followed by the second version of the GLM
likelihood stage (public notebook "0.716 | Robust GLM-5.3 Likelihood + User Prefix"). The first version of the stage
(src/latest_predict_seven_center_glm.py) took the public LB from 0.644 to 0.664.

THIS FILE = src/latest_predict_seven_center_glm2.py (public LB 0.685 on 2026-11-30) with ONE change: the numbers of
the stage's fitted head (ll_model.json: mean, scale, coef, intercept) are refitted on features WE computed. Written
by src/build_glm2_local_head.py; nothing else differs (same blend and weights, same stage files, same settings).
  Why: the public train features the published head was fitted on come from Kaggle's two T4, where the first
  passages of about one decode in ten get a degraded likelihood (about 2% of the rows; do-it-next.md, 2026-11-30).
  Ours come from a pass on one RTX 3090 with the same tool, segments, prefix and 160-token cut
  (data/ext/glm_local/train_cut160), where this does not happen.
  CV (src/glm_stage_local_cv.py: 5 folds by prompt, head refitted without the scored fold, stage as submitted, blend
  without the pair-centred head, base 0.6672): head fitted on our features and applied to the PUBLIC ones, which is
  what it meets on Kaggle, 0.7083 (.704 .691 .720 .709 .718) against 0.7046 (.702 .683 .713 .709 .716) for the head
  fitted on the public ones. +0.0037, no fold lower, +0.001 to +0.004 across variants: inside the noise of these
  comparisons, favourable, not proven. The head below is fitted on all 2,699 rows, like the published one.

What runs, in order:
  1. Checks of the stage's inputs (the 25 model segments with their exact sizes, the scoring tool by sha256 and its
     CUDA libraries, both tokenizers on three test passages; in a commit run also the 0.716 notebook's GPU smoke
     test: the first Flash segment loaded and run on those three passages). A failure stops the notebook before
     anything slow.
  2. Our seven-member blend: the text of src/latest_predict_seven_center.py is embedded below (BLEND_SRC; it differs
     from that file by the WEIGHTS line only: weights refitted with the stage in place by src/glm_stage_reweight.py,
     the previous ones kept in a comment), written to a file and run as a separate process, so that both GPUs are completely free when it
     ends. It writes submission.parquet and its final scores (blend + head) to an .npz file.
  3. The GLM likelihood stage, 0.716 version. The test passages are ranked by the probability our blend gives to
     glm-5.3 + glm-5.3-flash; the top ones are scored, first 160 tokens, under the real GLM-5.3-Flash and GLM-5.3
     (3-bit GGUF layer segments streamed one at a time by ntl-segrun, a patched llama.cpp). 54 likelihood features
     per passage go through a fitted 18-class logistic regression whose log-probabilities are added to our scores
     for those passages. submission.parquet is rewritten with the new argmax.
     What differs from the first version:
       - before each passage the models see a request like the one that produced it ("Write a single paragraph of
         about N words, with no title or headings.", Reasoning Effort: Low) instead of an empty user turn;
       - the head is refitted on features computed with that prefix, and its weight is 1.5 instead of 1.0;
       - at most 30% of the test is scored instead of 15%, as many passages as fit before 8.8 h after the start of
         this script (the stage's time planner; the 90,000-token cap is gone);
       - if a model runs slower than planned, the stage keeps the top passages that still fit instead of giving up.
  4. A final check of submission.parquet, and how many labels the stage changed.

Not ours: the stage's four Python files are copied unchanged from the public notebook "0.716 | Robust GLM-5.3
Likelihood + User Prefix" (estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix, as downloaded on 2026-11-29; its
embedded archive, sha256 8e955eb2...d52b27), and the stage is called with that notebook's arguments. The head's
layout, its 54 features, its weight W, entropy_ref and its recipe (standardise, logistic regression, C 0.05) are that
notebook's too; only its numbers are refitted here. The stage, ntl-segrun and the published head are by Jose Padilla
(estopadilla), the user-turn prefix idea by prvsiyan, the segment GGUFs by jamesliebel, the open weights by Z.ai.

CV of the stage with the published recipe refitted per fold on the public features: 0.7046 (src/glm_stage_cv.py).
The measure for this file is the public LB against 0.685 (the same script with the published head).

If the stage fails or falls back (a missing input, the tool crashing, not enough time for 50 passages, or its own
guard: more than 25% of all labels changed), the notebook FAILS on purpose: a silent fall-back to the blend would
score about 0.644 and read as "the new stage is worse". The one accepted fall-back is a test set too small to
select 50 passages (the commit run, 3 rows): the stage then leaves the blend's submission in place and says so.

Kaggle: GPU T4 x2, internet off. Inputs: those of the notebook that scored 0.685, unchanged (the blend's datasets,
the 25 segment files, the tool). The segments are found by file name and exact size anywhere under /kaggle/input and
the tool by its sha256 with its three CUDA libraries in lib/ next to it, so any complete copy works. Ours
(2026-11-30, account ogrellier):
  - "NTL GLM-5.3 IQ3_XXS segments A (copy)" and "NTL GLM-5.3 IQ3_XXS segments B (copy)" (public) and "NTL
    GLM-5.3-Flash IQ3_XXS segments (copy)" (private): the 19 + 6 segments;
  - "NTL ntl-segrun binary (copy)" (private): ntl-segrun and its libraries.
  The names in the input check's error messages (jamesliebel's mirrors, emptied on 2026-11-30, and the notebook
  estopadilla/ntl-glm-prefix-ab) are those of the original script and are left as they are.
Run time: the blend (about 3.5 h) + the stage. By the stage's own estimate, 30% of a 4,000-passage test is about
3 h (53 min of loading + 0.031 s per token position); the stage must end by 8.8 h.

Env overrides (tests): NTL_INPUT_ROOT (default /kaggle/input), NTL_TEMP (default /kaggle/temp), NTL_OUT,
NTL_DATA_DIR, NTL_SKIP_BLEND=1 (the scores file and the submission already exist), NTL_GLM_PIPELINE (a stand-in for
run_pipeline.py), NTL_SEGRUN_SHA (a stand-in tool). Every NTL_* variable is passed on to the blend.
"""
import hashlib, json, os, shutil, subprocess, sys, time
import numpy as np, pandas as pd

ON_KAGGLE = os.path.isdir('/kaggle/input')
INPUT_ROOT = os.environ.get('NTL_INPUT_ROOT', '/kaggle/input')
TEMP = os.environ.get('NTL_TEMP', '/kaggle/temp' if ON_KAGGLE else 'glm_stage_tmp')
OUT = os.environ.get('NTL_OUT', '/kaggle/working/submission.parquet' if ON_KAGGLE else 'submission.parquet')
SCORES = os.path.join(TEMP, 'final-logits.npz')
STAGE_DIR, STAGE_OUT, STAGE_BIN = os.path.join(TEMP, 'v1'), os.path.join(os.path.dirname(os.path.abspath(OUT)), 'v1'), os.path.join(TEMP, 'v1-bin')
LIBS = ('libcublas.so.13', 'libcublasLt.so.13', 'libcudart.so.13')
MIN_TEXTS = 50  # the stage's own --min-texts default: below it the blend's submission is kept
MAX_COVER = 0.30  # the stage's own --max-cover default
DEADLINE_H = 8.8  # the 0.716 notebook's V1_DEADLINE_H: all of the stage ends this many hours after the start (the limit is 9 h)
SEGRUN_SHA = os.environ.get('NTL_SEGRUN_SHA', 'a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0')  # the build the 0.716 notebook pins
COST = dict(fixed_s_flash=1350.0, row_s_flash=0.011308, fixed_s_glm53=1819.9, row_s_glm53=0.019887)  # the 0.716 notebook's V1_COST (time estimate)

# segment file -> exact size in bytes (the 0.702 notebook's pinned list; the 0.716 notebook reads the same 25 files)
SEGMENTS = {'glm53_iq3xxs-seg00-of-19-L0-6.gguf': 12753355264,
 'glm53_iq3xxs-seg01-of-19-L6-10.gguf': 15651714688,
 'glm53_iq3xxs-seg02-of-19-L10-14.gguf': 14583346912,
 'glm53_iq3xxs-seg03-of-19-L14-18.gguf': 14583346912,
 'glm53_iq3xxs-seg04-of-19-L18-22.gguf': 14583346912,
 'glm53_iq3xxs-seg05-of-19-L22-26.gguf': 14583346912,
 'glm53_iq3xxs-seg06-of-19-L26-30.gguf': 14583346912,
 'glm53_iq3xxs-seg07-of-19-L30-34.gguf': 14583346912,
 'glm53_iq3xxs-seg08-of-19-L34-38.gguf': 14583346912,
 'glm53_iq3xxs-seg09-of-19-L38-42.gguf': 14583346912,
 'glm53_iq3xxs-seg10-of-19-L42-46.gguf': 14583346912,
 'glm53_iq3xxs-seg11-of-19-L46-50.gguf': 14583346912,
 'glm53_iq3xxs-seg12-of-19-L50-54.gguf': 14583346912,
 'glm53_iq3xxs-seg13-of-19-L54-58.gguf': 14583346912,
 'glm53_iq3xxs-seg14-of-19-L58-62.gguf': 14583346912,
 'glm53_iq3xxs-seg15-of-19-L62-66.gguf': 14583346912,
 'glm53_iq3xxs-seg16-of-19-L66-70.gguf': 14583346912,
 'glm53_iq3xxs-seg17-of-19-L70-74.gguf': 14583346912,
 'glm53_iq3xxs-seg18-of-19-L74-78.gguf': 16345433920,
 'flash_iq3xxs-seg00-of-06-L0-8.gguf': 14879704352,
 'flash_iq3xxs-seg01-of-06-L8-16.gguf': 22864262976,
 'flash_iq3xxs-seg02-of-06-L16-24.gguf': 21821175680,
 'flash_iq3xxs-seg03-of-06-L24-32.gguf': 21821175680,
 'flash_iq3xxs-seg04-of-06-L32-40.gguf': 21821175680,
 'flash_iq3xxs-seg05-of-06-L40-45.gguf': 14407253632}

# ---------------------------------------------------------------- our blend: src/latest_predict_seven_center.py, with the WEIGHTS line changed (see there)
BLEND_SRC = r'''"""Name That LLM: seven-member blend with the pair-centred head.

Members (18 class probabilities per test text each; the submission is the argmax of the weighted sum of their logs).
Every LLM adapter is a full-train fit: a pool-trained LoRA continued on all of train.csv x5 without pool rows.
  - Qwen3-8B-Base LoRA, two pool epochs then train.csv (scripts/run_qwen3_8b_ep2_nopool_final.sh; 5-fold CV 0.6250);
  - GLM-4-9B cut to 20 layers (scripts/run_glm4_9b_final.sh; CV 0.5987);
  - Llama-3.1-8B cut to its first 24 layers (scripts/run_llama31_8b_l24_final.sh; CV 0.6443);
  - H2O Danube3-4B base (scripts/run_danube3_4b_final.sh; CV 0.6183);
  - Gemma-2-9B cut to its first 24 layers (scripts/run_gemma2_9b_l24_final.sh; CV 0.6347);
  - Mistral-7B-v0.3 cut to its first 24 layers, pool epoch and train.csv pass both with schedule-free AdamW
    (scripts/run_mistral7b_l24_full_sf.sh, scripts/run_mistral7b_l24_sfmix_final.sh; CV 0.6147);
  - LinearSVC on 4 TF-IDF views, refitted here on the pool + all of train.csv (as src/latest_predict_svm.py); its
    probabilities are the softmax of its decision scores, as in its OOF file.
The weights are the mean of the 5 fold weights from nested hill climbing (src/blend_hill_climb.py; GroupKFold by
prompt_id) on the 5-fold OOF predictions of the seven recipes: stacked 0.6672 (folds .648 .654 .706 .659 .669). The
six-member blend it extends (src/latest_predict_six_center.py with its full-train switch on: 0.6617, folds .656 .639
.683 .659 .671) scored 0.642 on the public LB. The +0.005 is inside the fold spread.

Pair-centred head, unchanged from src/latest_predict_8b_glm_svm_center.py:
  - the Qwen3-8B pass also returns, for every test text and every train.csv text, its hidden states mean-pooled over
    the tokens (position 0 excluded) at depths 8 / 16 / 24 / 30 / 36 and the last token of the final layer (24,576 values);
  - test texts are paired by TF-IDF similarity (words and word pairs, fitted on the test set): two texts are a pair
    when each is the other's nearest neighbour; no threshold. Texts left unpaired keep the plain blend;
  - a logistic regression (L2 1e-4, standardised features) is fitted on train.csv texts centred inside random pairs of
    the same prompt (4 pairings); for a paired test text its log-probabilities on (text - mean of the pair) are added
    to the blend score with weight 0.75 (0.5 in the earlier scripts; re-tuned on this seven-member blend by
    src/center_probe_retune.py: 0.75 to 1.0 is at or above 0.5 in every simulated test set, by at most 0.0045).
NTL_CENTER=0 turns the head off.

No LLM fits on one T4, so each base is split across both GPUs (device_map), used, then freed. Llama, Gemma and
Mistral are attached whole and cut at load: the config is given 24 layers, so the weights of the later layers are
never read. The LoRA is not merged: forward hooks add alpha / r * B @ (A @ x) to each target layer. fp16 (the T4 has
no native bf16); rows that overflow are redone in bf16. The SVM runs first, on CPU, and its matrices are freed before
the GPU part.

Local check of the Mistral member through this loader: scripts/check_seven_center_local.sh (its pool adapter on
train.csv against the training run's own predictions). The other members' paths are those of the six-member script,
which has run on Kaggle (just under 3 h); Mistral adds one more 24-layer pass.

Kaggle: GPU T4 x2, internet off. Inputs (the six-member notebook's, plus the two marked NEW):
  - the competition data;
  - Qwen3-8B-Base as a Kaggle Model (a config.json of model_type qwen3 whose path contains "8b" and "base");
  - dataset ogrellier/ntl-qwen3-8b-ep2-nopool-final ("NTL Qwen3-8B ep2 nopool final LoRA");
  - dataset ogrellier/ntl-glm4-9b-l20-base ("GLM-4-9B first 20 layers NTL base");
  - dataset ogrellier/ntl-glm4-9b-l20-mix-final ("GLM-4-9B L20 NTL mix final LoRA");
  - Llama-3.1-8B as a Kaggle Model, the base one, not Instruct (alexchilton/llama-3-1-8b-base);
  - Gemma-2-9B as a Kaggle Model, google/gemma-2, Transformers, gemma-2-9b (not gemma-2-9b-it);
  - dataset ogrellier/ntl-danube3-4b-base ("H2O Danube3-4B base");
  - datasets ogrellier/ntl-llama31-8b-l24-pool, ogrellier/ntl-danube3-4b-pool, ogrellier/ntl-gemma2-9b-l24-pool,
    Version 2 of each (the version that holds the <name>-lora-mix-x-nopool-final folder);
  - NEW: Mistral-7B-v0.3 as a Kaggle Model, the base one, not Instruct: alexchilton/mistral-7b-v0-3-base (model_type
    mistral, 32 layers, vocabulary 32768; the official mistral-ai/mistral on Kaggle is v0.1, vocabulary 32000, and
    is refused);
  - NEW: dataset ogrellier/ntl-mistral7b-l24-mix-final ("NTL Mistral-7B L24 mix final LoRA");
  - dataset crtproduction/name-that-llm-open-pool (ntl_open_pool.parquet), Version 15 (212,623 rows, the one all CV
    used; later versions add and remove rows).

All inputs (data, pool, the six bases with every weight shard, the six adapters and their fit to the bases, that the
installed transformers knows each base's model class and loads its tokenizer, and that Mistral's tokenizer gives the
token ids training saw) are checked before anything slow runs; a failure lists every problem at once.

Env overrides: NTL_DATA_DIR, NTL_POOL, NTL_TF_DIR, NTL_OUT, NTL_BATCH, NTL_BASE_<KIND> (QWEN8B, GLM, LLAMA, DANUBE,
GEMMA, MISTRAL), NTL_ADAPTER_<KIND> (tests: an adapter folder used in place of the member's), NTL_SKIP_SVM (tests),
NTL_ONLY (tests: comma-separated LLM members to run), NTL_CENTER, NTL_SAVE_SCORES (an .npz path: the final scores,
blend + head, are saved there with the test ids and the class order), NTL_GPU_MEM (weights per GPU, default 9.5GiB; a
single 24 GB card needs more).
"""
import gc, glob, json, os, re, time
import pyarrow.parquet as pq
from safetensors import safe_open
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, scipy.sparse as sp, torch, transformers
from safetensors.torch import load_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

ON_KAGGLE = os.path.isdir('/kaggle/input')
LLM_MEMBERS = [  # (base kind, adapter folder, Kaggle dataset): all full-train fits, no switch
    ('qwen8b', 'Qwen3-8B-Base-lora-mix-ep2-nopool-final', 'ntl-qwen3-8b-ep2-nopool-final'),
    ('glm', 'glm-4-9b-hf-L20-lora-mix-lr5e-5-final', 'ntl-glm4-9b-l20-mix-final'),
    ('llama', 'Llama-3.1-8B-L24-lora-mix-x-nopool-final', 'ntl-llama31-8b-l24-pool'),
    ('danube', 'h2o-danube3-4b-base-lora-mix-x-nopool-final', 'ntl-danube3-4b-pool'),
    ('gemma', 'gemma-2-9b-L24-lora-mix-x-nopool-final', 'ntl-gemma2-9b-l24-pool'),
    ('mistral', 'Mistral-7B-v0.3-L24-lora-mix-sfmix-nopool-final', 'ntl-mistral7b-l24-mix-final'),
]
# Per base kind: what its config.json must say (model_type, layers, hidden_size), the layers kept at load (None =
# all), words its path must / must not contain on Kaggle (lower case, '-' and '_' kept), a word the adapter's
# recorded base must contain, the local folder or Hugging Face id, and what to attach on Kaggle. Optional: vocab
# (the config's vocab_size) and probe (the token ids its tokenizer must give for PROBE_TEXT, as in training).
SPEC = {
    'qwen8b': dict(model_type='qwen3', layers=36, hidden=4096, keep=None, need=('8b', 'base'), refuse=('embedding',), adapter_base='qwen3-8b',
                   local='Qwen/Qwen3-8B-Base', what='Qwen3-8B-Base (Kaggle Model)'),
    'glm': dict(model_type='glm', layers=20, hidden=4096, keep=None, need=(), refuse=(), adapter_base='glm',
                local='upload/ntl-glm4-9b-l20-base', what='the 20-layer GLM base (dataset ogrellier/ntl-glm4-9b-l20-base)'),
    'llama': dict(model_type='llama', layers=32, hidden=4096, keep=24, need=(), refuse=('instruct',), adapter_base='llama-3.1',
                  local='models/Llama-3.1-8B', what='Llama-3.1-8B, the base one (Kaggle Model)'),
    'danube': dict(model_type='llama', layers=24, hidden=3840, keep=None, need=(), refuse=('chat',), adapter_base='danube',
                   local='models/h2o-danube3-4b-base', what='the Danube3-4B base (dataset ogrellier/ntl-danube3-4b-base)'),
    'gemma': dict(model_type='gemma2', layers=42, hidden=3584, keep=24, need=(), refuse=('-it',), adapter_base='gemma-2',
                  local='models/gemma-2-9b', what='Gemma-2-9B, gemma-2-9b not -it (Kaggle Model google/gemma-2)'),
    'mistral': dict(model_type='mistral', layers=32, hidden=4096, keep=24, need=(), refuse=('instruct',), adapter_base='mistral-7b', vocab=32768,
                    probe=[1, 7388, 1137, 17472, 29523, 29515, 1146, 29510, 29481, 29473, 29538, 29491, 29555, 29501, 22241, 29493, 3925, 29510,
                           29475, 1146, 29572, 781, 781, 29501, 2647, 29688, 1101, 29113, 1808, 1749, 1132, 5386, 29606],
                    local='models/Mistral-7B-v0.3', what='Mistral-7B-v0.3, the base one, not v0.1 and not Instruct (Kaggle Model alexchilton/mistral-7b-v0-3-base)'),
}
PROBE_TEXT = "Name that LLM: it's 3.7-flash, isn't it?\n\n- naïve café — “quoted”"
# Log-probability weights: mean over the 5 folds of the hill-climbing weights fitted on the other 4 folds
# (src/blend_hill_climb.py) on the seven recipes' 5-fold OOF predictions: stacked 0.6672 (folds .648 .654 .706 .659
# .669). Fold weights 8B / GLM / SVM / Llama / Danube / Gemma / Mistral:
# .111/.111/.222/.111/.222/.111/.111, .303/.101/.313/.000/.101/.101/.081, .253/.000/.373/.133/.000/.120/.120,
# .247/.125/.136/.123/.123/.123/.123, .333/.167/.167/.000/.000/.167/.167.
# weights refitted with the GLM stage in place (src/glm_stage_reweight.py: hill climbing on the balanced accuracy AFTER the stage, mean of the five folds;
# nested CV after the stage 0.7076 against 0.7046 with the previous weights, +0.0029, inside the noise). Previous weights (fitted on the blend's own score):
# WEIGHTS = {'qwen8b': 0.249, 'glm': 0.101, 'svm': 0.242, 'llama': 0.073, 'danube': 0.089, 'gemma': 0.125, 'mistral': 0.120}
WEIGHTS = {'qwen8b': 0.128, 'glm': 0.088, 'svm': 0.294, 'llama': 0.103, 'danube': 0.132, 'gemma': 0.175, 'mistral': 0.080}
MAXLEN = 384  # training's max length
POOL_ROWS = 212_623  # open pool Kaggle Version 15, the one the SVM's CV and blend weights were computed with
MEMORY_PER_GPU = os.environ.get('NTL_GPU_MEM', '9.5GiB')  # enough for half the weights, with room for activations on each 15 GB card
PRE = 'base_model.model.'
# Pair-centred head (src/center_probe.py): hidden-state depths of the Qwen3-8B, L2 strength, weight in the blend score
# (the values most often chosen on the 4 other folds in src/center_probe_cluster.py), random pairings of train.csv.
DEPTHS, CENTER_L2, CENTER_A, PAIRINGS = [8, 16, 24, 30, 36], 1e-4, 0.75, 4

# ---------------------------------------------------------------- inputs

def find_data_dir():
    if os.environ.get('NTL_DATA_DIR'): return os.environ['NTL_DATA_DIR']
    if not ON_KAGGLE: return '.'
    hits = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)
            if os.path.exists(os.path.join(os.path.dirname(p), 'test.csv'))]
    assert hits, 'competition data not found under /kaggle/input'
    return hits[0]


def find_pool():
    if os.environ.get('NTL_POOL'): return os.environ['NTL_POOL']
    if not ON_KAGGLE: return 'data/open_pool/ntl_open_pool.parquet'
    hits = glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)
    assert hits, 'attach the dataset crtproduction/name-that-llm-open-pool as a notebook input'
    return hits[0]


def base_matches(kind, cfg, path=None):
    """Problems (empty = none) of a config, and of its folder path when given, as the base of member `kind`."""
    sp, bad = SPEC[kind], []
    for key, want in (('model_type', sp['model_type']), ('num_hidden_layers', sp['layers']), ('hidden_size', sp['hidden'])):
        if cfg.get(key) != want: bad.append(f'{key} {cfg.get(key)}, expected {want}')
    if sp.get('vocab') and cfg.get('vocab_size') != sp['vocab']: bad.append(f'vocab_size {cfg.get("vocab_size")}, expected {sp["vocab"]}')
    if path is not None:
        p = path.lower()
        bad += [f'path lacks "{w}"' for w in sp['need'] if w not in p] + [f'path contains "{w}"' for w in sp['refuse'] if w in p]
    return bad


def find_base(kind):
    env = os.environ.get(f'NTL_BASE_{kind.upper()}')
    if env: return env
    if not ON_KAGGLE:  # a local folder, or a Hugging Face id resolved to its cached snapshot
        b = SPEC[kind]['local']
        if os.path.isdir(b): return b
        from huggingface_hub import snapshot_download
        return snapshot_download(b, local_files_only=True)
    cfgs = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/config.json', recursive=True)]
    hits = [c for c in cfgs if not base_matches(kind, json.load(open(f'{c}/config.json')), c)]
    assert hits, f'{SPEC[kind]["what"]} not found under /kaggle/input (config.json dirs: {cfgs})'
    return sorted(hits)[0]


def find_adapter(name, dataset, root='/kaggle/input'):
    """The adapter folder: named after the adapter, or the dataset root itself (Kaggle unpacks a one-folder upload there)."""
    if os.environ.get('NTL_TF_DIR'): return os.path.join(os.environ['NTL_TF_DIR'], name)
    if not ON_KAGGLE and root == '/kaggle/input': return f'models/{name}'
    found = [os.path.dirname(p) for p in glob.glob(f'{root}/**/adapter_config.json', recursive=True)]
    hits = [d for d in found if os.path.basename(d) in (name, dataset)]
    assert hits, f'attach the dataset ogrellier/{dataset} holding the {name} adapter as a notebook input (adapter_config.json dirs: {found})'
    return hits[0]

# ---------------------------------------------------------------- n-gram SVM (as src/latest_predict_svm.py)

SVM_C, POOL_WEIGHT, CLIP = 0.1, 0.5, 5.0
FW = set(('the a an and or but of to in on at for with by from as that which who whom whose this these those it its is are was '
          'were be been being have has had do does did not no nor so if then than there their they them he she we you i me my our '
          'your his her can could would should may might must will shall just very also however therefore thus moreover although '
          'because while when where why how what all any each every some such only even still yet into about over under between '
          'through during before after above below up down out off again further once here both few more most other own same too').split())
WORD_RE = re.compile(r"\w+|[^\w\s]")


def shape(t): return re.sub(r'[a-z]+', 'x', re.sub(r'[A-Z][a-z]*', 'X', re.sub(r'\d+', '9', t)))
def func(t): return ' '.join(w if w.lower() in FW else '_' for w in WORD_RE.findall(t))


VIEWS = {  # identical to src/ngram_svm_folds.py
    'char': (lambda: TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 5), min_df=3, sublinear_tf=True, max_features=1_000_000, dtype=np.float32), None),
    'word': (lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False, max_features=1_000_000, dtype=np.float32), None),
    'shape': (lambda: TfidfVectorizer(analyzer='char', ngram_range=(1, 4), min_df=3, sublinear_tf=True, lowercase=False, dtype=np.float32), shape),
    'func': (lambda: TfidfVectorizer(ngram_range=(1, 3), min_df=3, sublinear_tf=True, token_pattern=r"\S+", lowercase=False, dtype=np.float32), func),
}


def sample_weights(pool, y, n_classes, clip):
    """As src/train_pool.py: clipped match_weight, every class the same total, mean 1."""
    w = np.minimum(pool.match_weight.values, clip)
    w = w / np.bincount(y, weights=w, minlength=n_classes)[y]
    return w / w.mean()


def predict_svm(train, test, labels, pool_path):
    T = time.time(); l2i = {l: i for i, l in enumerate(labels)}
    pool = pd.read_parquet(pool_path, columns=['text', 'model', 'match_weight'])
    y_p, y_t = pool.model.map(l2i).values, train.model.map(l2i).values
    assert not np.isnan(y_p.astype(float)).any(), 'pool labels differ from train.csv labels'
    parts = {'pool': [], 'train': [], 'test': []}
    for name, (make, f) in VIEWS.items():
        v = make(); tx = (lambda s: [f(x) for x in s]) if f else list
        parts['pool'].append(v.fit_transform(tx(pool.text)))
        parts['train'].append(v.transform(tx(train.text))); parts['test'].append(v.transform(tx(test.text)))
        print(f'svm {name}: {len(v.vocabulary_)} features, {(time.time() - T) / 60:.1f} min', flush=True)
        del v
    Xp, Xt, Xs = (sp.hstack(parts[k], format='csr', dtype=np.float32) for k in ('pool', 'train', 'test')); del parts
    X = sp.vstack([Xp, Xt], format='csr'); del Xp, Xt
    y = np.concatenate([y_p, y_t]); w = np.concatenate([POOL_WEIGHT * sample_weights(pool, y_p, len(labels), CLIP), np.ones(len(train))])
    svc = LinearSVC(C=SVM_C, max_iter=3000).fit(X, y, sample_weight=w); del X
    S = svc.decision_function(Xs).astype(np.float64)
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)  # as the OOF file: softmax of the scores
    print(f'svm: fit on {len(y)} rows, {svc.n_iter_} iterations, {(time.time() - T) / 60:.1f} min', flush=True)
    del svc, pool; gc.collect()
    return P

# ---------------------------------------------------------------- LoRA LLMs (as src/latest_predict_emb8b.py)

def load_base(base_dir, n_labels, pad_id, max_memory, keep=None):
    """The base as a sequence classifier in fp16 across the GPUs. keep = N builds only the first N decoder layers (as
    train_qwen_lora.py --keep_layers N, which cuts after loading): the later layers' weights are left in the files."""
    key = 'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'
    cfg = AutoConfig.from_pretrained(base_dir, num_labels=n_labels)
    if keep:
        assert keep <= cfg.num_hidden_layers, f'{base_dir} has {cfg.num_hidden_layers} layers, cannot keep {keep}'
        cfg.num_hidden_layers = keep
        if getattr(cfg, 'layer_types', None): cfg.layer_types = cfg.layer_types[:keep]
    m, info = AutoModelForSequenceClassification.from_pretrained(base_dir, config=cfg, device_map='auto', max_memory=max_memory, output_loading_info=True, **{key: torch.float16})
    m.eval()
    # Weight check: only the score head may be missing (the adapter file supplies it); nothing of the kept layers may be absent.
    missing = [k for k in info['missing_keys'] if not k.startswith('score.')]
    assert not missing and not info.get('mismatched_keys'), f'{base_dir}: weights missing {missing[:5]}, mismatched {info.get("mismatched_keys")}'
    assert len(m.base_model.layers) == m.config.num_hidden_layers == (keep or cfg.num_hidden_layers)
    m.config.pad_token_id = pad_id
    placed = {str(p.device) for p in m.parameters()}
    assert not placed & {'cpu', 'meta'}, f'model does not fit on the GPUs: {sorted(placed)}'
    return m


class Lora:
    """LoRA applied by forward hooks: out + B' @ (A @ x), with B' = alpha / r * B."""

    def __init__(self, m, adapter_dir):
        self.m, self.ab = m, {}
        mods = dict(m.named_modules())
        for k in load_file(os.path.join(adapter_dir, 'adapter_model.safetensors')):
            if k.endswith('.lora_A.weight'):
                name = k[len(PRE):-len('.lora_A.weight')]
                self.ab[name] = None; mods[name].register_forward_hook(self._hook(name))
        cfg = json.load(open(os.path.join(adapter_dir, 'adapter_config.json')))
        expected = m.config.num_hidden_layers * len(cfg['target_modules'])
        assert len(self.ab) == expected, f'{len(self.ab)} LoRA layers, expected {expected}'

    def _hook(self, name):
        def add(mod, inp, out):
            A, B = self.ab[name]
            return out + (inp[0] @ A.t()) @ B.t()
        return add

    @torch.no_grad()
    def load(self, adapter_dir, dtype):
        cfg = json.load(open(os.path.join(adapter_dir, 'adapter_config.json')))
        scale = cfg['lora_alpha'] / cfg['r']
        sd = load_file(os.path.join(adapter_dir, 'adapter_model.safetensors'))
        params = dict(self.m.named_parameters())
        for name in self.ab:
            dev = params[name + '.weight'].device
            A = sd[f'{PRE}{name}.lora_A.weight'].float(); B = sd[f'{PRE}{name}.lora_B.weight'].float() * scale
            self.ab[name] = (A.to(dev, dtype), B.to(dev, dtype))
        W = params['score.weight']; W.copy_(sd[PRE + 'score.weight'].to(W.device, W.dtype))


def to_bf16(m):
    """In place, parameter by parameter: casting a device_map model as a whole is refused by its dispatch hooks."""
    for x in list(m.parameters()) + list(m.buffers()):
        if x.is_floating_point(): x.data = x.data.to(torch.bfloat16)


def pooled(hidden_states, mask):
    """Features of the centred head, as src/center_probe_extract.py: at each of DEPTHS the mean of the hidden states over
    the real tokens without position 0, then the last real token of the final layer. hidden_states[d] is the output of
    layer d; the last one is after the final norm. The layers sit on two GPUs: everything is brought to the CPU."""
    assert len(hidden_states) == DEPTHS[-1] + 1, f'{len(hidden_states) - 1} layers, DEPTHS ends at {DEPTHS[-1]}'
    w = mask.float().clone(); w[:, 0] = 0; n = w.sum(1, keepdim=True).clamp_min(1)  # a one-token text gets zeros, not NaN
    parts = []
    for d in DEPTHS:
        h = hidden_states[d].float(); wd = w.to(h.device)
        parts.append(((h * wd.unsqueeze(-1)).sum(1) / n.to(h.device)).cpu())
    h = hidden_states[-1].float(); last = h[torch.arange(len(h), device=h.device), mask.sum(1).to(h.device) - 1].cpu()
    return torch.cat(parts + [last], 1).numpy()


@torch.no_grad()
def fill(m, ids, rows, bs, pad_id, out, feats=None):
    """Softmax for `rows` (right padding, last-token pooling as in training), written to out; with feats, the pooled
    hidden states of the same pass are written to it."""
    device = next(m.parameters()).device
    for s in range(0, len(rows), bs):
        idx = rows[s:s + bs]; L = max(len(ids[i]) for i in idx)
        x = torch.tensor([ids[i] + [pad_id] * (L - len(ids[i])) for i in idx], device=device)
        mask = torch.tensor([[1] * len(ids[i]) + [0] * (L - len(ids[i])) for i in idx], device=device)
        o = m(input_ids=x, attention_mask=mask, output_hidden_states=feats is not None)
        out[idx] = o.logits.float().softmax(-1).cpu().numpy()
        if feats is not None: feats[idx] = pooled(o.hidden_states, mask)


def predict_member(kind, base_dir, adapter_dir, texts, n_labels, bs, max_memory, want_feats=False):
    """Class probabilities of `texts`; with want_feats also their pooled hidden states (None otherwise)."""
    T = time.time()
    tok = AutoTokenizer.from_pretrained(base_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = tok(texts, truncation=True, max_length=MAXLEN)['input_ids']
    m = load_base(base_dir, n_labels, pad_id, max_memory, SPEC[kind]['keep']); lora = Lora(m, adapter_dir); lora.load(adapter_dir, torch.float16)
    print(f'{kind}: {base_dir} ({m.config.num_hidden_layers} layers) + {adapter_dir} loaded in {(time.time() - T) / 60:.1f} min', flush=True)
    order = np.argsort([len(x) for x in ids])[::-1]  # longest first: an out-of-memory error shows up at once
    out = np.full((len(ids), n_labels), np.nan, np.float32)
    feats = np.full((len(ids), (len(DEPTHS) + 1) * m.config.hidden_size), np.nan, np.float32) if want_feats else None
    if want_feats: assert m.config.num_hidden_layers == DEPTHS[-1], f'{kind} has {m.config.num_hidden_layers} layers, DEPTHS ends at {DEPTHS[-1]}'
    fill(m, ids, order, bs, pad_id, out, feats)
    ok = np.isfinite(out).all(1) if feats is None else np.isfinite(out).all(1) & np.isfinite(feats).all(1)
    bad = np.where(~ok)[0]
    if len(bad):
        to_bf16(m); lora.load(adapter_dir, torch.bfloat16); fill(m, ids, bad, min(bs, 8), pad_id, out, feats)
    assert np.isfinite(out).all(), f'{adapter_dir}: non-finite probabilities'
    assert feats is None or np.isfinite(feats).all(), f'{adapter_dir}: non-finite hidden-state features'
    print(f'{kind}: {len(ids)} texts, {(time.time() - T) / 60:.1f} min, {len(bad)} rows redone in bf16', flush=True)
    del m, lora; gc.collect(); torch.cuda.empty_cache()  # free both GPUs for the next base
    return out, feats

# ---------------------------------------------------------------- pair-centred head (src/center_probe.py, src/center_probe_cluster.py)

def find_pairs(texts):
    """partner[i] = j when texts i and j are each other's nearest neighbour by TF-IDF cosine (words and word pairs,
    fitted on these texts), else -1; and each text's similarity to its nearest neighbour and to the second one."""
    V = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2).fit_transform(texts)
    S = (V @ V.T).toarray().astype(np.float32); np.fill_diagonal(S, -np.inf)
    nn = S.argmax(1); i = np.arange(len(S)); best = S[i, nn].copy(); S[i, nn] = -np.inf; second = S.max(1)
    partner = np.where(nn[nn] == i, nn, -1)
    assert (partner[partner[partner >= 0]] == np.where(partner >= 0)[0]).all(), 'pairs are not symmetric'
    return partner, best, second


def centred_head(F_train, y, prompts, F_test, partner, n_labels, device):
    """Log-probabilities (test rows x classes, 0 for unpaired rows) of the logistic regression fitted on train.csv
    features centred inside random pairs of the same prompt, applied to each paired test row minus its pair's mean."""
    T = time.time(); rng = np.random.RandomState(0); X, Y = [], []
    for _ in range(PAIRINGS):
        for p in np.unique(prompts):
            g = rng.permutation(np.where(prompts == p)[0])
            if len(g) < 2: continue
            groups = [g[i:i + 2] for i in range(0, len(g) - len(g) % 2, 2)]
            if len(g) % 2: groups[-1] = np.concatenate([groups[-1], g[-1:]])  # an odd prompt: its last group has 3
            for q in groups: X.append(F_train[q] - F_train[q].mean(0)); Y.append(y[q])
    X = torch.tensor(np.concatenate(X), device=device); Y = torch.tensor(np.concatenate(Y), device=device)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); scale = X.shape[1] ** 0.5; X = (X - mu) / sd / scale
    W = torch.zeros(X.shape[1], n_labels, device=device, requires_grad=True); b = torch.zeros(n_labels, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=300, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=1e-6)

    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(X @ W + b, Y) + 0.5 * CENTER_L2 * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        assert torch.isfinite(W).all() and W.abs().max() > 0, 'centred head: the fit diverged or did not move'
        acc = ((X @ W + b).argmax(1) == Y).float().mean().item()
        rows = np.where(partner >= 0)[0]; C = np.zeros((len(F_test), n_labels), np.float32)
        if len(rows):
            Xc = torch.tensor((F_test[rows] - F_test[partner[rows]]) / 2, device=device)  # the row minus the mean of its pair
            C[rows] = ((Xc - mu) / sd / scale @ W + b).log_softmax(-1).cpu().numpy()
    assert np.isfinite(C).all(), 'centred head: non-finite scores'
    print(f'centred head: fitted on {len(Y)} centred train rows ({X.shape[1]} features, accuracy on them {acc:.3f}), '
          f'applied to {len(rows)} paired test rows, {time.time() - T:.0f} s', flush=True)
    return C

# ---------------------------------------------------------------- preflight: every input checked before any slow step

def adapter_layers(adapter_dir):
    """Decoder layers covered by the adapter's LoRA weights, and the score head's shape (read from the file header)."""
    with safe_open(os.path.join(adapter_dir, 'adapter_model.safetensors'), 'pt') as f:
        keys = list(f.keys())
        score = [k for k in keys if k.endswith('score.weight')]
        shape = tuple(f.get_slice(score[0]).get_shape()) if score else None
    layers = {int(m.group(1)) for k in keys if (m := re.search(r'\.layers\.(\d+)\.', k))}
    return layers, shape


def check_base(kind, base_dir):
    """Problems with a base model folder: config, tokenizer and every weight shard it lists."""
    bad = []
    cfg_path = os.path.join(base_dir, 'config.json')
    if not os.path.isfile(cfg_path): return [f'{kind}: no config.json in {base_dir}'], None
    cfg = json.load(open(cfg_path))
    bad += [f'{kind}: {base_dir}: {b}' for b in base_matches(kind, cfg)]
    if not glob.glob(os.path.join(base_dir, 'tokenizer*')): bad.append(f'{kind}: no tokenizer files in {base_dir}')
    index = os.path.join(base_dir, 'model.safetensors.index.json')
    if os.path.isfile(index):
        shards = sorted(set(json.load(open(index))['weight_map'].values()))
        missing = [s for s in shards if not os.path.isfile(os.path.join(base_dir, s))]
        if missing: bad.append(f'{kind}: {len(missing)} of {len(shards)} weight shards missing in {base_dir}: {missing[:3]}')
    elif not glob.glob(os.path.join(base_dir, '*.safetensors')):
        bad.append(f'{kind}: no safetensors weights in {base_dir}')
    # The installed transformers must know this model: its config class, a sequence classifier for it, its tokenizer.
    try:
        c = AutoConfig.from_pretrained(base_dir)
        AutoModelForSequenceClassification._model_mapping[type(c)]
    except Exception as e: bad.append(f'{kind}: transformers {transformers.__version__} cannot build a sequence classifier for {base_dir}: {type(e).__name__}: {str(e)[:200]}')
    try:
        tok = AutoTokenizer.from_pretrained(base_dir)
        if not tok('a b', truncation=True, max_length=MAXLEN)['input_ids']: bad.append(f'{kind}: the tokenizer of {base_dir} returns no tokens')
        if tok.pad_token_id is None and tok.eos_token_id is None: bad.append(f'{kind}: the tokenizer of {base_dir} has neither a pad nor an end token')
        got = tok(PROBE_TEXT, truncation=True, max_length=MAXLEN)['input_ids']
        if SPEC[kind].get('probe') and got != SPEC[kind]['probe']: bad.append(f'{kind}: the tokenizer of {base_dir} under transformers {transformers.__version__} does not give the token ids of training: {got}')
    except Exception as e: bad.append(f'{kind}: transformers {transformers.__version__} cannot load the tokenizer of {base_dir}: {type(e).__name__}: {str(e)[:200]}')
    return bad, cfg


def check_adapter(kind, adapter_dir, cfg, n_labels):
    """Problems with an adapter folder, and its fit to the base: the layers kept, same width, 18-class head."""
    bad = []
    for f in ('adapter_config.json', 'adapter_model.safetensors'):
        if not os.path.isfile(os.path.join(adapter_dir, f)): bad.append(f'{kind}: no {f} in {adapter_dir}')
    if bad or cfg is None: return bad
    layers, shape = adapter_layers(adapter_dir)
    n = SPEC[kind]['keep'] or cfg.get('num_hidden_layers')
    if layers != set(range(n)): bad.append(f'{kind}: adapter covers layers {min(layers)}..{max(layers)}, the base is used with {n}')
    if shape != (n_labels, cfg.get('hidden_size')): bad.append(f'{kind}: adapter score head {shape}, expected {(n_labels, cfg.get("hidden_size"))}')
    acfg = json.load(open(os.path.join(adapter_dir, 'adapter_config.json')))
    base_name = acfg.get('base_model_name_or_path', '').lower()
    if SPEC[kind]['adapter_base'] not in base_name: bad.append(f'{kind}: adapter was trained on {acfg.get("base_model_name_or_path")}')
    return bad


def preflight(data_dir, n_labels, skip_svm):
    """Resolve and check every input; one error listing all problems, before any model or matrix is built."""
    bad, inputs = [], {'llm': []}
    for f in ('train.csv', 'test.csv'):
        if not os.path.isfile(os.path.join(data_dir, f)): bad.append(f'no {f} in {data_dir}')
    if not skip_svm:
        try:
            inputs['pool'] = find_pool()
            cols = set(pq.read_schema(inputs['pool']).names)
            if not {'text', 'model', 'match_weight'} <= cols: bad.append(f'pool {inputs["pool"]} lacks columns: {sorted({"text", "model", "match_weight"} - cols)}')
            rows = pq.ParquetFile(inputs['pool']).metadata.num_rows
            if rows != POOL_ROWS: bad.append(f'pool {inputs["pool"]} has {rows} rows, not {POOL_ROWS}: attach Version 15 of the open pool (the one all CV used)')
        except Exception as e: bad.append(f'pool: {e}')
    only = [k for k in os.environ.get('NTL_ONLY', '').split(',') if k]
    assert set(only) <= set(SPEC), f'NTL_ONLY: unknown members {sorted(set(only) - set(SPEC))}'
    for kind, name, ds in LLM_MEMBERS:
        if only and kind not in only: continue
        base_dir = adapter_dir = cfg = None
        try: base_dir = find_base(kind)
        except Exception as e: bad.append(f'{kind} base: {e}')
        try: adapter_dir = os.environ.get(f'NTL_ADAPTER_{kind.upper()}') or find_adapter(name, ds)
        except Exception as e: bad.append(f'{kind} adapter: {e}')
        if base_dir:
            b, cfg = check_base(kind, base_dir); bad += b
        if adapter_dir: bad += check_adapter(kind, adapter_dir, cfg, n_labels)
        inputs['llm'].append((kind, base_dir, adapter_dir))
    if bad: raise SystemExit('input check failed:\n  - ' + '\n  - '.join(bad))
    print('inputs:', flush=True)
    if 'pool' in inputs: print(f'  svm pool: {inputs["pool"]}', flush=True)
    for kind, base_dir, adapter_dir in inputs['llm']: print(f'  {kind}: base {base_dir}, adapter {adapter_dir}', flush=True)
    return inputs

# ---------------------------------------------------------------- blend


def main():
    T = time.time()
    n_gpu = torch.cuda.device_count()
    assert not ON_KAGGLE or n_gpu >= 2, f'{n_gpu} GPUs visible: set the notebook accelerator to GPU T4 x2'
    data_dir = find_data_dir()
    out_path = os.environ.get('NTL_OUT', '/kaggle/working/submission.parquet' if ON_KAGGLE else 'submission.parquet')
    bs = int(os.environ.get('NTL_BATCH', 16))
    max_memory = {i: MEMORY_PER_GPU for i in range(n_gpu)}
    print('seven-member blend, every LLM adapter a full-train fit: ' + ', '.join(name for _, name, _ in LLM_MEMBERS), flush=True)
    print(f'data={data_dir} gpus={n_gpu} batch={bs} out={out_path} weights={WEIGHTS} centred head: a={CENTER_A} l2={CENTER_L2}', flush=True)
    skip_svm = os.environ.get('NTL_SKIP_SVM') == '1'
    inputs = preflight(data_dir, 18, skip_svm)  # every path and file checked before the slow parts

    train, test = pd.read_csv(f'{data_dir}/train.csv'), pd.read_csv(f'{data_dir}/test.csv')
    labels = sorted(train.model.unique()); assert len(labels) == 18

    center = os.environ.get('NTL_CENTER', '1') == '1'
    probs, feats = {}, None
    if not skip_svm: probs['svm'] = predict_svm(train, test, labels, inputs['pool'])
    for kind, base_dir, adapter_dir in inputs['llm']:
        if kind == 'qwen8b' and center:  # one pass over the test texts then the train.csv texts, for the head's features
            P, feats = predict_member(kind, base_dir, adapter_dir, list(test.text) + list(train.text), len(labels), bs, max_memory, want_feats=True)
            probs[kind] = P[:len(test)]
            y = train.model.map({l: i for i, l in enumerate(labels)}).values
            print(f'{kind}: accuracy on train.csv (seen in training) {(P[len(test):].argmax(1) == y).mean():.3f}', flush=True)
        else: probs[kind], _ = predict_member(kind, base_dir, adapter_dir, list(test.text), len(labels), bs, max_memory)
    for k, P in probs.items(): np.save(out_path.replace('.parquet', f'_probs_{k}.npy'), P.astype(np.float32))

    center = center and feats is not None  # the head needs the Qwen3-8B pass (absent under NTL_ONLY without qwen8b)
    score = sum(WEIGHTS[k] * np.log(np.clip(P, 1e-9, 1)) for k, P in probs.items())
    if center:
        plain = score.argmax(1)
        partner, best, second = find_pairs(list(test.text)); paired = partner >= 0
        q = lambda v: ' '.join(f'{x:.2f}' for x in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])) if len(v) else '-'
        print(f'pairs: {paired.mean():.3f} of {len(test)} test texts paired; similarity quantiles 10/25/50/75/90%: pairs {q(best[paired])}, '
              f'unpaired texts to their nearest {q(best[~paired])}; pairs kept at similarity >= 0.1 / 0.15 / 0.2: '
              + ' / '.join(f'{(paired & (best >= x)).mean():.3f}' for x in (0.1, 0.15, 0.2))
              + f'; with a 0.02 margin over the second neighbour on both sides: {(paired & (best - second >= 0.02) & ((best - second)[partner] >= 0.02)).mean():.3f}', flush=True)
        C = centred_head(feats[len(test):], y, train.prompt_id.values, feats[:len(test)], partner, len(labels), 'cuda:0' if n_gpu else 'cpu')
        np.save(out_path.replace('.parquet', '_center.npy'), C); np.save(out_path.replace('.parquet', '_partner.npy'), partner)
        score = score + CENTER_A * C; del feats
        print(f'centred head: changes the prediction of {(score.argmax(1) != plain).mean():.3f} of test rows ({(score.argmax(1) != plain)[paired].mean() if paired.any() else 0:.3f} of the paired ones); '
              f'alone it agrees with the plain blend on {(C.argmax(1) == plain)[paired].mean() if paired.any() else 0:.3f} of the paired rows', flush=True)
    pred = score.argmax(1)
    if os.environ.get('NTL_SAVE_SCORES'):  # the final scores (blend + head), for a later stage: ids as text, class order, N x 18
        ids = np.array(pd.read_csv(f'{data_dir}/test.csv', usecols=['id'], dtype={'id': str}).id.tolist(), dtype=str)  # a plain unicode array: loads without pickle
        assert len(ids) == len(score) and np.isfinite(score).all() and ids.dtype.kind == 'U'
        np.savez(os.environ['NTL_SAVE_SCORES'], ids=ids, labels=np.array(labels, dtype=str), logits=score.astype(np.float64))
        print(f'final scores saved to {os.environ["NTL_SAVE_SCORES"]}', flush=True)
    for k, P in probs.items(): print(f'{k}: agrees with the blend on {(P.argmax(1) == pred).mean():.3f} of test rows', flush=True)
    print(f'done in {(time.time() - T) / 60:.1f} min; predictions per class {np.bincount(pred, minlength=len(labels)).tolist()}', flush=True)
    sub = pd.DataFrame({'id': test.id.astype(str), 'model': [labels[i] for i in pred]})
    sub.to_parquet(out_path, index=False)
    print(sub.head(10).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
'''

# ---------------------------------------------------------------- the stage's files, unchanged from the 0.716 notebook
STAGE_FILES = {
'segio.py': r'''"""Read and write the binary files of ntl-segrun (see the header of tools/ntl-segrun/ntl-segrun.cpp)."""
import struct

import numpy as np


def write_texts(path, texts):
    with open(path, 'wb') as f:
        f.write(b'NTLT')
        f.write(struct.pack('<I', len(texts)))
        for t in texts:
            b = t.encode('utf-8')
            f.write(struct.pack('<I', len(b)))
            f.write(b)


def write_tokens(path, seqs):
    """seqs: list of (ids, n_prefix)."""
    with open(path, 'wb') as f:
        f.write(b'NTLK')
        f.write(struct.pack('<I', len(seqs)))
        for ids, n_prefix in seqs:
            ids = np.asarray(ids, dtype='<i4')
            f.write(struct.pack('<II', len(ids), n_prefix))
            f.write(ids.tobytes())


def read_tokens(path):
    out = []
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLK'
        (n,) = struct.unpack('<I', f.read(4))
        for _ in range(n):
            nt, npre = struct.unpack('<II', f.read(8))
            ids = np.frombuffer(f.read(4 * nt), dtype='<i4')
            out.append((ids, npre))
    return out


def read_scores(path):
    """List of float32 arrays [n_scored, 4]: logprob, entropy, E[logp^2], rank."""
    out = []
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLP'
        n, nf = struct.unpack('<II', f.read(8))
        for _ in range(n):
            (ns,) = struct.unpack('<I', f.read(4))
            out.append(np.frombuffer(f.read(4 * ns * nf), dtype='<f4').reshape(ns, nf))
    return out


def read_state(path):
    with open(path, 'rb') as f:
        assert f.read(4) == b'NTLS'
        dt, w, nt, nr = struct.unpack('<IIIQ', f.read(20))
        dtype = {0: '<f4', 1: '<f2'}.get(dt)
        if dtype is None:  # bf16
            raw = np.frombuffer(f.read(2 * w * nr), dtype='<u2').astype('<u4') << 16
            return raw.view('<f4').reshape(nr, w)
        return np.frombuffer(f.read(np.dtype(dtype).itemsize * w * nr), dtype=dtype).reshape(nr, w).astype('f4')
''',
'features.py': r'''"""Per-text likelihood features from the per-token scores of ntl-segrun.

Per scored token: lp = log-prob of the true token, H = entropy of the next-token distribution,
m2 = E_p[logp^2] (so Var_p[logp] = m2 - H^2), rank = how many tokens beat the true one (0 = top-1).
"""
import numpy as np
import pandas as pd


def one(s, n_chars):
    lp, h, m2, rank = s[:, 0].astype(np.float64), s[:, 1].astype(np.float64), s[:, 2].astype(np.float64), s[:, 3]
    n = len(lp)
    var = np.maximum(m2 - h * h, 1e-9)
    half = max(n // 2, 1)
    q = np.quantile(lp, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]) if n else np.zeros(6)
    return {
        'n_tok': n,
        'lp_mean': lp.mean(),
        'lp_std': lp.std(),
        'lp_q05': q[0], 'lp_q10': q[1], 'lp_q25': q[2], 'lp_q50': q[3], 'lp_q75': q[4], 'lp_q90': q[5],
        'lp_min': lp.min(),
        'ent_mean': h.mean(),
        'ent_std': h.std(),
        # Fast-DetectGPT analytic curvature: how far the text's log-likelihood sits above the model's own expectation
        'fdg': (lp + h).sum() / np.sqrt(var.sum()),
        'surprise_mean': (-lp - h).mean(),          # observed surprisal minus expected surprisal
        'z_mean': ((lp + h) / np.sqrt(var)).mean(),
        'logrank_mean': np.log1p(rank).mean(),
        'top1': (rank == 0).mean(),
        'top5': (rank < 5).mean(),
        'top20': (rank < 20).mean(),
        'rank_ge100': (rank >= 100).mean(),
        'lp_mean_first': lp[:half].mean(),
        'lp_mean_second': lp[half:].mean() if n > half else lp.mean(),
        'bpc': -lp.sum() / max(n_chars, 1) / np.log(2),
        'tok_per_char': n / max(n_chars, 1),
    }


def text_features(scores, texts):
    return pd.DataFrame([one(s, len(t)) for s, t in zip(scores, texts)])
''',
'run_pipeline.py': r'''"""Score texts under a big GLM model that ships as layer-segment GGUFs, with ntl-segrun.

S14 copy (docs/12 §2.15): run_pipeline_s13.py (frozen, the S13 payload) + --shrink-min. Without --shrink-min
it does exactly what run_pipeline_s13.py does.
S13 (docs/12 §2.12): run_pipeline_s12.py + the per-text user-turn prefix of src/segrun/run_pipeline.py
(--prefix with '{user}' and --user-template, functions copied verbatim).

--shrink-min N (S14): the input CSV is in priority order (the caller ranks it). When the projection of the rest
does not fit the budget, instead of stopping, the call keeps only the first m texts (the largest m >= N whose rest
fits, with a 10 % margin) for the remaining segments: the token file is rewritten with those m, and ntl-segrun
reads the first m texts of the state file (it holds the texts in order and may hold more than requested), so the
kept texts get exactly the scores they would have had. It may shrink again after a later segment. Only with one
chunk and without --pack (otherwise it stops as before). If not even N fit, exit code 3 as before.
Segment time model for the projection: t = unit * (phi + (1 - phi) * rows / rows0), phi = --shrink-fixed (share
that does not scale with the rows: loading the weights), unit fitted on the segments done.

Every text goes through segment k before segment k+1 is loaded, so each weight is read once per chunk.
The residual state between segments lives in one file on local disk, rewritten in place.
If the disk cannot hold the state of all texts, the texts are split into chunks (each chunk reads the
model again).

    python run_pipeline.py --bin BIN_DIR --segs 'GLOB' --csv train.csv --out OUT_DIR --tag flash
        [--work /tmp/ntl] [--prefix STR] [--max-text-tokens 320] [--seq-batch 8] [--state-dtype auto]
        [--limit N] [--deadline-s S] [--pack] [--ubatch-div P] [--budget-s S] [--prefetch [--prefetch-after F]]

--pack sorts the texts by token count (longest first) and packs them into padded decodes (see ntl-segrun.cpp);
the scores are put back in the input order. --budget-s is a hard limit for the whole call: every ntl-segrun call
gets the time left as its timeout, and after each segment the time of the rest is projected from the segments
done so far; if it does not fit, the call stops with exit code 3 (BudgetExceeded) and writes nothing.
--prefetch: once ntl-segrun has loaded segment k ("context ready"), a background thread reads segment k+1 once
(to /dev/null), so its pages are in the page cache when it is mapped; during the last segment it reads
--prefetch-after (e.g. the first segment of the next model). The same bytes, only earlier: scores are unchanged.

Writes OUT_DIR/{tag}_scores.npz (per-token logprob/entropy/m2/rank, offsets, ids), {tag}_features.csv
and {tag}_timing.json.
"""
import argparse
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features  # noqa: E402
import segio  # noqa: E402

CHAT_PREFIX = '[gMASK]<sop><|user|><|assistant|><think></think>'


def seg_index(path):
    m = re.search(r'seg(\d+)-of-(\d+)', os.path.basename(path))
    assert m, path
    return int(m.group(1)), int(m.group(2))


def gguf_kv_u32(path, key):
    """Read one uint32 metadata value from a GGUF header without the gguf package."""
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        _ver, _nt, nkv = struct.unpack('<IQQ', f.read(20))

        def rstr():
            (n,) = struct.unpack('<Q', f.read(8))
            return f.read(n).decode('utf-8', 'replace')

        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 8:
                rstr()
            elif t == 9:
                it, n = struct.unpack('<IQ', f.read(12))
                if it in sizes:
                    f.seek(sizes[it] * n, 1)
                else:
                    for _ in range(n):
                        skip(it)
            else:
                f.seek(sizes[t], 1)

        for _ in range(nkv):
            k = rstr()
            (t,) = struct.unpack('<I', f.read(4))
            if k == key:
                assert t == 4, (key, t)
                return struct.unpack('<I', f.read(4))[0]
            skip(t)
    return None


class BudgetExceeded(RuntimeError):
    """The time budget (--budget-s) is not enough: stop and let the caller fall back."""


class EarlyFailure(RuntimeError):
    """ntl-segrun failed before writing any output (model load or context reservation, e.g. out of GPU memory)."""


_PREFETCHED = {}


def prefetch(path):
    """Read a file once in a daemon thread (page cache warm-up for the next mmap); each file at most once."""
    path = os.path.realpath(path)
    if path in _PREFETCHED:
        return
    info = _PREFETCHED[path] = {'s': None}

    def read():
        t0 = time.time()
        with open(path, 'rb', buffering=0) as f:
            try:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except (AttributeError, OSError):
                pass
            buf = bytearray(16 << 20)
            while f.readinto(buf):
                pass
        info['s'] = time.time() - t0
    threading.Thread(target=read, daemon=True).start()


def run(cmd, log, timeout=None, on_ready=None):
    """Run one ntl-segrun call; on_ready() is called when it prints "context ready" (the model is loaded)."""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    expired = threading.Event()

    def kill():
        expired.set()
        p.kill()
    timer = threading.Timer(timeout, kill) if timeout is not None else None
    if timer is not None:
        timer.daemon = True
        timer.start()
    lines = []
    for line in p.stdout:
        lines.append(line)
        if on_ready is not None and 'context ready' in line:
            on_ready()
            on_ready = None
    p.wait()
    if timer is not None:
        timer.cancel()
    out = ''.join(lines)
    if expired.is_set():
        with open(log, 'a') as lf:
            lf.write('$ ' + ' '.join(cmd) + '\n' + out + '\n[killed: timeout]\n')
        raise BudgetExceeded(f'timeout after {timeout:.0f} s: {" ".join(cmd)}')
    with open(log, 'a') as lf:
        lf.write('$ ' + ' '.join(cmd) + '\n' + out)
    dt = time.time() - t0
    if p.returncode != 0:
        print('\n'.join(out.splitlines()[-40:]), flush=True)
        err = EarlyFailure if 'context ready' not in out else RuntimeError
        raise err(f'failed ({p.returncode}): {" ".join(cmd)}')
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--segs', required=True, help='glob of the segment files')
    ap.add_argument('--csv', required=True)
    ap.add_argument('--text-col', default='text')
    ap.add_argument('--id-col', default='id')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--work', default='/tmp/ntl')
    ap.add_argument('--prefix', default=CHAT_PREFIX)
    ap.add_argument('--max-text-tokens', type=int, default=320)
    ap.add_argument('--seq-batch', type=int, default=8)
    ap.add_argument('--state-dtype', default='auto', help='auto | f32 | f16 | bf16')
    ap.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument('--limit', type=int, default=-1)
    ap.add_argument('--disk-frac', type=float, default=0.8, help='share of the free work disk the state may use')
    ap.add_argument('--deadline-s', type=float, default=0, help='stop before starting a chunk after this many seconds')
    ap.add_argument('--pack', action='store_true', help='sort by length and pack padded decodes (ntl-segrun --pack)')
    ap.add_argument('--ubatch-div', type=int, default=1, help='n_ubatch = n_batch / P (pipeline parallel on 2 GPUs)')
    ap.add_argument('--budget-s', type=float, default=0, help='hard time limit of the whole call (0 = none)')
    ap.add_argument('--prefetch', action='store_true', help='read the next segment while the current one computes')
    ap.add_argument('--prefetch-after', default='', help='with --prefetch: file to read during the last segment')
    ap.add_argument('--shrink-min', type=int, default=0,
                    help='S14: on a budget overrun keep the first m >= N texts instead of stopping (0 = stop, as S13)')
    ap.add_argument('--shrink-fixed', type=float, default=0.5,
                    help='share of a segment time that does not scale with the rows (projection when shrinking)')
    ap.add_argument('--user-template', default='Write a single paragraph of about {n_words} words, with no title or headings.',
                    help="with '{user}' in --prefix: the user turn of each text ({n_words} = its word count)")
    a = ap.parse_args()
    try:
        main_run(a)
    except BudgetExceeded as e:
        print(f'[{a.tag}] BUDGET EXCEEDED: {e}', flush=True)
        sys.exit(3)


def user_prefix_tokens(a, segrun, tok_model, texts, tx, tk, log):
    """A prefix with a user turn that depends on the text: --prefix holds '{user}', replaced for each text by
    --user-template formatted with n_words (the text's word count), e.g. prvsiyan's GLM prefix
    '[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>'.
    ntl-segrun tokenize takes one prefix for all texts, so the tokens are put together from two calls (exact: the
    special tokens split the string before BPE, so each plain-text piece is tokenized on its own):
      full = tokenize(texts, prefix with an empty user turn) = H + T + text   (H = up to '{user}', T = the rest)
      user = tokenize(user turns, prefix H)                    = H + U_i
    and each text gets H + U_i + T + text, with n_prefix = len(H + U_i + T). Checked on the first 3 texts
    against a tokenization with their whole prefix; if that check fails (a tokenizer where the pieces are not
    independent), the exact fallback tokenizes each group of texts that share the user turn with its whole prefix."""
    users = [a.user_template.format(n_words=len(t.split())) for t in texts]
    try:
        return _user_prefix_pieces(a, segrun, tok_model, texts, users, tx, tk, log)
    except AssertionError as e:
        # exact fallback: one tokenize call per distinct user turn (texts with the same word count share it)
        print(f'[{a.tag}] user-turn prefix: piecewise tokens rejected ({e}); tokenizing by groups', flush=True)
    groups = {}
    for i, u in enumerate(users):
        groups.setdefault(u, []).append(i)
    seqs = [None] * len(texts)
    for j, (u, idx) in enumerate(groups.items()):
        gx, gk = tk + f'.g{j}.bin', tk + f'.g{j}_tok.bin'
        segio.write_texts(gx, [texts[i] for i in idx])
        run([segrun, 'tokenize', '--model', tok_model, '--texts', gx, '--out', gk, '--prefix', a.prefix.replace('{user}', u),
             '--max-text-tokens', str(a.max_text_tokens)], log)
        for i, sq in zip(idx, segio.read_tokens(gk)):
            seqs[i] = sq
        os.remove(gx); os.remove(gk)
    print(f'[{a.tag}] user-turn prefix: {len(groups)} groups, prefix {min(s[1] for s in seqs)}-{max(s[1] for s in seqs)} '
          f'tokens; e.g. {users[0]!r}', flush=True)
    return seqs


def _user_prefix_pieces(a, segrun, tok_model, texts, users, tx, tk, log):
    head = a.prefix.split('{user}')[0]
    run([segrun, 'tokenize', '--model', tok_model, '--texts', tx, '--out', tk, '--prefix', a.prefix.replace('{user}', ''),
         '--max-text-tokens', str(a.max_text_tokens)], log)
    full = segio.read_tokens(tk)
    ux, uk = tk + '.user_texts.bin', tk + '.user_tok.bin'
    segio.write_texts(ux, users)
    run([segrun, 'tokenize', '--model', tok_model, '--texts', ux, '--out', uk, '--prefix', head,
         '--max-text-tokens', '100000'], log)
    user = segio.read_tokens(uk)
    n_h = user[0][1]
    seqs = []
    for (f_ids, f_pre), (u_ids, u_pre) in zip(full, user):
        assert u_pre == n_h and f_pre >= n_h and list(f_ids[:n_h]) == list(u_ids[:n_h]), 'prefix head differs'
        seqs.append((np.concatenate([u_ids, f_ids[n_h:]]).astype('<i4'), len(u_ids) + f_pre - n_h))
    for i in range(min(3, len(texts))):
        one_x, one_k = tk + f'.check{i}.bin', tk + f'.check{i}_tok.bin'
        segio.write_texts(one_x, [texts[i]])
        run([segrun, 'tokenize', '--model', tok_model, '--texts', one_x, '--out', one_k,
             '--prefix', a.prefix.replace('{user}', users[i]), '--max-text-tokens', str(a.max_text_tokens)], log)
        ids, pre = segio.read_tokens(one_k)[0]
        assert pre == seqs[i][1] and list(ids) == list(seqs[i][0]), f'user-prefix tokens differ for text {i}'
    print(f'[{a.tag}] user-turn prefix: head {n_h} tokens, prefix {min(s[1] for s in seqs)}-{max(s[1] for s in seqs)} '
          f'tokens (pieces checked on {min(3, len(texts))} texts); e.g. {users[0]!r}', flush=True)
    return seqs


def project_rest(a, seg_t, seg_rows, rows0, rows_kept, rest):
    """Projected time of the `rest` segments (the last counted double, as in the S13 projection) if only the first
    m texts are kept, for every m (array, increasing). Per-segment time t = unit * (phi + (1 - phi) * rows / rows0),
    unit = mean over the segments done (each normalised by the rows it ran with)."""
    phi = a.shrink_fixed
    unit = float(np.mean([t / (phi + (1 - phi) * r / rows0) for t, r in zip(seg_t, seg_rows)]))
    return unit * (phi + (1 - phi) * np.cumsum(rows_kept) / rows0) * (rest + (1 if rest > 0 else 0))


def main_run(a):

    t_start = time.time()

    def left():
        return None if not a.budget_s else a.budget_s - (time.time() - t_start)

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    log = os.path.join(a.out, f'{a.tag}_run.log')
    segrun = os.path.join(a.bin, 'ntl-segrun')

    segs = sorted(glob.glob(a.segs), key=lambda p: seg_index(p)[0])
    assert segs, a.segs
    n_seg = seg_index(segs[0])[1]
    assert [seg_index(p)[0] for p in segs] == list(range(n_seg)), segs
    ranges = [(gguf_kv_u32(p, 'ntl.layer_start'), gguf_kv_u32(p, 'ntl.layer_end')) for p in segs]
    print(f'[{a.tag}] {n_seg} segments, layers {ranges}', flush=True)
    for (s0, e0), (s1, _e1) in zip(ranges, ranges[1:]):
        assert e0 == s1, ranges

    df = pd.read_csv(a.csv)
    if a.limit > 0:
        df = df.iloc[:a.limit]
    texts = df[a.text_col].astype(str).tolist()
    tx = os.path.join(a.work, f'{a.tag}_texts.bin')
    tk = os.path.join(a.work, f'{a.tag}_tok.bin')
    segio.write_texts(tx, texts)
    if '{user}' in a.prefix:
        seqs = user_prefix_tokens(a, segrun, segs[0], texts, tx, tk, log)
    else:
        run([segrun, 'tokenize', '--model', segs[0], '--texts', tx, '--out', tk, '--prefix', a.prefix,
             '--max-text-tokens', str(a.max_text_tokens)], log)
        seqs = segio.read_tokens(tk)
    n_rows = np.array([len(ids) for ids, _ in seqs])
    # processing order: longest first when packing (similar lengths share a decode, little padding)
    order = np.argsort(-n_rows, kind='stable') if a.pack else np.arange(len(seqs))
    print(f'[{a.tag}] {len(seqs)} texts, {n_rows.sum()} rows, max {n_rows.max()}, prefix {seqs[0][1]}', flush=True)

    # state width: glm5-next hc*n_embd, glm-dsa n_embd (read from the first segment's metadata)
    n_embd = gguf_kv_u32(segs[0], 'glm5-next.embedding_length')
    if n_embd is not None:
        width = gguf_kv_u32(segs[0], 'glm5-next.hyper_connection.count') * n_embd
    else:
        width = gguf_kv_u32(segs[0], 'glm-dsa.embedding_length')
    free = shutil.disk_usage(a.work).free
    if a.state_dtype == 'auto':
        # exact f32 if the whole state fits in one chunk, else bf16 (half the disk, no overflow risk)
        a.state_dtype = 'f32' if n_rows.sum() * width * 4 <= free * a.disk_frac else 'bf16'
        print(f'[{a.tag}] state dtype auto -> {a.state_dtype}', flush=True)
    el = 2 if a.state_dtype in ('f16', 'bf16') else 4
    max_rows = int(free * a.disk_frac / (width * el))
    chunks, cur, cur_rows = [], [], 0
    for i in order:
        r = n_rows[i]
        if cur and cur_rows + r > max_rows:
            chunks.append(cur)
            cur, cur_rows = [], 0
        cur.append(i)
        cur_rows += r
    chunks.append(cur)
    print(f'[{a.tag}] state width {width}, {el} B/value, {free/2**30:.1f} GiB free on {a.work} -> '
          f'{len(chunks)} chunk(s)', flush=True)

    multi_gpu = False
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
        multi_gpu = out.count('GPU ') > 1
    except FileNotFoundError:
        pass

    timing = {'tag': a.tag, 'n_texts': len(seqs), 'n_rows': int(n_rows.sum()), 'chunks': [], 'segments': segs,
              'ranges': ranges, 'seq_batch': a.seq_batch, 'state_dtype': a.state_dtype, 'prefix': a.prefix,
              'pack': a.pack, 'ubatch_div': a.ubatch_div, 'budget_s': a.budget_s}
    all_scores = [None] * len(seqs)
    st = os.path.join(a.work, f'{a.tag}_state.bin')
    done = 0
    can_shrink = a.shrink_min > 0 and len(chunks) == 1 and not a.pack
    if can_shrink:
        timing['shrinks'] = []
    for ci, idx in enumerate(chunks):
        if a.deadline_s and time.time() - t_start > a.deadline_s:
            print(f'[{a.tag}] deadline reached before chunk {ci}, stopping', flush=True)
            break
        ctk = os.path.join(a.work, f'{a.tag}_tok_c{ci}.bin')
        segio.write_tokens(ctk, [seqs[i] for i in idx])
        sc = os.path.join(a.work, f'{a.tag}_scores_c{ci}.bin')
        seg_t = []
        rows0 = int(n_rows[idx].sum())
        seg_rows = []   # rows of the chunk when each segment ran (they drop after a shrink)
        for k, p in enumerate(segs):
            while True:
                cmd = [segrun, 'run', '--model', p, '--tokens', ctk, '--threads', str(a.threads),
                       '--seq-batch', str(a.seq_batch), '--state-dtype', a.state_dtype]
                if multi_gpu:
                    cmd.append('--split-mid')
                if a.pack:
                    cmd.append('--pack')
                if a.ubatch_div > 1:
                    cmd += ['--ubatch-div', str(a.ubatch_div)]
                if k > 0:
                    cmd += ['--state-in', st]
                cmd += ['--out', sc if k == n_seg - 1 else st]
                if left() is not None and left() <= 0:
                    raise BudgetExceeded('no time left')
                nxt = (segs[k + 1] if k + 1 < n_seg else segs[0] if ci + 1 < len(chunks) else a.prefetch_after)
                ready = (lambda f=nxt: prefetch(f)) if a.prefetch and nxt else None
                try:
                    dt = run(cmd, log, timeout=left(), on_ready=ready)
                    break
                except EarlyFailure:
                    # nothing written yet (the input state is intact): retry with half the texts per decode
                    if a.seq_batch == 1:
                        raise
                    a.seq_batch //= 2
                    timing['seq_batch_reduced_to'] = a.seq_batch
                    print(f'[{a.tag}] segment {k+1} failed before writing: retrying with seq-batch {a.seq_batch}', flush=True)
            seg_t.append(dt)
            seg_rows.append(int(n_rows[idx].sum()))
            print(f'[{a.tag}] chunk {ci+1}/{len(chunks)} segment {k+1}/{n_seg} {os.path.basename(p)}: {dt:.0f} s '
                  f'(total {time.time()-t_start:.0f} s)', flush=True)
            if a.budget_s:
                # projection: the remaining segments of this chunk at the mean so far (the last one, with the
                # softmax over the vocabulary, counts double), plus the other chunks at this chunk's pace
                rest = n_seg - k - 1
                per = float(np.mean(seg_t))
                proj = per * (rest + (1 if rest > 0 else 0)) + per * n_seg * 1.15 * (len(chunks) - ci - 1)
                if can_shrink:   # one chunk: the same projection, aware of the rows left after a shrink
                    proj_m_all = project_rest(a, seg_t, seg_rows, rows0, n_rows[idx], rest)
                    proj = float(proj_m_all[-1])
                if proj > left():
                    if not can_shrink:
                        raise BudgetExceeded(f'projected {proj:.0f} s for the rest, {left():.0f} s left')
                    m = int((proj_m_all <= 0.9 * left()).sum())   # increasing in m: the count is the largest prefix
                    proj_m = float(proj_m_all[m - 1]) if m else float('inf')
                    if m < a.shrink_min:
                        raise BudgetExceeded(f'projected {proj:.0f} s for the rest, {left():.0f} s left; '
                                             f'not even {a.shrink_min} texts fit')
                    timing['shrinks'].append({'after_segment': k + 1, 'from': len(idx), 'to': m,
                                              'left_s': round(left()), 'proj_all_s': round(proj),
                                              'proj_kept_s': round(proj_m)})
                    print(f'[{a.tag}] SHRINK after segment {k+1}/{n_seg}: {len(idx)} -> {m} texts '
                          f'(rest projected {proj:.0f} s with all, {proj_m:.0f} s with {m}; {left():.0f} s left)',
                          flush=True)
                    idx = idx[:m]
                    segio.write_tokens(ctk, [seqs[i] for i in idx])
        for i, s in zip(idx, segio.read_scores(sc)):
            all_scores[i] = s
        done += len(idx)
        timing['chunks'].append({'n_texts': len(idx), 'seg_seconds': seg_t})
        for f in (ctk, sc, st):
            if os.path.exists(f):
                os.remove(f)

    ok = [i for i, s in enumerate(all_scores) if s is not None]
    off = np.zeros(len(ok) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(all_scores[i]) for i in ok])
    np.savez_compressed(os.path.join(a.out, f'{a.tag}_scores.npz'),
                        ids=df[a.id_col].astype(str).values[ok],
                        scores=np.concatenate([all_scores[i] for i in ok]).astype(np.float32),
                        offsets=off,
                        n_prefix=np.array([seqs[i][1] for i in ok]),
                        tokens=np.concatenate([seqs[i][0][seqs[i][1]:] for i in ok]).astype(np.int32))
    feats = features.text_features([all_scores[i] for i in ok], [texts[i] for i in ok])
    feats.insert(0, a.id_col, df[a.id_col].astype(str).values[ok])
    feats.to_csv(os.path.join(a.out, f'{a.tag}_features.csv'), index=False)
    timing['total_s'] = time.time() - t_start
    if a.prefetch:
        timing['prefetch_s'] = {os.path.basename(k): v['s'] for k, v in _PREFETCHED.items()}
    timing['n_done'] = len(ok)
    with open(os.path.join(a.out, f'{a.tag}_timing.json'), 'w') as f:
        json.dump(timing, f, indent=1)
    print(f'[{a.tag}] done: {len(ok)}/{len(seqs)} texts in {timing["total_s"]:.0f} s', flush=True)


if __name__ == '__main__':
    main()
''',
'v1_stage.py': r'''"""V1 stage of the submission notebook (docs/12_v1_verosimilitud_glm.md, fase 2.3).

Runs after S10's ensemble.py has written the submission and its final log-probabilities (final-logits.npz).
1. Partial coverage (doc 12, 2.5b): the whole test does not fit after S10 (~6.7 h on 4,000 texts), and nearly all
   the gain of the member is telling glm-5.3 from glm-5.3-flash. So the test texts are ranked by the S10
   probability of those two classes (--select-classes) and the top ones are scored: as many as the time left
   allows, at most --max-cover of the test (train OOF: 15 % of the texts give +0.030, 20 % +0.0315, all +0.029).
   If fewer than --min-texts fit, stops (the S10 submission is kept as it is).
2. Scores those texts with run_pipeline.py (ntl-segrun), each model with a hard time budget; if a budget is not
   enough (exit code 3), stops the same way. With --prefetch the pipeline reads the next segment while the current
   one computes (and the first GLM-5.3 segment during the last Flash one). If Flash took longer than estimated,
   GLM-5.3 scores only the top of the ranking that still fits (at least --min-texts) instead of giving up, and the
   blend uses those texts.
3. Likelihood member: logistic regression exported by src/fork_v1/export_ll_model.py (plain numpy here).
   The model JSON may carry the GLM prefix its features were computed with ('prefix', 'user_template': S13's
   per-text user turn, docs/12 §2.12) and its prefix length in rows ('prefix_rows'); without them it is S12's
   prefix and 13 rows, exactly as before.
3b. S14 (docs/12 §2.15), --priority-order --shrink (both off by default: S12/S13 unchanged): the texts go to the
   pipeline in priority order (highest S10 mass first) and the pipeline gets --shrink-min (= --min-texts): if a
   model runs slower than planned it keeps the top of the ranking for the remaining segments instead of giving up
   (run_pipeline_s14.py). GLM-5.3 then plans on the texts Flash finished, and the blend uses the texts both did.
4. Blend: the S10 final log-probs z are rescaled to the entropy of the bank base the weight was chosen against
   (temperature T', bisection, over the whole test), and on the scored texts argmax(z + (W / T') * logp_member)
   replaces the S10 prediction; the other texts keep it.

Exit code 0 both when the blend is applied and when it falls back to S10 for lack of time (the report says
which); anything else is a bug and the notebook raises, so a broken V1 shows up as a failed submission and not as
an S10 score. That includes the sanity guard: on train OOF the blend changes ~37% of the scored texts (~11% of
the test at 30% coverage); if it changes more than --max-changed (25%) of the whole test, the features are probably
unlike train and nothing is submitted.

    python v1_stage.py --test-csv T --final-logits F --out submission.parquet --report report.json \\
        --bin BIN --pipeline run_pipeline.py --flash-segs 'G1' --glm53-segs 'G2' --model ll_model.json \\
        --work W --outdir O --deadline-mono D [--seq-batch 8] [--pack --ubatch-div 2: NOT exact on GPU, see doc 12] \\
        [--fixed-s-flash A --row-s-flash B --fixed-s-glm53 C --row-s-glm53 D]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

PREFIX = '[gMASK]<sop><|system|>Reasoning Effort: Max<|user|><|assistant|><think></think>'


def entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def match_temperature(z, h_ref):
    """T' with mean entropy of log_softmax(T' z) equal to h_ref (entropy decreases with T')."""
    lo, hi = 1e-3, 1e3
    if entropy(log_softmax(z * hi, 1)) > h_ref or entropy(log_softmax(z * lo, 1)) < h_ref:
        raise ValueError('entropy_ref out of reach')
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if entropy(log_softmax(z * mid, 1)) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def member_logp(model, feats, ids):
    """feats: {'flash': DataFrame, 'glm53': DataFrame} indexed by id -> (n, 18) log-probs, model['classes'] order."""
    blocks = [feats[t].add_prefix(f'{t}:') for t in ('flash', 'glm53')]
    F = pd.concat(blocks, axis=1).reindex(ids)
    for c in model['diff_features']:
        F[f'd:{c}'] = F[f'flash:{c}'] - F[f'glm53:{c}']
    X = F[model['features']].to_numpy(np.float64)
    assert np.isfinite(X).all(), 'non-finite likelihood features'
    z = ((X - np.asarray(model['mean'])) / np.asarray(model['scale'])) @ np.asarray(model['coef']).T + np.asarray(model['intercept'])
    return log_softmax(z, 1)


def main():
    ap = argparse.ArgumentParser()
    for k in ('--test-csv', '--final-logits', '--out', '--report', '--bin', '--pipeline', '--flash-segs', '--glm53-segs',
              '--model', '--work', '--outdir'):
        ap.add_argument(k, required=True)
    ap.add_argument('--deadline-mono', type=float, required=True, help='time.monotonic() by which all must be done')
    ap.add_argument('--pack', action='store_true')
    ap.add_argument('--ubatch-div', type=int, default=1)
    ap.add_argument('--seq-batch', type=int, default=8)
    ap.add_argument('--max-text-tokens', type=int, default=0,
                    help='0 = the cut the member was trained with (model max_text_tokens); any other value must match it')
    ap.add_argument('--fixed-s-flash', type=float, default=870.0, help='time estimate: per call (loads)')
    ap.add_argument('--row-s-flash', type=float, default=0.0141, help='time estimate: per token row')
    ap.add_argument('--fixed-s-glm53', type=float, default=1140.0)
    ap.add_argument('--row-s-glm53', type=float, default=0.0231)
    ap.add_argument('--select-classes', default='glm-5.3,glm-5.3-flash',
                    help='texts are scored in decreasing order of the S10 probability of these classes')
    ap.add_argument('--max-cover', type=float, default=0.30, help='at most this fraction of the test is scored')
    ap.add_argument('--min-texts', type=int, default=50, help='fewer texts than this fit: keep S10')
    ap.add_argument('--reserve-s', type=float, default=180.0, help='kept for the blend and the writer')
    ap.add_argument('--prefetch', action='store_true', help='run_pipeline --prefetch (page-cache warm-up of segments)')
    ap.add_argument('--priority-order', action='store_true',
                    help='S14: send the texts to the pipeline in priority order (needed by --shrink)')
    ap.add_argument('--shrink', action='store_true',
                    help='S14: the pipeline keeps the top texts on a budget overrun (run_pipeline --shrink-min)')
    ap.add_argument('--max-changed', type=float, default=0.25,
                    help='sanity guard: the blend changes ~11%% of the predictions on train OOF (W=1); far more means '
                         'something is broken (e.g. features unlike train): fail instead of submitting it')
    a = ap.parse_args()
    assert a.priority_order or not a.shrink, '--shrink keeps a prefix of the input: it needs --priority-order'

    t0 = time.monotonic()
    rep = {'status': 'started', 'deadline_left_s': a.deadline_mono - t0}
    out_report = Path(a.report)

    def save(**kw):
        rep.update(kw)
        out_report.write_text(json.dumps(rep, indent=1))
        print('V1', json.dumps({k: v for k, v in kw.items() if not isinstance(v, dict)}), flush=True)

    def left():
        return a.deadline_mono - time.monotonic() - a.reserve_s

    model = json.loads(Path(a.model).read_text())
    assert model['format'] == 'ntl-v1-ll-model-1'
    a.max_text_tokens = a.max_text_tokens or model['max_text_tokens']
    assert a.max_text_tokens == model['max_text_tokens'], 'the test must be cut like the train features'
    frame = pd.read_csv(a.test_csv, dtype={'id': str})
    frame['text'] = frame.text.fillna('').astype(str)
    ids = frame.id.tolist()
    with np.load(a.final_logits, allow_pickle=False) as f:
        assert f['ids'].astype(str).tolist() == ids, 'final-logits ids differ from the test order'
        labels = f['labels'].astype(str).tolist()
        z = f['logits'].astype(np.float64)
    assert sorted(labels) == sorted(model['classes']) and z.shape == (len(ids), 18) and np.isfinite(z).all()

    zl = log_softmax(z, 1)
    sel_cls = a.select_classes.split(',')
    assert all(c in labels for c in sel_cls), sel_cls
    mass = np.exp(zl[:, [labels.index(c) for c in sel_cls]]).sum(1)
    order = np.argsort(-mass, kind='stable')

    # time estimate from the characters (tokens per character of train, cut at max-text-tokens, + prefix): the
    # largest number of top-ranked texts whose two passes fit in the time left with a 10 % margin
    tpc = model.get('tok_per_char', 0.235)
    prefix = model.get('prefix', PREFIX)
    user_template = model.get('user_template', '')
    assert ('{user}' in prefix) == bool(user_template), 'prefix and user_template go together'
    rows_i = np.minimum(frame.text.str.len().to_numpy() * tpc * 1.05, a.max_text_tokens) + model.get('prefix_rows', 13)
    cum = np.cumsum(rows_i[order])
    est = lambda r: (a.fixed_s_flash + a.row_s_flash * r, a.fixed_s_glm53 + a.row_s_glm53 * r)
    fits = 1.1 * (a.fixed_s_flash + a.fixed_s_glm53 + (a.row_s_flash + a.row_s_glm53) * cum) <= left()
    n_sel = int(min(fits.sum(), int(a.max_cover * len(ids))))   # fits is monotone: its count is the largest prefix
    rows = int(cum[n_sel - 1]) if n_sel else 0
    est_f, est_g = est(rows)
    save(status='estimated', n_texts=len(ids), n_selected=n_sel, cover=n_sel / len(ids),
         mass_threshold=float(mass[order[n_sel - 1]]) if n_sel else None, est_rows=rows,
         est_rows_all=int(cum[-1]), est_flash_s=est_f, est_glm53_s=est_g, left_s=left())
    if n_sel < a.min_texts:
        save(status='fallback_s10', reason=f'only {n_sel} texts fit in the time left')
        return
    pick = (lambda n: order[:n]) if a.priority_order else (lambda n: np.sort(order[:n]))
    sel = pick(n_sel)
    sel_ids = [ids[i] for i in sel]

    Path(a.work).mkdir(parents=True, exist_ok=True)
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    times = {}
    # Flash keeps back only what GLM-5.3 needs for the minimum (it can shrink to the top texts after Flash)
    reserve_flash = 1.05 * (a.fixed_s_glm53 + a.row_s_glm53 * cum[min(a.min_texts, n_sel) - 1])
    for tag, segs, reserve in (('flash', a.flash_segs, reserve_flash), ('glm53', a.glm53_segs, 0.0)):
        if tag == 'glm53':
            # the largest top prefix (of the texts Flash scored) whose GLM-5.3 pass still fits, with a 10 % margin
            m = int(min(n_sel, (1.1 * (a.fixed_s_glm53 + a.row_s_glm53 * cum[:n_sel]) <= left()).sum()))
            if m < a.min_texts:
                save(status='fallback_s10', reason=f'after Flash only {m} texts fit for GLM-5.3', times=times)
                return
            if m < n_sel:
                save(status='glm53_shrunk', n_selected_flash=n_sel, n_selected=m, cover=m / len(ids),
                     mass_threshold=float(mass[order[m - 1]]), left_s=left())
                n_sel = m
                sel = pick(n_sel)
                sel_ids = [ids[i] for i in sel]
        budget = left() - reserve
        if budget <= 0:
            save(status='fallback_s10', reason=f'no time left for {tag}')
            return
        query = Path(a.work) / f'v1_query_{tag}.csv'
        frame.iloc[sel][['id', 'text']].to_csv(query, index=False)
        cmd = [sys.executable, a.pipeline, '--bin', a.bin, '--segs', segs, '--csv', str(query), '--out', a.outdir,
               '--tag', tag, '--work', str(Path(a.work) / 'state'), '--seq-batch', str(a.seq_batch),
               '--state-dtype', 'auto', '--max-text-tokens', str(a.max_text_tokens), '--prefix', prefix,
               '--budget-s', f'{budget:.0f}']
        if user_template:
            cmd += ['--user-template', user_template]
        if a.shrink:
            cmd += ['--shrink-min', str(a.min_texts)]
        if a.pack:
            cmd.append('--pack')
        if a.ubatch_div > 1:
            cmd += ['--ubatch-div', str(a.ubatch_div)]
        if a.prefetch:
            cmd.append('--prefetch')
            if tag == 'flash':
                cmd += ['--prefetch-after', sorted(glob.glob(a.glm53_segs))[0]]
        t = time.monotonic()
        with open(Path(a.outdir) / f'{tag}_pipeline.txt', 'w') as log:
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        times[tag] = time.monotonic() - t
        if code == 3:
            save(status='fallback_s10', reason=f'{tag} time budget exceeded', times=times)
            return
        if code != 0:
            raise RuntimeError(f'V1 {tag} pipeline failed with exit code {code}; see {tag}_pipeline.txt')
        if a.shrink:
            # the pipeline may have kept only the top of the ranking (a prefix of sel): go on with those texts
            done = set(pd.read_csv(Path(a.outdir) / f'{tag}_features.csv', dtype={'id': str}).id)
            n_done = len(done)
            assert n_done >= a.min_texts and set(sel_ids[:n_done]) == done, f'{tag}: kept texts are not the top'
            if n_done < n_sel:
                shrinks = json.loads((Path(a.outdir) / f'{tag}_timing.json').read_text()).get('shrinks', [])
                save(**{f'{tag}_shrunk': {'from': n_sel, 'to': n_done, 'shrinks': shrinks}},
                     n_selected=n_done, cover=n_done / len(ids), mass_threshold=float(mass[order[n_done - 1]]))
                n_sel = n_done
                sel = pick(n_sel)
                sel_ids = [ids[i] for i in sel]
        save(status=f'{tag}_done', times=times, left_s=left())

    feats = {t: pd.read_csv(Path(a.outdir) / f'{t}_features.csv', dtype={'id': str}).set_index('id')
             for t in ('flash', 'glm53')}
    for t, f in feats.items():
        assert set(sel_ids) <= set(f.index), f'{t}: features missing for some texts'
        feats[t] = f.loc[sel_ids]
    ll = member_logp(model, feats, sel_ids)[:, [model['classes'].index(c) for c in labels]]

    tp = match_temperature(zl, model['entropy_ref'])
    w = model['W'] / tp
    before = zl.argmax(1)
    after = before.copy()
    after[sel] = (zl[sel] + w * ll).argmax(1)
    changed = float((before != after).mean())
    changed_sel = float((before[sel] != after[sel]).mean())
    agrees = float((ll.argmax(1) == before[sel]).mean())
    if changed > a.max_changed:
        save(status='error_sanity', changed=changed, changed_selected=changed_sel, temperature=tp, weight=w,
             member_argmax_agrees_s10=agrees)
        raise RuntimeError(f'V1 blend changes {changed:.1%} of the predictions (> {a.max_changed:.0%}): not submitted')
    sub = pd.DataFrame({'id': ids, 'model': np.asarray(labels)[after]})
    assert len(sub) == len(frame) and sub.id.is_unique and sub.model.isin(labels).all()
    sub.to_parquet(a.out, index=False)
    assert pd.read_parquet(a.out).equals(sub)
    count = lambda p: {labels[i]: int(n) for i, n in zip(*np.unique(p, return_counts=True))}
    save(status='applied', n_blended=len(sel_ids), entropy_s10=entropy(zl), temperature=tp, weight=w, changed=changed,
         changed_selected=changed_sel, member_argmax_agrees_s10=agrees,
         counts_s10=count(before), counts_v1=count(after), times=times, total_s=time.monotonic() - t0)


if __name__ == '__main__':
    main()
''',
'll_model.json': r'''{"format": "ntl-v1-ll-model-1", "features": ["flash:n_tok", "flash:lp_mean", "flash:lp_std", "flash:lp_q05", "flash:lp_q10", "flash:lp_q25", "flash:lp_q50", "flash:lp_q75", "flash:lp_q90", "flash:lp_min", "flash:ent_mean", "flash:ent_std", "flash:fdg", "flash:surprise_mean", "flash:z_mean", "flash:logrank_mean", "flash:top1", "flash:top5", "flash:top20", "flash:rank_ge100", "flash:lp_mean_first", "flash:lp_mean_second", "flash:bpc", "flash:tok_per_char", "glm53:n_tok", "glm53:lp_mean", "glm53:lp_std", "glm53:lp_q05", "glm53:lp_q10", "glm53:lp_q25", "glm53:lp_q50", "glm53:lp_q75", "glm53:lp_q90", "glm53:lp_min", "glm53:ent_mean", "glm53:ent_std", "glm53:fdg", "glm53:surprise_mean", "glm53:z_mean", "glm53:logrank_mean", "glm53:top1", "glm53:top5", "glm53:top20", "glm53:rank_ge100", "glm53:lp_mean_first", "glm53:lp_mean_second", "glm53:bpc", "glm53:tok_per_char", "d:lp_mean", "d:lp_q50", "d:ent_mean", "d:top1", "d:logrank_mean", "d:fdg"], "diff_features": ["lp_mean", "lp_q50", "ent_mean", "top1", "logrank_mean", "fdg"], "mean": [121.38532789922193, -2.4214067847750345, 2.9708242229247435, -8.37470627803191, -6.497752992742015, -3.6269575551224, -1.2609461848404937, -0.2131219211420256, -0.022557114079089752, -14.860884575986915, 1.5242472168689936, 1.157532267296941, -5.616110606781716, 0.897159567906041, -0.6007550432810121, 1.1007141689514635, 0.5009461184954536, 0.7556914778002699, 0.8792418240275999, 0.04946551068693319, -2.7874880822527883, -2.058436473521663, 0.6208279553817608, 0.17556811209707204, 121.38532789922193, -2.559640746513646, 3.1822273363992934, -8.973040257254633, -6.96368487695713, -3.828130469747542, -1.2781694890415727, -0.21681062116138905, -0.02402013221518876, -15.80465929788234, 1.4178436049410876, 1.0985261009027185, -7.709170556691328, 1.1417971415725578, -0.8855147200379397, 1.1348005291737682, 0.4930347893995738, 0.7485320833126822, 0.8726657261343281, 0.05225512517858434, -2.931089703000823, -2.191379874345639, 0.6557742939159759, 0.17556811209707204, 0.1382339617386111, 0.01722330420107897, 0.10640361192790578, 0.007911329095879828, -0.03408636022230455, 2.0930599499096116], "scale": [38.592979005558206, 0.5370950098347356, 0.38933578895571574, 1.3363476613257474, 1.239445892164687, 1.0100674650911352, 0.5788212107596378, 0.18916476571326776, 0.04296740452402732, 2.79986844748819, 0.3795531465461409, 0.18291472820206756, 1.5598319221506998, 0.31164051101301093, 0.2737515497652624, 0.3115059402807469, 0.07794551662298695, 0.07853634598828993, 0.05723872220401573, 0.031484710037592956, 0.6723843661848788, 0.5246243693596165, 0.202643480090174, 0.03392095256315838, 38.592979005558206, 0.5424945137369039, 0.39265958190148226, 1.3145344267720185, 1.2361233845459405, 1.031680705138778, 0.6198588721416202, 0.19902667326016302, 0.04616072486127334, 2.9887627501534046, 0.38745721402816424, 0.18711765597200805, 2.0141039885334577, 0.31858604101220356, 0.46877517003420677, 0.31925738148176774, 0.08015447496215443, 0.07913089532692405, 0.0580701430906639, 0.03190984515344844, 0.6717364835365947, 0.5470214965668633, 0.20854083018246855, 0.03392095256315838, 0.1928592122207592, 0.2742499994576585, 0.16293770339647992, 0.04135479518074642, 0.10372575010869718, 1.8804435487816642], "coef": [[-0.042619445039709485, 0.09649123798548032, 0.06444704568918873, -0.11162741663629264, 0.006299057317202059, 0.08303921195711221, 0.23036207273173484, 0.034241682297662994, 0.09019284388648757, -0.09822750677743455, -0.10372890139839905, -0.19979835422744366, 0.4051715016881103, -0.039963775764443925, -0.17088120736700954, 0.017164932366277554, -0.00601634331446012, 0.07585936618180535, -0.12713655714421784, 0.0952664937142591, 0.07828894834902204, 0.09846712740184857, 0.04756168807671462, 0.18314873789567304, -0.042619445039709485, 0.09170625711871186, -0.053489750459904256, 0.08372956358476395, 0.07801474229654956, 0.1586751920450408, 0.23823365089662357, 0.17764695995243193, 0.05287209922066144, 0.12302227126650858, -0.12617759912391469, -0.13206417607847307, 0.08922817848095146, -0.002704827650937904, 0.036365671771272326, 0.0074845024418599415, -0.01813797877357743, 0.09486082746213707, -0.10702077605312718, 0.11851198569624131, -0.04137648508061596, 0.23559535855422206, 0.053296924760679126, 0.18314873789567304, 0.010758215947472161, -0.05226176236143278, 0.05841367539480943, 0.02381569472994247, 0.028512647459587627, 0.24052017536172515], [-0.22593927988716916, 0.0336160056095321, -0.06814182474485692, -0.0050900128967040605, -0.11558406518709573, 0.0784824334624, 0.05997170164016173, -0.05495947394005918, 0.046477187288967, -0.15978392340122294, -0.07088516924116182, -0.00062082869870713, 0.021389132078091063, 0.028397143030974417, 0.1777842898275345, -0.03335147298139145, -0.01043117197774939, 0.031028429248402857, 0.07692365641874599, -0.11406046958163137, -0.15331693895765197, 0.2610132939749341, -0.040041222709396154, 0.036259478966979584, -0.22593927988716916, 0.09419910747654599, -0.0011293002115801871, -0.015231370546588283, 0.08728059436158153, 0.17441984121671975, 0.007311633953614082, 0.08340201608209045, 0.07969605924591941, 0.033019072328732316, -0.1150239085000247, -0.05525202505297062, -0.07617065599147778, -0.02051457072671543, -0.06402448663583755, -0.06660418120489701, -0.007445306337937332, 0.152958975022003, 0.06459268754522378, -0.05023605747701982, -0.043989619852769696, 0.2372345500115407, -0.07601724396965358, 0.036259478966979584, -0.171355621341306, 0.11004817443339338, 0.1083982021161404, -0.0052300698720383785, 0.1048408377379816, 0.09932713649668597], [-0.08913595212472104, 0.07951490542873758, -0.06266072132321508, 0.11853657572027214, 0.06638863194376622, 0.2317540716428341, 0.1095999923023378, -0.11276762839778101, -0.04654390132512061, -0.09533826071157087, -0.06362018624321489, -0.06164874259762753, 0.044345254942078964, -0.05955521308979359, 0.021251209358614007, -0.022406235000429542, -0.04306821683028929, -0.06420744717749896, -0.014200001112540888, 0.04682323516615734, -0.0024414938292996007, 0.17347293929187088, 0.03982629600974825, 0.03950246434385039, -0.08913595212472104, 0.09317122063994522, -0.056029292620467484, -0.17928864660185015, -0.01902510240486053, 0.10287243717078792, 0.09087351483225768, -0.0674907937528003, -0.039077346647934344, 0.0858848200757992, -0.06605497815438101, -0.0022274102689783556, -0.07877677887612193, -0.07831918230842237, -0.01057648727353462, -0.02736389644601244, -0.05569491476822029, 0.09677548943272447, 0.1743136983923468, 0.24020107361035814, 0.021199061383595803, 0.16614281411773776, 0.04494464823646817, 0.03950246434385039, -0.04064009715602031, 0.02592541785334015, 0.008876005404377631, 0.026773732903321953, 0.016933602530627517, 0.12116065326204307], [0.15640268189566786, 0.03522145319640874, 0.09254548595216364, 0.14844480954392764, -0.05480324746317283, 0.1645659245912642, 0.10259854129697628, -0.10494568001291268, -0.12970970180907024, 0.030696360495548896, -0.09684321257708652, -0.0068103576506078674, 0.2222530812047921, 0.05724505856559331, 0.2735300426791122, -0.0018648675050355519, 0.07066171741066693, 0.2156311153422487, 0.01633940861502896, 0.08464425825165482, -0.13785069707546643, 0.238933836221284, 0.08677371012600331, 0.09907555695028664, 0.15640268189566786, 0.03585520458565384, -0.01631108196569266, -0.06924198180577165, -0.003063246688959109, -0.029207939506352924, 0.14042300633143698, -0.05924328151201008, 0.05993801634942045, 0.06341862923743642, -0.15190577149767653, 0.2867121555108815, 0.27922986118843407, 0.1236894595803958, -0.19102569972177244, -0.039382872346684784, 0.030844462432816137, 0.08885511874387146, 0.0028695069310277093, 0.09254969904501983, -0.023639007462326, 0.09280942123138801, 0.12297756734384291, 0.09907555695028664, -0.002768781535317608, -0.10084315218356617, 0.13563368393773595, 0.07340000993797446, 0.1156159910380113, -0.1147178953696573], [-0.09900612585382894, 0.04300053433783303, 0.053026938505945996, 0.030158359613811973, -0.02276513388333652, -0.021909344541023425, -0.027896919069471875, 0.21288403406372663, 0.026791907679412023, -0.24495242377084045, -0.1040379120882363, -0.08378796262331249, 0.1609945034448709, 0.05260081376076054, 0.05828472747183054, 0.04548091049190788, -0.06995586094135037, 0.10606285669562864, 0.1499024066639714, 0.007374691390972844, -0.0073858101190278965, 0.10915760712153771, 0.06991958101098511, -0.0889921600697007, -0.09900612585382894, 0.05480637023708258, -0.06814175949704791, 0.008188301338606466, 0.12892645195434665, 0.09772141790565039, 0.04723703604211661, -0.12768437952720166, -0.03744970251289428, 0.09195582224674377, -0.10706065449894783, -0.13436734011122314, 0.026137004816038666, 0.036879417928713305, 0.09693974446255298, 0.0374226667645636, -0.0897427184557494, -0.014141215158037223, 0.013132182522065031, 0.05983783667070504, -0.12619434866298682, 0.2719237229994755, 0.06842128937371, -0.0889921600697007, -0.034412578387890386, -0.16564311557509517, 0.012234774330668257, 0.0420878582522397, 0.02140366481766036, 0.10555048049403273], [0.013518424953100705, 0.012411688618621925, 0.034059700692846064, -0.0511538502355057, 0.044003266595219664, 0.10009279519061788, 0.09420857028164722, -0.1571898733283372, 0.1576919733719886, 0.18745464860945307, 0.10727775701499964, -0.33390414053459955, -0.027720076701466943, -0.15204655548829416, 0.04695587114538716, 0.16896888833245163, 0.04875095258305293, -0.21032386178371534, -0.001158151843789395, -0.03987047082473197, -0.09582144513903275, 0.1523761401060143, -0.040323199589000186, -0.1143299024347353, 0.013518424953100705, -0.03443762052936294, 0.2347697978960962, -0.07461702693625721, -0.19665503314850236, 0.08011197864131345, 0.06034584800193898, 0.0007714596188830584, 0.1326210370697382, -0.09130624213478208, 0.17714208942930487, 0.057290460549032196, -0.08182223561118115, -0.15679519446415494, 0.019245750352188937, 0.09234212965580539, -0.03626644556279359, -0.2042093329052351, -0.15546512306398058, 0.10406743666637805, 0.1564363065781927, -0.25376208349606344, -0.07234372440843691, -0.1143299024347353, 0.13143513308040303, 0.06243941464834838, -0.17133769315515018, 0.16217795441773986, 0.22322235220826891, 0.06464423281972409], [-0.0848179532280505, -0.015081942089562463, -0.0036020284185653874, -0.09419197617450413, -0.04820293171596122, 0.013977499636802442, 0.012136648733502368, -0.05809892503183913, 0.2793994687585496, 0.13807542251531052, 0.11394564149692431, 0.016745668465049685, -0.2876204602706139, -0.1127837674768424, -0.08147559048354058, 0.06842011672696509, -0.035686552154719796, -0.1536406845482861, 0.03414376095607951, 0.11443198245513475, -0.1449413813745058, 0.14370749477678793, -0.12859185430199466, -0.0817295969024456, -0.0848179532280505, -0.01826575891804877, -0.05955209551565467, 0.1464300457475225, -0.03067397861426081, -0.22089847153573966, 0.03949646629013711, 0.11988863519380338, -0.1367638711923315, -0.1138052367801353, 0.14145102589575564, -0.010006324793406695, -0.2517446450424235, -0.14092628248892097, -0.07542645403109027, 0.11896712676439511, -0.04202375730651628, -0.2798691091436587, -0.10027500092222821, 0.06561428334277235, 0.19213586259339696, -0.27873526050240677, -0.1455670062157613, -0.0817295969024456, 0.00937802320426143, -0.06365464126970338, -0.07093381954387276, 0.014189054886703726, -0.16069163694253227, 0.031056671877196917], [-0.03657374946842187, -0.05373316015976102, -0.11883514736729428, 0.07702457187482137, -0.04649502031988271, -0.13420323530835668, -0.04405017347310527, 0.16871078142135362, 0.28170601067131024, 0.08114558386202783, 0.0505776178764616, 0.2511437651463153, -0.27450372539468804, 0.031006617667352732, -0.057722244147019264, 0.06547240021777163, -0.06359914534103325, -0.19793551329113213, -0.15771247362573992, -0.016350806843056672, -0.14347167915658185, 0.06541170218265749, -0.11639170651669672, -0.225639602156652, -0.03657374946842187, -0.060222092658833715, -0.08707452948959951, -0.12597303363286472, 0.03467027844370347, -0.08342120024508128, -0.04280965806935907, 0.0941478708515588, 0.23437830624383696, 0.0017001103184162065, 0.07263951029902918, 0.14162006419112586, -0.26675255100184125, 0.014204804987571276, 0.0348532662879457, 0.07535262411480216, -0.11182011780967567, -0.07686005377743096, -0.23077510422275543, 0.10350765178536606, -0.10438683458932871, -0.0013206148438833808, -0.1137161905152647, -0.225639602156652, 0.019757120465435467, 0.003787681406820731, -0.05491551735720608, 0.09685973719242168, -0.035303093653793874, 0.058011687388880205], [-0.06884359250595315, -0.01811046625611972, -0.036103131801275674, -0.1919272163797915, 0.016938279621978986, -0.029295539690701495, -0.07138986569125172, 0.12206166799918466, 0.24817058492922736, 0.1446483012613522, 0.07284042459398786, 0.2675817466290103, -0.3450033497119003, -0.057501418028782204, -0.09545349394988953, 0.09394401949691504, 0.160604415099041, -0.34454765434003204, -0.34859459690998273, 0.10282479050320743, -0.03895295393869393, 0.012261197429633018, -0.1288858417978147, -0.15465980117204667, -0.06884359250595315, -0.04372343102435466, 0.0423138527112663, 0.0813684020257364, 0.04250880472180167, -0.1316576821095683, -0.03398900733611668, -0.12294526478440675, 0.2609237740397955, -0.009350855263664179, 0.08749886082567919, 0.3314352821376351, -0.30038401791126873, -0.03196104688497403, -0.08408410800039978, 0.1121373551105676, 0.17262589363353423, -0.2146192997313666, -0.29308543071027754, -0.1583800707762001, -0.057524897391290526, -0.016117270790855818, -0.14003052581300687, -0.15465980117204667, 0.0725538606084688, -0.0738507959265346, -0.03839045454402772, -0.03187886087887196, -0.06301770028080521, 0.03555406408268196], [-0.04042590115189417, -0.05061062398378921, 0.09237667682734978, -0.1314943668930075, 0.03788087879925627, -0.04885602014468267, 0.012644993314278789, -0.05126204269468825, -0.04924410832023224, -0.03419818242613211, -0.006016648432724944, 0.15731381351371973, 0.04615289192842212, 0.0945523781065416, 0.08970452612085254, 0.052080318980816186, 0.07040396150700641, -0.095872842801563, -0.07199034222791009, 0.06361646485779096, 0.057998490256120916, -0.1722445219698817, 0.11883022004234865, 0.1658652299629281, -0.04042590115189417, 0.2165918670577637, -0.04183098332255369, 0.08911279221601988, 0.1109521296936039, 0.2493761176710473, -0.008504384534006312, 0.15946221785211928, 0.06335005762249735, 0.036942540812708057, -0.1947842977661394, -0.01911658104061256, 0.10947162984107375, -0.13192454420298608, -0.07307903183643528, -0.10548391211790731, 0.2811720693275142, 0.15823950323700525, 0.119490397686668, 0.04607054586376422, -0.02985643332604894, 0.4678641318664682, -0.017047652944047358, 0.1658652299629281, -0.7501980927909835, 0.045909602809935265, 0.4491713211797939, -0.4122744742050775, 0.481074817517973, -0.07896886469197748], [-0.06390518276532639, 0.184557879784908, 0.01746530767251885, 0.06682288379654573, 0.18106196224779642, 0.2423447763381584, 0.01406816507652354, -0.020712453864135817, -0.03930760627431468, 0.05321950408876352, -0.13169222630296304, 0.036769591278667184, 0.42330305483134817, -0.15768462588339585, 0.08660856175304227, -0.11598701046861197, 0.1662599774163665, 0.3597402190183614, 0.00856554638757454, 0.1746702659032658, 0.039763748760652994, 0.32867720694425956, -0.037777051264168166, 0.06930959847861523, -0.06390518276532639, -0.07526373656922894, 0.08686037814755992, 0.08522986196741345, 0.04393998692353702, -0.10614382484087224, 0.03004965384884085, 0.05936337575377252, -0.00912565483438581, -0.034102676559730774, 0.0635769427106326, -0.0501053745365797, 0.1908050493135409, 0.05083970101639109, 0.023733543051272888, 0.008359872511016093, -0.00044396517229372063, 0.11805789523700051, -0.08188126634339768, 0.026438724600662693, -0.029026160787433693, -0.11146704362906305, 0.08443222778397964, 0.06930959847861523, 0.7256862600376973, -0.03822640736904504, -0.4579513667654777, 0.3142272999282447, -0.374059418448235, 0.14676346279787367], [0.20807438962376204, -0.04102398058254188, -0.07531281270060527, 0.07530192559043454, -0.0779033672558989, -0.039570475504963606, -0.11596916043487046, -0.04943686960523366, -0.057294687292676005, 0.10895646027890166, -0.11982365614041927, 0.13089802089179295, 0.06667440378594096, 0.2166381410226237, 0.08299136002687887, -0.09697937941492961, -0.0115679883498299, 0.10652741336478111, 0.13128311423467984, 0.05664026813242396, 0.058757296603906356, -0.1645219378624781, 0.1365092731609173, 0.0747665439301121, 0.20807438962376204, -0.025165096293003102, -0.06634243575066254, -0.04464324005906834, -0.182941342704773, 0.006849323332494804, -0.12918251073538, -0.08857160562657568, -0.16463054481211942, -0.1092729100079422, -0.07217289612664676, -0.1416866875319646, 0.13821885432773806, 0.13062667719517443, 0.05737786518470502, -0.07099016200333663, -0.02393887725988256, 0.1279712547825716, -0.02518108631098888, -0.044967795475656686, -0.08717046687271884, 0.05005968682012873, 0.13891761654243112, 0.0747665439301121, -0.04346097073253084, 0.04721792370746798, -0.10749836343625965, 0.024595341490330744, -0.0727449021330966, -0.09273678143081228], [-0.06190381747228763, -0.038755783532179164, 0.03469742387917556, 0.06264849298139984, 0.02387553277874436, 0.10419964585879528, -0.11241646253432533, 0.0514017758081281, -0.0895425780577959, -0.09885368808356966, 0.1392934986078155, 0.10129786057550302, -0.04987761972753534, -0.10285488124908759, -0.28063551752886423, -0.06352087138632065, -0.22858927847704438, -0.0528389723397172, -0.06684425650815208, -0.30210304041290836, 0.007524417009399449, -0.08665986292041734, -0.049718994253230606, -0.0646934112904164, -0.06190381747228763, -0.0855432343474914, -0.06087581102743786, 0.09928925524972788, 0.0811269723428006, 0.005516157707281383, -0.10416768636859845, -0.03539816755435276, -0.11828426054669897, -0.035177999567238855, 0.08922230275224054, -0.20253570117100067, 0.017480326878624587, 0.037154516970222165, 0.1849048116801364, -0.055959912583845965, -0.2010489123770241, 0.09421659164568245, 0.21279676370350112, -0.02091257617368105, 0.032176128256027774, -0.20470749992608545, -0.024414308756941023, -0.0646934112904164, 0.13269367373627122, -0.0018223094562645496, 0.11230955423452736, -0.04116909259579964, -0.018524943007568222, -0.06009640630383547], [0.13469456155626477, -0.039632797274984005, 0.04055338655662439, 0.036754997255758606, 0.05957665632789654, -0.1952389086636203, -0.05337650834206442, 0.1782686909435794, -0.39647179371897184, 0.03108295593795182, -0.03232678020549241, -0.16639772573405132, -0.30545488026729734, 0.10767633732151342, 0.023482391253145062, -0.0012066438321850696, -0.051792166994734816, 0.05951538240005283, 0.07080365532435108, 0.19908127410829451, 0.11222186525692428, -0.22281211180590885, 0.012998184168964349, -0.06658836527145347, 0.13469456155626477, -0.04166727194792236, -0.06652284018902756, -0.05761460764017977, -0.01221924500294506, 0.01805414289477936, -0.04617703380160296, 0.1685526276584237, 0.007816587009979815, -0.02561784159098959, -0.0698650300629706, 0.05538242952154246, 0.026306894491881762, 0.15592012814654774, -0.01841412357521016, 0.05178073819601518, 0.005130445723307451, -0.15922579157015554, 0.18166272530558314, -0.09714453775234806, -0.027246500010315367, -0.05297409502826111, 0.056493318961397206, -0.06658836527145347, 0.006832387090939057, -0.008285181761393172, 0.0908321306424654, -0.1075617803754253, -0.16299963694129851, -0.2815522404183334], [0.08237605809371233, -0.07906193417297375, -0.07682060626890691, 0.018463481295492908, -0.05581229514579275, -0.22838798853157757, -0.005931726243453226, -0.13124456874884344, -0.0635215930352106, 0.0761542943172392, 0.09381309348503059, 0.047884751539817284, -0.18274656749899917, 0.02200200311065999, -0.05146245726747476, -0.04092825090334635, -0.004878800000132008, -0.0626758833597313, 0.2731633978294584, -0.27059066319417086, 0.029889191493431402, -0.19288121929727597, -0.0008302326880439017, 0.0027353144409639676, 0.08237605809371233, -0.07838985218806142, 0.1018146329395719, -0.017012776773298172, 0.08078971402950373, -0.07472105325496209, -0.048213834123682874, 0.0036047465747401104, -0.14553126045420015, 0.022976561779918237, 0.10095573171570149, -0.06047926693106664, 0.005509425969411682, 0.010703664803063716, -0.07434889217570502, -0.06632608667853135, 0.019483425162416943, 0.004833549632015501, 0.009881405847114128, -0.13175793762992544, -0.0486079766162569, -0.09082073546451079, 0.023050137420491276, 0.0027353144409639676, 0.0003230047025825566, 0.09645346919857646, -0.02153566460140533, -0.04695862456532245, 0.08123054753904345, -0.15748969792781287], [0.007448505380357723, -0.07841986547660584, -0.017816549399891184, 0.055961475055719634, -0.06788634153451813, -0.0693692520975167, -0.006763838925789651, 0.06257431744146524, -0.2625364331748144, -0.03818419949547705, 0.06065964236357347, -0.15034570194088132, -0.28561289778439025, 0.06127367789851037, 0.05327540318965768, -0.039142153719580935, -0.10784196775702863, -0.07642024245207707, 0.08983641517930588, -0.033054466140056304, 0.01118052385026844, -0.18415089720247654, -0.07133749169800635, -0.006697833157993977, 0.007448505380357723, -0.01965574985012236, -0.03254974313408298, -0.012210155375378864, -0.052030156872047734, -0.11294728886614792, -0.010714565486682266, -0.049129626836419686, -0.08261844014139415, 0.007120736802379249, 0.061578818193817976, -0.06350248639039513, -0.10865383318869612, -0.041420587171745835, 0.0281841354192454, 0.01285299479252069, -0.07740459823772267, -0.2074941828000095, 0.038244377922766935, -0.21623138756473548, 0.12038026454721767, -0.19585428378410058, -0.11843479996943294, -0.006697833157993977, -0.16310230452623473, 0.00994153162094938, -0.005128335527305204, -0.05323380153227965, -0.1571107159371039, -0.12053964432705942], [0.17378594622562846, -0.05497977422585192, 0.1291985511080356, 0.05535722213745502, -0.10498827909992463, -0.01764312365189408, -0.17961308856794678, -0.11010707632560458, 0.02507545643378892, 0.07483833484981722, 0.06791746506954618, 0.026366318627945164, 0.06946688725981946, 0.012036544266238952, -0.08744423175797839, -0.01730014276240448, 0.29339764435080185, 0.14566732482381697, 0.04563285053841011, -0.024397729166357816, 0.0847472228111984, -0.2184619991893933, 0.0858474191479616, 0.10725102567621861, 0.17378594622562846, -0.0798675504725557, 0.06895499070196107, 0.01597730455545749, -0.10658192414199458, -0.1292218709687121, -0.18485439812779464, -0.19336986208316365, -0.04231692037333476, -0.08653695851146713, 0.07504137125153024, 0.06188079636332942, 0.09667615680993995, 0.044736383520487435, 0.1836302724666335, -0.03738444534972075, 0.2794968512359023, 0.18255442505324482, 0.14744007151501104, -0.024359627336281584, -0.03570926146684781, -0.10889335533520723, 0.11074880182186368, 0.10725102567621861, 0.07154620938006787, 0.038722965767499666, -0.02023493028721833, 0.011270944480908221, 0.06311029696527873, -0.04592489086025915], [0.03687043176886813, -0.015403377207152725, -0.09907769485923784, -0.159989955649834, 0.15841641597372308, -0.23398247054364754, -0.018182942094883428, 0.020581641974334437, -0.021333030011524777, -0.15673368155011752, 0.02264955212135924, -0.03268772266058975, 0.29878886619341677, -0.001038477770129914, -0.08879364032427893, -0.07884455863886893, -0.1766511762285634, 0.1584309950186551, -0.1089578327752735, -0.14494607832024745, 0.24381069519933588, -0.3417459952029962, 0.015631223074707695, 0.02541672180981742, 0.03687043176886813, -0.02412863231671897, 0.07513597078725538, -0.013492687313991619, -0.0850196451890843, -0.00537727725767964, -0.04535773161374307, -0.12300692786089257, -0.11579793528655544, 0.03913015554730761, 0.03393848265700991, -0.06297781436687541, 0.18524133550537494, -0.00018851824970896755, -0.07425577742596728, -0.04720454162060943, -0.1247855554540984, 0.03709535483763642, 0.02925997025544699, -0.11280924709541902, 0.13240036876050815, -0.20697744280052288, 0.004288920347681475, 0.02541672180981742, 0.024974558216684237, 0.0641411844567027, -0.02794320202259517, -0.09109092419501227, -0.0914927104699988, 0.04943785674890275]], "intercept": [-0.29158092944755776, -0.22081631850483274, 0.22967448839304233, 0.3190804645189977, 0.31132689409989367, 0.3472846126644903, 0.22323547358630122, -0.19137168519406567, -0.4484107663091737, -1.6195358151547936, -1.3627458121823113, 0.4535988340789373, 0.39205489710791414, 0.3566251619126069, 0.40963839447536204, 0.3024936101039775, 0.411552796151768, 0.3778956996994556], "classes": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"], "C": 0.05, "W": 1.5, "entropy_ref": 0.5692304418233374, "max_text_tokens": 160, "tok_per_char": 0.19383936500423704, "train_rows": 2699, "source": "refit of the published recipe on data/ext/glm_local/train_cut160 (our pass of 2026-11-30, RTX 3090; src/build_glm2_local_head.py)", "prefix": "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>", "user_template": "Write a single paragraph of about {n_words} words, with no title or headings.", "prefix_rows": 30}''',
}


def run(cmd, env=None):
    """Run a command, its output streamed line by line into the notebook log; returns the exit code."""
    print('$ ' + ' '.join(str(c) if len(str(c)) < 200 else str(c)[:200] + '...' for c in cmd), flush=True)
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', env=env, bufsize=1)
    for line in p.stdout: print(line, end='', flush=True)
    return p.wait()


def find_data_dir():
    if os.environ.get('NTL_DATA_DIR'): return os.environ['NTL_DATA_DIR']
    if not ON_KAGGLE: return '.'
    for d, _, files in os.walk(INPUT_ROOT):
        if 'train.csv' in files and 'test.csv' in files: return d
    raise SystemExit(f'competition data not found under {INPUT_ROOT}')


def stage_inputs():
    """Every file the stage needs, checked now: {'flash': [6 paths], 'glm53': [19 paths], 'bin': folder of ntl-segrun, 'lib': folder of its libraries}."""
    where, bins = {}, []
    for d, _, files in os.walk(INPUT_ROOT):
        for f in files:
            if f in SEGMENTS: where.setdefault(f, []).append(os.path.join(d, f))
        if 'ntl-segrun' in files: bins.append(d)
    bad, segs = [], {'flash': [], 'glm53': []}
    for name, size in SEGMENTS.items():
        ok = [p for p in sorted(where.get(name, [])) if os.path.getsize(p) == size]
        if ok: segs['flash' if name.startswith('flash_') else 'glm53'].append(ok[0])
        elif name in where: bad.append(f'{name}: found at {where[name]} but not with the expected size {size}')
        else: bad.append(f'{name}: not found (dataset jamesliebel/' + ('glm53-flash-iq3xxs-segs-mirror' if name.startswith('flash_') else 'glm53-iq3xxs-segs-a-mirror or -b-mirror') + ')')
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    good = [d for d in sorted(bins) if sha(os.path.join(d, 'ntl-segrun')) == SEGRUN_SHA and all(os.path.isfile(os.path.join(d, 'lib', l)) for l in LIBS)]
    if not good: bad.append(f'ntl-segrun with sha256 {SEGRUN_SHA[:12]}... and lib/{", lib/".join(LIBS)} not found (Add Input -> Notebooks -> estopadilla/ntl-glm-prefix-ab); folders holding an ntl-segrun: {bins}')
    if bad: raise SystemExit('GLM stage input check failed:\n  - ' + '\n  - '.join(bad))
    for k in segs: segs[k].sort(key=os.path.basename)
    assert len(segs['flash']) == 6 and len(segs['glm53']) == 19
    globs = {}
    for k in segs:  # the new pipeline takes a glob: one folder of links per model, as in the 0.716 notebook
        d = os.path.join(TEMP, f'v1-segs-{k}'); os.makedirs(d, exist_ok=True)
        for p in segs[k]:
            link = os.path.join(d, os.path.basename(p))
            if not os.path.lexists(link): os.symlink(os.path.abspath(p), link)
        assert sorted(os.listdir(d)) == [os.path.basename(p) for p in segs[k]], f'unexpected files in {d}'
        globs[k + '_glob'] = os.path.join(d, '*.gguf')
    return dict(segs, bin=good[0], lib=os.path.join(good[0], 'lib'), **globs)


def main():
    T = time.time(); T_MONO = time.monotonic(); clock = lambda: f'[{(time.time() - T) / 60:.0f} min]'
    for d in (TEMP, STAGE_DIR, STAGE_OUT, STAGE_BIN): os.makedirs(d, exist_ok=True)
    data_dir = find_data_dir(); test_csv = os.path.join(data_dir, 'test.csv')
    test = pd.read_csv(test_csv, dtype={'id': str}); labels = sorted(pd.read_csv(os.path.join(data_dir, 'train.csv'), usecols=['model']).model.unique())
    assert len(labels) == 18 and test.id.is_unique
    print(f'seven-member blend + GLM likelihood stage (0.716 version); data={data_dir}, {len(test)} test rows, out={OUT}, temp={TEMP}', flush=True)

    # 1. the stage's inputs, before the slow part
    inp = stage_inputs()
    for name, src in STAGE_FILES.items():
        with open(os.path.join(STAGE_DIR, name), 'w', encoding='utf-8') as f: f.write(src)
    model = json.load(open(os.path.join(STAGE_DIR, 'll_model.json')))
    assert model['format'] == 'ntl-v1-ll-model-1' and sorted(model['classes']) == labels and model['max_text_tokens'] == 160, 'the fitted head is not the expected one'
    assert model['W'] == 1.5 and '{user}' in model['prefix'] and '{n_words}' in model['user_template'] and model['prefix_rows'] == 30, 'the fitted head is not the 0.716 one (user-turn prefix, weight 1.5)'
    shutil.copyfile(os.path.join(inp['bin'], 'ntl-segrun'), os.path.join(STAGE_BIN, 'ntl-segrun')); os.chmod(os.path.join(STAGE_BIN, 'ntl-segrun'), 0o755)
    env = dict(os.environ, PYTHONUNBUFFERED='1', LD_LIBRARY_PATH=inp['lib'] + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    sys.path.insert(0, STAGE_DIR)
    import segio
    smoke = test.text.head(3).fillna('').astype(str).tolist()
    segio.write_texts(os.path.join(STAGE_OUT, 'smoke.bin'), smoke)
    prefix = model['prefix'].replace('{user}', model['user_template'].format(n_words=len(smoke[0].split())))  # the head's own prefix, user turn of the first passage
    for tag in ('flash', 'glm53'):
        code = run([os.path.join(STAGE_BIN, 'ntl-segrun'), 'tokenize', '--model', inp[tag][0], '--texts', os.path.join(STAGE_OUT, 'smoke.bin'),
                    '--out', os.path.join(STAGE_OUT, f'{tag}-smoke-tokens.bin'), '--max-text-tokens', '160', '--prefix', prefix], env)
        if code != 0: raise SystemExit(f'ntl-segrun could not tokenise with the {tag} model (exit code {code}): the tool or its CUDA libraries do not run here')
    rerun = os.getenv('KAGGLE_IS_COMPETITION_RERUN') is not None
    if ON_KAGGLE and not rerun:  # commit run only, as in the 0.716 notebook: the first Flash segment loaded and run on the GPUs (model load, one decode)
        code = run([os.path.join(STAGE_BIN, 'ntl-segrun'), 'run', '--model', inp['flash'][0], '--tokens', os.path.join(STAGE_OUT, 'flash-smoke-tokens.bin'),
                    '--out', os.path.join(TEMP, 'v1-smoke-state.bin'), '--state-dtype', 'f32', '--seq-batch', '8', '--split-mid'], env)
        if code != 0: raise SystemExit(f'ntl-segrun GPU smoke test failed (exit code {code}): the tool does not run the first Flash segment here')
        if os.path.exists(os.path.join(TEMP, 'v1-smoke-state.bin')): os.remove(os.path.join(TEMP, 'v1-smoke-state.bin'))
    print(f'GLM stage inputs ok: 6 + 19 segments, ntl-segrun {SEGRUN_SHA[:12]}... from {inp["bin"]}, both tokenizers run' + (', GPU smoke test passed' if ON_KAGGLE and not rerun else '') + f'   {clock()}', flush=True)

    # 2. our blend, in its own process
    if os.environ.get('NTL_SKIP_BLEND') != '1':
        blend = os.path.join(TEMP, 'blend_seven_center.py')
        with open(blend, 'w', encoding='utf-8') as f: f.write(BLEND_SRC)
        for f in (SCORES, OUT):
            if os.path.exists(f): os.remove(f)
        code = run([sys.executable, blend], dict(os.environ, PYTHONUNBUFFERED='1', NTL_OUT=OUT, NTL_SAVE_SCORES=SCORES, NTL_DATA_DIR=data_dir))
        if code != 0: raise SystemExit(f'the blend failed (exit code {code})')
    assert os.path.isfile(SCORES) and os.path.isfile(OUT), 'the blend did not write its scores and its submission'
    before = pd.read_parquet(OUT)
    assert before.id.astype(str).tolist() == test.id.tolist() and before.model.isin(labels).all()
    before.to_parquet(OUT.replace('.parquet', '_blend_only.parquet'), index=False)
    print(f'blend done   {clock()}', flush=True)

    # 3. the stage, as in the 0.716 notebook (same arguments; the deadline counts from the start of this script)
    deadline = T_MONO + DEADLINE_H * 3600
    print(f'stage starts with {(deadline - time.monotonic()) / 3600:.2f} h left before its {DEADLINE_H} h deadline', flush=True)
    report = os.path.join(STAGE_OUT, 'report.json')
    cmd = [sys.executable, os.path.join(STAGE_DIR, 'v1_stage.py'), '--test-csv', test_csv, '--final-logits', SCORES, '--out', OUT, '--report', report,
           '--bin', STAGE_BIN, '--pipeline', os.environ.get('NTL_GLM_PIPELINE') or os.path.join(STAGE_DIR, 'run_pipeline.py'),
           '--flash-segs', inp['flash_glob'], '--glm53-segs', inp['glm53_glob'], '--model', os.path.join(STAGE_DIR, 'll_model.json'),
           '--work', os.path.join(TEMP, 'v1-work'), '--outdir', STAGE_OUT, '--deadline-mono', repr(deadline), '--seq-batch', '8', '--ubatch-div', '1',
           '--priority-order', '--shrink']
    for k, v in COST.items(): cmd += ['--' + k.replace('_', '-'), repr(v)]
    code = run(cmd, env)
    for tag in ('flash', 'glm53'):  # the scoring logs, whatever happened
        log = os.path.join(STAGE_OUT, f'{tag}_pipeline.txt')
        if os.path.isfile(log): print(f'--- {tag}_pipeline.txt (last lines)\n' + ''.join(open(log, errors='replace').readlines()[-12:]), flush=True)
    if code != 0: raise SystemExit(f'the GLM likelihood stage failed (exit code {code}); the notebook stops on purpose, see the header')
    rep = json.load(open(report)); status = rep.get('status')
    if status == 'fallback_s10':
        if int(MAX_COVER * len(test)) >= MIN_TEXTS: raise SystemExit(f'the stage fell back to the blend on a test of {len(test)} rows ({rep.get("reason")}); the notebook stops on purpose, see the header: {rep}')
        print(f'test set too small for the stage ({len(test)} rows): the blend\'s submission is kept, as expected in the commit run', flush=True)
    elif status != 'applied': raise SystemExit(f'the stage ended with status {status}: {rep}')

    # 4. final check
    sub = pd.read_parquet(OUT)
    assert list(sub.columns) == ['id', 'model'] and sub.id.astype(str).tolist() == test.id.tolist() and sub.id.is_unique and sub.model.notna().all() and sub.model.isin(labels).all()
    ch = (sub.model.values != before.model.values)
    print(f'stage status {status}: {rep.get("n_blended", 0)} passages scored and blended ({rep.get("n_blended", 0) / len(sub):.1%} of the test; planned {rep.get("n_selected", 0)}), {ch.sum()} of {len(sub)} labels changed ({ch.mean():.3f})', flush=True)
    for k in ('glm53_shrunk', 'flash_shrunk'):
        if k in rep: print(f'  {k}: {rep[k]}', flush=True)
    if ch.any(): print('changes, blend -> final:\n' + pd.crosstab(before.model[ch].values, sub.model[ch].values, rownames=['blend'], colnames=['final']).to_string(), flush=True)
    for k in ('est_flash_s', 'est_glm53_s', 'temperature', 'weight', 'changed_selected', 'member_argmax_agrees_s10', 'times', 'total_s'):
        if k in rep: print(f'  {k}: {rep[k]}', flush=True)
    print(f'predictions per class: {sub.model.value_counts().reindex(labels, fill_value=0).to_dict()}', flush=True)
    print(f'done   {clock()}', flush=True)


if __name__ == '__main__':
    main()
