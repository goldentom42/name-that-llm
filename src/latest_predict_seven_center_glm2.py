"""Name That LLM: the seven-member blend with the pair-centred head, followed by the second version of the GLM
likelihood stage (public notebook "0.716 | Robust GLM-5.3 Likelihood + User Prefix"). The first version of the stage
(src/latest_predict_seven_center_glm.py) took the public LB from 0.644 to 0.664. NO local CV number (see below).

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

Not ours: the stage's four Python files and the fitted head (ll_model.json) are copied unchanged from the public
notebook "0.716 | Robust GLM-5.3 Likelihood + User Prefix" (estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix,
as downloaded on 2026-11-29; they are its embedded archive, sha256 8e955eb2...d52b27), and the stage is called with
that notebook's arguments. The stage, ntl-segrun and the head are by Jose Padilla (estopadilla), the user-turn
prefix idea by prvsiyan, the segment GGUFs by jamesliebel, the open weights by Z.ai.

No CV: the head was fitted by its authors on all of train.csv, so it cannot be scored on our folds. Their figures
for this version against the first: +0.014 out of fold on their proxy base, +0.012 to +0.015 on the public LB on
two public stacks. The measure here is the public LB against 0.664 (our blend with the first version of the stage).

If the stage fails or falls back (a missing input, the tool crashing, not enough time for 50 passages, or its own
guard: more than 25% of all labels changed), the notebook FAILS on purpose: a silent fall-back to the blend would
score about 0.644 and read as "the new stage is worse". The one accepted fall-back is a test set too small to
select 50 passages (the commit run, 3 rows): the stage then leaves the blend's submission in place and says so.

Kaggle: GPU T4 x2, internet off. Inputs = those of the first GLM-stage notebook, with ONE change:
  - the three segment datasets stay: jamesliebel/glm53-iq3xxs-segs-a-mirror, jamesliebel/glm53-iq3xxs-segs-b-mirror,
    jamesliebel/glm53-flash-iq3xxs-segs-mirror;
  - NEW: the output of the notebook estopadilla/ntl-glm-prefix-ab (Add Input -> Notebooks): it holds the build of
    ntl-segrun this version needs (checked by sha256) and its three CUDA libraries;
  - the output of estopadilla/ntl-glm-likelihood-train is no longer used; it can stay attached or be removed.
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
'll_model.json': r'''{"format": "ntl-v1-ll-model-1", "features": ["flash:n_tok", "flash:lp_mean", "flash:lp_std", "flash:lp_q05", "flash:lp_q10", "flash:lp_q25", "flash:lp_q50", "flash:lp_q75", "flash:lp_q90", "flash:lp_min", "flash:ent_mean", "flash:ent_std", "flash:fdg", "flash:surprise_mean", "flash:z_mean", "flash:logrank_mean", "flash:top1", "flash:top5", "flash:top20", "flash:rank_ge100", "flash:lp_mean_first", "flash:lp_mean_second", "flash:bpc", "flash:tok_per_char", "glm53:n_tok", "glm53:lp_mean", "glm53:lp_std", "glm53:lp_q05", "glm53:lp_q10", "glm53:lp_q25", "glm53:lp_q50", "glm53:lp_q75", "glm53:lp_q90", "glm53:lp_min", "glm53:ent_mean", "glm53:ent_std", "glm53:fdg", "glm53:surprise_mean", "glm53:z_mean", "glm53:logrank_mean", "glm53:top1", "glm53:top5", "glm53:top20", "glm53:rank_ge100", "glm53:lp_mean_first", "glm53:lp_mean_second", "glm53:bpc", "glm53:tok_per_char", "d:lp_mean", "d:lp_q50", "d:ent_mean", "d:top1", "d:logrank_mean", "d:fdg"], "diff_features": ["lp_mean", "lp_q50", "ent_mean", "top1", "logrank_mean", "fdg"], "mean": [121.38532789922193, -2.4260019501236796, 2.977902222946341, -8.391377165278668, -6.508596439686649, -3.626004445559451, -1.2642393094367061, -0.2138849301170523, -0.022619060259504085, -14.894307147135953, 1.5255739335159824, 1.1579562513662212, -5.638152610411089, 0.9004280166076971, -0.6082919878361244, 1.1036535455983696, 0.5002127088667474, 0.7553078489867455, 0.8790082703416411, 0.049843302664741476, -2.785688071305161, -2.069375010471187, 0.6219789663417534, 0.17556811209707204, 121.38532789922193, -2.5812442425346966, 3.2158897458871207, -9.066232017209328, -7.024507404195241, -3.854065645277699, -1.2853007953774105, -0.21743587987209614, -0.02422422299792892, -15.983028637298437, 1.41995134286995, 1.0999446624988136, -7.8392950573889415, 1.1612928996647467, -0.9224403182872035, 1.1451894410855874, 0.4923752879199216, 0.7471018048206269, 0.8714704465538589, 0.05376077384672739, -2.9355549012736515, -2.229978006170103, 0.6611323240273932, 0.17556811209707204, 0.15524229241101686, 0.02106148594070437, 0.10562259064603255, 0.007837420946825857, -0.041535895487217485, 2.2011424469778524], "scale": [38.592979005558206, 0.5393137892044101, 0.4004671083600173, 1.3604275989678145, 1.2496975058838489, 1.0145578148724628, 0.5807562839256815, 0.19003109256245265, 0.04366605490416353, 2.856073261174058, 0.38003040846010067, 0.1832553083175586, 1.6211732061520345, 0.31575523872262196, 0.31718755107040475, 0.31254367165309466, 0.07798596643535212, 0.07870559959041155, 0.057241111741293794, 0.03160431312388449, 0.6720116954953225, 0.5398873747255816, 0.203152673044373, 0.03392095256315838, 38.592979005558206, 0.5637662708338721, 0.46233328448677286, 1.5212671145338694, 1.3239677570473984, 1.0497230506203583, 0.6234540311275364, 0.19750661004161096, 0.04614845713113082, 3.2465782509115204, 0.3888506410580733, 0.1881766155893005, 2.3263538090801212, 0.3523878334710465, 0.7358605765826416, 0.32851707276490555, 0.08039721571282175, 0.0793708152300281, 0.05852354681249675, 0.03372514760296747, 0.6773229570182222, 0.6234700953075106, 0.21227468616264136, 0.03392095256315838, 0.24464169712519823, 0.2835598734855828, 0.16578395252326922, 0.042042815001667996, 0.12838625838174414, 2.16440010550044], "coef": [[-0.031476498133259714, 0.10028463146029108, 0.023551787684195916, -0.09040435008702723, -0.03908015848825789, 0.09026628237677363, 0.19966401542739987, 0.008231865358579765, 0.1490881600357796, -0.08336997005033941, -0.09777861119955773, -0.19392673789615608, 0.40216771886913605, -0.0536049349726127, -0.14594911765899907, -0.0026164762597721187, 0.07902879638636295, 0.019823967062145204, -0.15735114528507657, 0.1819920949595595, 0.07841152686258508, 0.1034102592236056, 0.04021483974681796, 0.1850309389465541, -0.031476498133259714, 0.07678634641704742, -0.007964892239584874, 0.031576684657081064, 0.07825440281464306, 0.09479658336848466, 0.17338086314815376, 0.14347009088819002, 0.026255386127865335, 0.05415312618220648, -0.12142705079108655, -0.1633176699959422, 0.1005029515142811, 0.01114520422774843, 0.02022806263551967, -0.024137822609494704, 0.07814724090911519, 0.18253226280632873, 0.07021581842441799, 0.1577777947338406, -0.004764497408323129, 0.14649109111321962, 0.06380261763957557, 0.1850309389465541, 0.04412711548430751, 0.027723011322363073, 0.06067017245028081, -0.0028467057287689277, 0.05539474254651778, 0.1932073950043523], [-0.23488641737371743, 0.03775135402638909, -0.12354617758854304, 0.03296810432397082, -0.044172398401426505, 0.07940378113372078, 0.027905857737650624, -0.06384567418475307, 0.02175859048330302, -0.1721024178155427, -0.09384433905734615, 0.002256613964251526, 0.010060795773377932, 0.0484675306670253, 0.20111310614053912, -0.06318357060705973, -0.017865478122284596, 0.02426223158972952, 0.034640308555689364, -0.08599547459226346, -0.166555888277028, 0.27884247791070577, -0.03994674160733936, 0.043128054411826794, -0.23488641737371743, 0.10813131017820159, 0.049104386635942174, -0.07219014285439408, 0.08175399802475032, 0.20843705674144378, 0.01277591865183336, 0.08678281061209833, 0.15282657142913514, 0.00997568835991234, -0.11301780137856762, -0.0891175831192379, -0.105255942240858, -0.048281295114331685, -0.06444048482607083, -0.09126623936615601, -0.03501511142483295, 0.10899907988167419, -0.006546296310138534, -0.044079659331990484, -0.021804643076097956, 0.21717865324964203, -0.10070507478156114, 0.043128054411826794, -0.1659609142230508, 0.029063718195842442, 0.049964679254681836, 0.033819355083106656, 0.07971953371142905, 0.12066754849853331], [-0.09027004305316196, 0.09532843588238626, -0.04545983666303509, 0.12235931379203885, 0.022174811346888534, 0.16121859447243891, 0.10317049931061426, -0.10756795563649417, 0.0076465932616408645, -0.08547148136791798, -0.08253760502743232, -0.04837289772473218, 0.024747353839867172, -0.0634831596266078, 0.04024074544560749, 0.00788531568936723, -0.08380082467801561, -0.08197855098494607, 0.04304606964517915, 0.037556462376617236, 0.002901527012454225, 0.19361518914818002, 0.029394393208411085, 0.04502929886135963, -0.09027004305316196, 0.1055825376563887, -0.03581989506776347, -0.08944109659670402, -0.10798442700949358, 0.25947832618684696, 0.08847933877061225, -0.10655112430016582, -0.07070519559832386, 0.09748341928437405, -0.08410297164554664, 0.03165716281684261, -0.09827972302055323, -0.07611040034009335, -0.008345881465937748, -0.007221702726160872, -0.09321236054387382, 0.1205057485389388, 0.248740058142094, 0.2594530046736544, -0.014189464254818544, 0.21214596027025945, 0.033349302724152534, 0.04502929886135963, -0.033158425731931604, 0.016765825516543043, 0.008062871387859835, 0.022803562442584708, 0.03767504574588553, 0.1241698123602793], [0.13778889280154608, 0.03699979530397428, 0.05094547812305795, 0.037674181003225574, 0.05079050812811399, 0.2965523121690108, 0.06543873844121238, -0.07479041817645242, -0.11827089550512167, 0.04505769057576572, -0.09568810837524754, -0.02080122496743072, 0.24055747629400476, 0.05197028930329554, 0.1708564084366948, 0.005393646935892943, 0.08320790810708799, 0.07521597163755717, -0.02754912882434592, 0.0693146547425146, -0.143107175721388, 0.24193667698299226, 0.08709220389334844, 0.103097856902268, 0.13778889280154608, 0.006903100381874301, 0.04888892841176577, -0.024158041769738077, -0.0345887722191143, 0.08869032548610407, 0.10200925098295069, -0.05073447318753438, -0.00422373932991831, 0.021054698159201534, -0.13395518979532417, 0.3621961940942221, 0.18469925405212442, 0.13677210643382348, -0.08750520242221525, -0.03740397309015754, 0.051993518416279125, 0.1830878828377808, 0.01913563898996661, 0.1279233326325505, -0.0356205853907969, 0.04517152435117619, 0.110289148869157, 0.103097856902268, 0.06565832740063249, -0.09026002114159981, 0.09484736173207697, 0.05491818311693594, 0.10884026174165091, -0.0183378655314965], [-0.09571772598695984, 0.029891526855180997, 0.08415037306101363, 0.06927900433694709, -0.0798579142558381, 0.0665432366790329, -0.060886116710503986, 0.19225290685186144, 0.006100748477771084, -0.22024783627478223, -0.05352701822126062, -0.062523860485515, 0.08433444022558667, 0.01336789217490057, 0.1417369746798173, 0.021661180242237916, -0.011801532662339569, 0.05621502059226296, 0.22242052442520965, 0.09701160088871831, -0.023880675274506453, 0.10182962592005051, 0.0841616312539866, -0.09768548466317492, -0.09571772598695984, 0.046937135184769135, -0.12603289161189077, -0.04745825954102325, 0.08986636546205184, 0.12018412065082483, 0.009897528765256078, -0.13529841908315596, -0.013393827130654016, 0.06413310736895739, -0.06609291181823342, -0.172487698211519, 0.007283814584954842, -0.002160410957804698, -0.14491506722731218, 0.03683315040364548, -0.0073166623932793325, 0.06748442399327977, 0.024902939872419042, 0.07831660601450138, -0.09698241289057268, 0.198258493143971, 0.07896506195256206, -0.09768548466317492, -0.04226859597069283, -0.14646165756759974, 0.03232144275777088, -0.007899438830330173, -0.04151732446487884, 0.055339123640226605], [-0.00864208500710048, 0.0026749487019297443, 0.08572769530137019, -0.08633121139610232, 0.04525934568784551, 0.11084938398112192, 0.07376953727238854, -0.13900548526957793, 0.09829411763906257, 0.14847008708439965, 0.11771142744957112, -0.3017084501061023, -0.06855764792625567, -0.14624162297750926, 0.09176781868242516, 0.16332196710474772, 0.02870217994710692, -0.20550311894630924, -0.04478452505145586, -0.08792650980852193, -0.03735573803524979, 0.05511096700759692, -0.04934895846527344, -0.10300941995924938, -0.00864208500710048, -0.022217385200165116, 0.18895474885736976, -0.028193832349130026, -0.23823045276632604, 0.010623077725745705, 0.03153115618551901, 0.012854697259336469, 0.16113367719437355, -0.0642244934564892, 0.15957857146582735, 0.07674572799471586, -0.09487388901108353, -0.14054633193149424, 0.09629791575474918, 0.07425028187283218, -0.03186898924492477, -0.13905204329068133, -0.1359590638256985, 0.10488013678022823, 0.09149795072658393, -0.13572282002438124, -0.11269029872044552, -0.10300941995924938, 0.0570959459752016, 0.08176014334564968, -0.10446311416725235, 0.11418229832279035, 0.20759824566615595, 0.05062206886327765], [-0.08259478470566303, -0.05139343421037613, 0.008781825167728135, -0.14029894030472362, -0.08377531068804708, 0.030319298961760152, 0.020247054479144024, 0.024396947747034485, 0.2638325433300283, 0.12373125200831364, 0.12425491814936841, -0.02957984293232846, -0.2721164249792365, -0.061767651527037185, -0.003624796271095008, 0.1133357989222381, 0.0014962428066886122, -0.1288545628746828, -0.03258757783024489, 0.00033155112919324055, -0.1889137945893927, 0.1216351250107066, -0.11095528287975148, -0.09992556507041984, -0.08259478470566303, -0.0496384631812202, -0.09306156023576856, 0.32079583511046156, 0.022246552935974915, -0.13718392863772358, 0.054807861076361666, 0.05526871764768316, -0.1244127340124587, -0.02048458197544872, 0.1503139363767561, 0.03213346993076278, -0.2799063947611695, -0.08645355017617565, -0.12513254414101152, 0.15991128282922587, -0.010120103788325343, -0.21096281969081762, -0.2590666806880791, -0.020893552033366996, 0.15004449150165342, -0.2563056136475348, -0.11278803219205868, -0.09992556507041984, 0.001092632762594095, -0.07903649247088036, -0.06773287191959726, 0.022127778755318555, -0.13327905983027105, 0.09703078925869539], [-0.029578747941580653, -0.0544138946541167, -0.09789900931902272, 0.05018338843941251, -0.05911696888154548, -0.16448578117413665, -0.08849847270879618, 0.14959836063736318, 0.2916392558093849, 0.0527756962942427, 0.0441986618663107, 0.23203478258831683, -0.25243868694709976, 0.039743847923490644, -0.03351371619154146, 0.06143569063875552, -0.006962671031488783, -0.17583990914391168, -0.23292746987127877, -0.044921531202419186, -0.12839194680636665, 0.04432278862424783, -0.10690255256388259, -0.22259502780821835, -0.029578747941580653, -0.04213096561373265, -0.1272003396831082, -0.11166852922477186, 0.02781261785247103, -0.17899696033144213, -0.0792326447705277, 0.0948667797509799, 0.29577494241602015, 0.08256859583238478, 0.05755091217537189, 0.13683934098531134, -0.25229275842927806, 0.0038971500925181054, 0.09113540157912117, 0.06983490857407364, -0.07862651475283629, -0.18540784498013432, -0.03421363565248193, 0.0814873464074042, -0.1495327197494241, 0.07861060168234994, -0.11464804247034592, -0.22259502780821835, -0.022866692008493915, -0.0070465977425358895, -0.03366956503008204, 0.1374399463437411, -0.029135699302465602, 0.08208989809643373], [-0.0766681792885646, -0.01933082324993079, -0.10801579354702974, -0.15760026609939223, 0.011443637969413768, -0.1604370969307811, -0.0009397739273462057, 0.13218086822339134, 0.23624829435543743, 0.16234528098713227, 0.05643156884206744, 0.27311469957526097, -0.3157595389009176, -0.03490150366567723, -0.07021057479198799, 0.06983814116648242, 0.11121791074065761, -0.28784717274940014, -0.3472330217560849, 0.09609698502473761, -0.07342771096529126, 0.052056380284254154, -0.12634563445200064, -0.1675982288923229, -0.0766681792885646, -0.03022252807649384, -0.013050317970446668, 0.06289769972122503, 0.031804521941528774, -0.13693717973568753, 0.021206018313207783, -0.12766994227341272, 0.276565534726454, -0.0404495724464645, 0.03718720145375202, 0.299656623809631, -0.25341125457600855, 0.007316299200838786, -0.04188896421229906, 0.09707887616490676, 0.09113395836912318, -0.2705427772213086, -0.3176302601317077, -0.14999022506426518, -0.040289805193929364, -0.00926694237676628, -0.11830823046887463, -0.1675982288923229, 0.02703162417202959, -0.04854973676664999, 0.0421358335733216, 0.032027345081716174, -0.07839311847126418, 0.03586367099886759], [-0.01921875397152377, -0.07618836144333954, -0.014197696319392546, -0.024612068182776396, -0.026057492708962106, -0.025459785144612817, 0.00041553275044079726, -0.05059668178984625, -0.12380130390799099, 0.025058244506741472, 0.013029811310957973, 0.13930554864505484, 0.013351884625357864, 0.11444848717258076, 0.1234365514166985, 0.07469607308111433, 0.08547292096782426, -0.09386986316418272, -0.14883989466836134, 0.06669604087352188, -0.017740697105663703, -0.12335573345836118, 0.14232975828157338, 0.1467235651461456, -0.01921875397152377, 0.21471716524762308, 0.10916412059881218, -0.02386290784150547, 0.19829600608971182, 0.2864380004873019, 0.05212740430033211, 0.23538060056090268, 0.16977187719289757, -0.13721243054075352, -0.18712687405857456, 0.022978104628002313, 0.13994248828042075, -0.13702485163344913, -0.11623265914042215, -0.08796975663783704, 0.2479807334541232, 0.219281388897484, 0.16544836149842945, 0.01120244830583191, 0.047182242986724646, 0.341944176097372, 0.007139099889485608, 0.1467235651461456, -0.6627640804665387, -0.11375980913922087, 0.46877956683185784, -0.31566088459776337, 0.4069388152585312, -0.14041305130447448], [-0.0886319496321701, 0.21649455726689829, 0.17135687568360725, 0.053995872058471665, 0.10015060215059016, 0.3493573445510839, 0.05971924640008341, -0.057999088292242776, -0.017033930605045617, 0.0149850882172794, -0.1108048563662637, 0.09069083089835908, 0.5502538376882649, -0.23641503304743058, -0.11864733480082304, -0.10076981257282043, 0.10755202730784712, 0.46539532529961214, 0.07171202887831495, 0.229377399280934, 0.1721798367544482, 0.21944550526034193, -0.048499670429344645, 0.09058505974283773, -0.0886319496321701, -0.05733537516569727, -0.048177784382374765, 0.15027319370845624, 0.1210154333629609, -0.1642102322389876, 0.029049614593322462, 0.13964231584435746, -0.10939129968682475, -0.001905668764622197, 0.09249229832896742, -0.08717726027434908, 0.2114308064497126, -0.010335030066884304, 0.04046139657641091, -0.08493919368090698, -0.06359124229827148, 0.03930979563538845, -0.17277912596489528, -0.019526594920029745, -0.08712680667478247, -0.010039275376475235, 0.12242312693425496, 0.09058505974283773, 0.6093901915235389, 0.058439962232839926, -0.4709436778051787, 0.32110379896419156, -0.02797022039199095, 0.18489830751918404], [0.21857971630010747, -0.05192666867542844, -0.05329000668909974, 0.09845675964444824, -0.002546632095764033, -0.1091794597936576, -0.030469604223146995, 0.006091499292801335, -0.10973863004614197, 0.10527505810278309, -0.0976941547627128, 0.13083056290852718, 0.05187561494177107, 0.20627216905801044, 0.07532126604831753, -0.07406245558919514, -0.06546369083646104, 0.02398332942132074, 0.16492903477805002, 0.11864620791512104, -0.006955976381876384, -0.09924743549526298, 0.13989752641801298, 0.07662782918159323, 0.21857971630010747, -0.02068162750313779, 0.009905009407532275, -6.320890151246878e-05, -0.18577193748879908, -0.06584131190360949, -0.09475355697634309, -0.18684048635790132, -0.10371228564904782, -0.06780070599907327, -0.037204937378429996, -0.17748041024365038, 0.12149311063329586, 0.07414208233296979, -0.045778465072074136, -0.023102108444943637, -0.013643346009574925, 0.15540306260964362, 0.13714549098157017, -0.047599985506579054, -0.03767310239017692, -0.0035292646319875693, 0.14057092250948866, 0.07662782918159323, -0.06681266776662018, 0.14592711031575697, -0.1366814184583375, -0.0953400043258527, -0.12118364501440523, -0.09172823601235104], [-0.05412095301337113, -0.00801538767940881, 0.038992791216164606, -0.045958296945352306, -0.023240520145722105, 0.0969513042720956, -0.15361855185681741, 0.003464995240811926, -0.057578667766080095, -0.09701920317105524, 0.09812711196473305, 0.08503626503132011, -0.06496345759034564, -0.10441149756696447, -0.21954120359120416, -0.07171114591676057, -0.2218927630257679, -0.046357069607666376, 0.0824310201608545, -0.3520093490642453, 0.0016574847747344514, -0.015375111459084026, -0.05011523255703437, -0.06094596862970035, -0.05412095301337113, -0.06779894417864009, -0.02244045508957585, 0.07940865947682894, -0.053087765703298345, -0.0057592300511876094, -0.15230778491544858, -0.044597240870333794, -0.1651322585219224, -0.05449201444000362, 0.05327755165006158, -0.22081515131574952, 0.019100918723348907, 0.0496775034498265, 0.29537060472221877, -0.03070864539799934, -0.16368718647119185, 0.04372026149165096, 0.11981959622878233, -0.02551928851974509, 0.16510388278573912, -0.29826076822439224, -0.055216548398257584, -0.06094596862970035, 0.13856979093548702, 0.020249561719191678, 0.09997515486615083, -0.09857873525503358, -0.09599586983758811, -0.06918892282110198], [0.1440527621421718, -0.022866813429953784, 0.0022722651003149177, 0.020481301428849533, 0.11677090709087394, -0.1704327643736901, -0.06026390584556655, 0.15771182304121478, -0.32093220679371937, 0.030770895387948485, -0.06588253068356219, -0.16799320879452648, -0.2716098469280805, 0.1183503811217073, -0.03949216790200735, 0.027304607853285857, -0.11003604512817, 0.023396228371319275, 0.03831293682870715, 0.17635906639047233, 0.12458442916355283, -0.19961298103228453, -0.0023084336301138334, -0.06309928124563853, 0.1440527621421718, -0.030725335231822963, -0.08708966812650032, -0.09271700573462592, -0.004442385093066497, 0.05563885992714399, -0.030386785366901644, 0.28918918607259286, -0.12545039864360694, 0.001770741837638881, -0.09716090359622703, 0.0673908418779554, 0.08005369896416827, 0.15637028886659163, -0.028096163354667296, 0.06917264016792142, -0.09023824775441985, -0.19715322528450407, 0.09356386289031939, -0.13653048900803644, -0.043429754362986586, -0.013186264044589849, 0.04703991047968784, -0.06309928124563853, 0.020395214407269987, -0.05661547942724896, 0.07686940991062723, -0.031547922082110776, -0.11052982656194939, -0.289484292802802], [0.07886453372796007, -0.05181357878525833, -0.13031413607730646, 0.0008823014854131659, -0.02960457144794509, -0.302553256301585, 0.0443823070530671, -0.1412982666074471, -0.028041077358504987, 0.062020294909866956, 0.06223724398320064, 0.050648886911797114, -0.16827563861690487, 0.013591958986696127, -0.08276329743530479, -0.04982576218633699, -0.07110084994761402, -0.027621058801797018, 0.2598475484803139, -0.2642277180653465, 0.0357643724426235, -0.14187920243236302, -0.027024889162447593, 0.007147440894443252, 0.07886453372796007, -0.06284434341729246, 0.128608319517315, -0.11871933953649347, 0.09215652379304305, -0.10316623219755508, -0.00631083033354616, -0.04770563718941234, -0.16905983910332462, 0.00851424125040175, 0.0846070584940341, -0.0979035581117109, 0.014912692721168732, 0.007179624145948707, -0.04350526400418464, -0.0529123083336203, -0.006890778999288711, -0.0461226177528738, -0.06630781717891232, -0.13413325611924704, 0.008170385958721642, -0.11911610595850453, 0.010781690381994169, 0.007147440894443252, 0.03059880516043166, 0.10477440253516504, -0.05578020996802052, -0.11870920279021405, 0.014097069368451396, -0.14206992288899548], [0.019549952111113135, -0.08305672675658778, -0.023472762485011078, 0.10407945728127505, -0.04952311684472796, -0.12590303133579944, 0.029334212429815563, 0.043205791411408304, -0.2785628065290129, -0.034878119474499036, 0.04608963057173482, -0.20555011509910137, -0.3013588725156022, 0.08639025912732934, 0.09540593135414346, -0.06344239510538853, -0.1153208850241918, -0.02298727792732419, 0.047873777131741777, -0.08996034943549189, 0.0019148659543887867, -0.17726909875296093, -0.07573364755573142, -0.009179330952579624, 0.019549952111113135, -0.04773879496993035, -0.049626523915009706, -0.06415819683418723, 0.0474150808701884, -0.025013980080524287, 0.011522782667722185, -0.09093334699751689, -0.03838046650650022, 0.06577169147953903, 0.05664492961811423, 0.0030137122687171, -0.08770276356232713, 0.01386854129289565, 0.04466801589882021, 0.03620291403526565, -0.06024102533692141, -0.3049285943781452, 0.02847368703946081, -0.12916734591178455, 0.07344785768202604, -0.17403311244815098, -0.13006831640092542, -0.009179330952579624, -0.07308695051506287, 0.03474434791327871, -0.027209847479710714, -0.0987136555878339, -0.2470809169841815, -0.13145779782367045], [0.18951789965510327, -0.05773321238537052, 0.1770178965202121, 0.09843080585435986, -0.13815121231084257, -0.05265878214825182, -0.18254840713488807, -0.1057566302568775, 0.03484333239454268, 0.09255519130076119, 0.08984977375405523, -0.004076806515548639, 0.0683102493496437, -0.009530574053112674, -0.15529736751921525, -0.034860772553121235, 0.3421718635630689, 0.22499796075359582, 0.07524263438115711, -0.02259158566308672, 0.11654475358900372, -0.2579023571295447, 0.08763851659827877, 0.1105514168007217, 0.18951789965510327, -0.06954724546690555, 0.08202004278143006, -0.012250619460070503, -0.0316436049634807, -0.2172103991671912, -0.17652689156212573, -0.19846208389152128, -0.04710575386229328, -0.0678981079518367, 0.08552525511288686, 0.06021680361714148, 0.1198686917016932, 0.016890029623661568, 0.1671385194026016, -0.04966829284164581, 0.3051990398217905, 0.09721424845172545, 0.06518095513777579, -0.00881304217358772, -0.05651942727107523, -0.060593357861855116, 0.10543699221663548, 0.1105514168007217, 0.032995494161476235, 0.014248375600351292, 0.005362979522249484, 0.051077703216772005, 0.04222701394592973, -0.07767244196266918], [0.023452381369071327, -0.042686348227278986, -0.04660156916922442, -0.14358535663303804, 0.22853648389535303, -0.170351581394525, -0.04682216889475121, 0.023725142409224215, -0.05549211727533449, -0.16995575122109796, 0.04582707580138453, 0.030614953998554156, 0.26942074279743317, 0.017753161901915223, -0.07083922604206459, -0.0844000308436669, -0.13460510937031206, 0.15756854947267754, -0.04918311997836911, -0.12574954575001546, 0.2523708066029715, -0.39756307561282056, 0.02645217390249046, 0.016116846333553817, 0.023452381369071327, -0.058176587060866584, -0.006181227888143645, 0.03992910797010359, -0.13487215790374615, -0.08996689622998834, -0.04726924353037813, -0.06866244448518614, -0.11136019104187203, 0.04904226582007521, 0.06291092578621793, -0.08452865075114228, 0.17243429797610804, 0.023653040553410755, -0.04945922070324702, -0.053954010918948324, -0.12000292195269077, 0.13663176745457012, 0.01987647054667818, -0.10478723095937893, 0.05248640702153449, -0.15974697531335055, 0.024626669835475436, 0.016116846333553817, 0.0399631846994207, 0.008033335558752935, -0.04250876745869843, -0.020203422129249866, -0.06740504712555734, 0.0164639169077116]], "intercept": [-0.32989212720707467, -0.25649779451473415, 0.15369153736774724, 0.2846527748963043, 0.27813545141736745, 0.3373712542384871, 0.20435007623350632, -0.20044885077259966, -0.4333162719598729, -1.3699772876715532, -1.070446354816162, 0.3985076254196239, 0.3378404489044811, 0.3205822273130323, 0.36404091970144153, 0.272664009981679, 0.35698845111934174, 0.35175391034899317], "classes": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"], "C": 0.05, "W": 1.5, "entropy_ref": 0.5692304418233374, "max_text_tokens": 160, "tok_per_char": 0.19383936500423704, "train_rows": 2699, "source": "experiments/bench/ll_prefixB/L160", "prefix": "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>", "user_template": "Write a single paragraph of about {n_words} words, with no title or headings.", "prefix_rows": 30, "train_changed_in_sample": 0.15561319007039645}''',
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
