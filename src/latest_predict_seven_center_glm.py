"""Name That LLM: the seven-member blend with the pair-centred head, followed by the GLM likelihood stage of the
public 0.702 notebook. A test of what that stage brings on the public LB; it has NO local CV number (see below).

What runs, in order:
  1. Checks of the stage's inputs (the 25 model segments with their exact sizes, the scoring tool and its CUDA
     libraries, both tokenizers on three test passages). A failure stops the notebook before anything slow.
  2. Our seven-member blend, unchanged: the text of src/latest_predict_seven_center.py is embedded below (BLEND_SRC,
     byte for byte), written to a file and run as a separate process, so that both GPUs are completely free when it
     ends. It writes submission.parquet as before and, new, its final scores (blend + head) to an .npz file.
  3. The GLM likelihood stage: the test passages are ranked by the probability our blend gives to glm-5.3 +
     glm-5.3-flash; the top ones (at most 15% of the test and 90,000 token positions) are scored, first 160 tokens,
     under the real open-weight GLM-5.3-Flash and GLM-5.3 (3-bit GGUF layer segments streamed one at a time by
     ntl-segrun, a patched llama.cpp). About 55 likelihood features per passage (log-probability, entropy and rank
     of the true token) go through a fitted 18-class logistic regression whose log-probabilities are added to our
     scores for those passages (weight 1 after matching the sharpness of our scores to the stage's reference
     entropy). submission.parquet is rewritten with the new argmax.
  4. A final check of submission.parquet, and how many labels the stage changed.

Not ours: the stage's four Python files, the fitted head (ll_model.json) and the segment list are copied unchanged
from the public notebook "0.702 | Neural Stylometry & Likelihood Attribution" (rishabhbafnaiiitd, script version
374084508, Apache 2.0; cells "segio.py", "features.py", "run_pipeline.py", "v1_stage.py", "ll_model.json" and the
cell that lists the segments). Per that notebook's credits the stage, ntl-segrun and its training notebook are by
José Padilla (estopadilla), the segment GGUFs by jamesliebel, the open weights by Z.ai.

No CV: the head was fitted by its authors on all of train.csv, so it cannot be scored on our folds. Their own claim
is +0.03 on their out-of-fold predictions. The only measure here is the public LB against 0.644 (the same script
without the stage; resubmission noise +/-0.009).

If the stage fails (a missing input, the tool crashing, or its own guard: more than 25% of all labels changed), the
notebook FAILS on purpose: a silent fall-back to the blend would score about 0.644 and read as "the stage brings
nothing". The one accepted fall-back is a test set too small to select 50 passages (the commit run, 3 rows): the
stage then leaves the blend's submission in place and says so.

Kaggle: GPU T4 x2, internet off. Inputs = those of the seven-member notebook (listed in BLEND_SRC's own header), plus
  - NEW: dataset jamesliebel/glm53-iq3xxs-segs-a-mirror   (GLM-5.3 segments 00-09, 145 GB)
  - NEW: dataset jamesliebel/glm53-iq3xxs-segs-b-mirror   (GLM-5.3 segments 10-18, 133 GB)
  - NEW: dataset jamesliebel/glm53-flash-iq3xxs-segs-mirror   (GLM-5.3-Flash segments 00-05, 118 GB)
  - NEW: the output of the notebook estopadilla/ntl-glm-likelihood-train (Add Input -> Notebooks): its ntl-bin
    folder holds ntl-segrun and lib/libcublas.so.13, lib/libcublasLt.so.13, lib/libcudart.so.13.
Run time: the blend (about 3.5 h) + the stage (by its authors' figures about 53 min fixed + 0.031 s per token, at
most about 1.7 h).

Env overrides (tests): NTL_INPUT_ROOT (default /kaggle/input), NTL_TEMP (default /kaggle/temp), NTL_OUT,
NTL_DATA_DIR, NTL_SKIP_BLEND=1 (the scores file and the submission already exist), NTL_GLM_PIPELINE (a stand-in for
run_pipeline.py). Every NTL_* variable is passed on to the blend.
"""
import json, os, shutil, subprocess, sys, time
import numpy as np, pandas as pd

ON_KAGGLE = os.path.isdir('/kaggle/input')
INPUT_ROOT = os.environ.get('NTL_INPUT_ROOT', '/kaggle/input')
TEMP = os.environ.get('NTL_TEMP', '/kaggle/temp' if ON_KAGGLE else 'glm_stage_tmp')
OUT = os.environ.get('NTL_OUT', '/kaggle/working/submission.parquet' if ON_KAGGLE else 'submission.parquet')
SCORES = os.path.join(TEMP, 'final-logits.npz')
STAGE_DIR, STAGE_OUT, STAGE_BIN = os.path.join(TEMP, 'v1'), os.path.join(os.path.dirname(os.path.abspath(OUT)), 'v1'), os.path.join(TEMP, 'v1-bin')
LIBS = ('libcublas.so.13', 'libcublasLt.so.13', 'libcudart.so.13')
MIN_TEXTS = 50  # the stage's own --min-texts default: below it the blend's submission is kept

# segment file -> exact size in bytes (the 0.702 notebook's pinned list)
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

# ---------------------------------------------------------------- our blend: src/latest_predict_seven_center.py, unchanged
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
WEIGHTS = {'qwen8b': 0.249, 'glm': 0.101, 'svm': 0.242, 'llama': 0.073, 'danube': 0.089, 'gemma': 0.125, 'mistral': 0.120}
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

# ---------------------------------------------------------------- the stage's files, unchanged from the 0.702 notebook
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
'run_pipeline.py': r'''"""Score text likelihood by streaming each model segment once per state chunk."""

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


def run(cmd, log, on_ready=None):
    """Run one ntl-segrun call; on_ready() is called when it prints "context ready" (the model is loaded)."""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    lines = []
    for line in p.stdout:
        lines.append(line)
        if on_ready is not None and 'context ready' in line:
            on_ready()
            on_ready = None
    p.wait()
    out = ''.join(lines)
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
    ap.add_argument('--segs', required=True, help='JSON list of the pinned segment paths')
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
    ap.add_argument('--pack', action='store_true', help='sort by length and pack padded decodes (ntl-segrun --pack)')
    ap.add_argument('--ubatch-div', type=int, default=1, help='n_ubatch = n_batch / P (pipeline parallel on 2 GPUs)')
    ap.add_argument('--prefetch', action='store_true', help='read the next segment while the current one computes')
    ap.add_argument('--prefetch-after', default='', help='with --prefetch: file to read during the last segment')
    a = ap.parse_args()
    main_run(a)


def main_run(a):

    t_start = time.time()

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    log = os.path.join(a.out, f'{a.tag}_run.log')
    segrun = os.path.join(a.bin, 'ntl-segrun')

    segs = sorted(json.loads(a.segs), key=lambda p: seg_index(p)[0])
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
              'pack': a.pack, 'ubatch_div': a.ubatch_div}
    all_scores = [None] * len(seqs)
    st = os.path.join(a.work, f'{a.tag}_state.bin')
    done = 0
    for ci, idx in enumerate(chunks):
        ctk = os.path.join(a.work, f'{a.tag}_tok_c{ci}.bin')
        segio.write_tokens(ctk, [seqs[i] for i in idx])
        sc = os.path.join(a.work, f'{a.tag}_scores_c{ci}.bin')
        seg_t = []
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
                nxt = (segs[k + 1] if k + 1 < n_seg else segs[0] if ci + 1 < len(chunks) else a.prefetch_after)
                ready = (lambda f=nxt: prefetch(f)) if a.prefetch and nxt else None
                try:
                    dt = run(cmd, log, on_ready=ready)
                    break
                except EarlyFailure:
                    # nothing written yet (the input state is intact): retry with half the texts per decode
                    if a.seq_batch == 1:
                        raise
                    a.seq_batch //= 2
                    timing['seq_batch_reduced_to'] = a.seq_batch
                    print(f'[{a.tag}] segment {k+1} failed before writing: retrying with seq-batch {a.seq_batch}', flush=True)
            seg_t.append(dt)
            print(f'[{a.tag}] chunk {ci+1}/{len(chunks)} segment {k+1}/{n_seg} {os.path.basename(p)}: {dt:.0f} s '
                  f'(total {time.time()-t_start:.0f} s)', flush=True)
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
'v1_stage.py': r'''"""Rank by GLM probability and add two-model likelihood evidence on selected texts."""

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
    ap.add_argument('--pack', action='store_true')
    ap.add_argument('--ubatch-div', type=int, default=1)
    ap.add_argument('--seq-batch', type=int, default=8)
    ap.add_argument('--max-text-tokens', type=int, default=0,
                    help='0 = the cut the member was trained with (model max_text_tokens); any other value must match it')
    ap.add_argument('--select-classes', default='glm-5.3,glm-5.3-flash',
                    help='texts are scored in decreasing order of the S10 probability of these classes')
    ap.add_argument('--max-cover', type=float, default=0.15, help='at most this fraction of the test is scored')
    ap.add_argument('--min-texts', type=int, default=50, help='fewer texts than this fit: keep S10')
    ap.add_argument('--prefetch', action='store_true', help='run_pipeline --prefetch (page-cache warm-up of segments)')
    ap.add_argument('--max-changed', type=float, default=0.25,
                    help='sanity guard: the blend changes ~11%% of the predictions on train OOF (W=1); far more means '
                         'something is broken (e.g. features unlike train): fail instead of submitting it')
    a = ap.parse_args()

    t0 = time.monotonic()
    rep = {'status': 'started'}
    out_report = Path(a.report)

    def save(**kw):
        rep.update(kw)
        out_report.write_text(json.dumps(rep, indent=1))
        print('V1', json.dumps({k: v for k, v in kw.items() if not isinstance(v, dict)}), flush=True)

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

    # Bound work before starting, below the measured 160k-token pass.
    tpc = model.get('tok_per_char', 0.235)
    rows_i = np.minimum(frame.text.str.len().to_numpy() * tpc * 1.05, a.max_text_tokens) + 13
    cum = np.cumsum(rows_i[order])
    n_sel = min(int((cum <= 90000).sum()), int(a.max_cover * len(ids)))
    save(status='selected', n_texts=len(ids), n_selected=n_sel,
         estimated_token_rows=int(cum[n_sel-1]) if n_sel else 0)
    if n_sel < a.min_texts:
        np.savez(Path(a.outdir)/'post-glm.npz', ids=np.asarray(ids), labels=np.asarray(labels), logits=zl)
        save(status='fallback_s10', reason='Insufficient selected texts')
        return
    sel = np.sort(order[:n_sel])
    sel_ids = [ids[i] for i in sel]

    Path(a.work).mkdir(parents=True, exist_ok=True)
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    times = {}
    for tag, segs in (('flash', a.flash_segs), ('glm53', a.glm53_segs)):
        query = Path(a.work) / f'v1_query_{tag}.csv'
        frame.iloc[sel][['id', 'text']].to_csv(query, index=False)
        cmd = [sys.executable, a.pipeline, '--bin', a.bin, '--segs', segs, '--csv', str(query), '--out', a.outdir,
               '--tag', tag, '--work', str(Path(a.work) / 'state'), '--seq-batch', str(a.seq_batch),
               '--state-dtype', 'auto', '--max-text-tokens', str(a.max_text_tokens), '--prefix', PREFIX]
        if a.pack:
            cmd.append('--pack')
        if a.ubatch_div > 1:
            cmd += ['--ubatch-div', str(a.ubatch_div)]
        if a.prefetch:
            cmd.append('--prefetch')
            if tag == 'flash':
                cmd += ['--prefetch-after', json.loads(a.glm53_segs)[0]]
        t = time.monotonic()
        with open(Path(a.outdir) / f'{tag}_pipeline.txt', 'w') as log:
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        times[tag] = time.monotonic() - t
        if code != 0:
            raise RuntimeError(f'V1 {tag} pipeline failed with exit code {code}; see {tag}_pipeline.txt')
        save(status=f'{tag}_done', times=times)

    feats = {t: pd.read_csv(Path(a.outdir) / f'{t}_features.csv', dtype={'id': str}).set_index('id')
             for t in ('flash', 'glm53')}
    for t, f in feats.items():
        assert set(sel_ids) <= set(f.index), f'{t}: features missing for some texts'
        feats[t] = f.loc[sel_ids]
    ll = member_logp(model, feats, sel_ids)[:, [model['classes'].index(c) for c in labels]]

    tp = match_temperature(zl, model['entropy_ref'])
    w = model['W'] / tp
    before = zl.argmax(1)
    post_ll = zl.copy()
    post_ll[sel] += w * ll
    after = post_ll.argmax(1)
    np.savez(Path(a.outdir)/'post-glm.npz', ids=np.asarray(ids), labels=np.asarray(labels), logits=post_ll)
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
'll_model.json': r'''{"format": "ntl-v1-ll-model-1", "features": ["flash:n_tok", "flash:lp_mean", "flash:lp_std", "flash:lp_q05", "flash:lp_q10", "flash:lp_q25", "flash:lp_q50", "flash:lp_q75", "flash:lp_q90", "flash:lp_min", "flash:ent_mean", "flash:ent_std", "flash:fdg", "flash:surprise_mean", "flash:z_mean", "flash:logrank_mean", "flash:top1", "flash:top5", "flash:top20", "flash:rank_ge100", "flash:lp_mean_first", "flash:lp_mean_second", "flash:bpc", "flash:tok_per_char", "glm53:n_tok", "glm53:lp_mean", "glm53:lp_std", "glm53:lp_q05", "glm53:lp_q10", "glm53:lp_q25", "glm53:lp_q50", "glm53:lp_q75", "glm53:lp_q90", "glm53:lp_min", "glm53:ent_mean", "glm53:ent_std", "glm53:fdg", "glm53:surprise_mean", "glm53:z_mean", "glm53:logrank_mean", "glm53:top1", "glm53:top5", "glm53:top20", "glm53:rank_ge100", "glm53:lp_mean_first", "glm53:lp_mean_second", "glm53:bpc", "glm53:tok_per_char", "d:lp_mean", "d:lp_q50", "d:ent_mean", "d:top1", "d:logrank_mean", "d:fdg"], "diff_features": ["lp_mean", "lp_q50", "ent_mean", "top1", "logrank_mean", "fdg"], "mean": [121.38532789922193, -2.7803846505372083, 3.097825097087325, -9.037813317417966, -7.333253962996272, -4.376777090907936, -1.6158449170146885, -0.30363898588225063, -0.03409017864621625, -13.478645561447228, 1.6547750254399232, 1.241843176512571, -6.6471115795172695, 1.1256096250972856, -0.6509554042356471, 1.314347139907373, 0.45188089629737493, 0.7099387436903867, 0.8417969355641189, 0.06987658387522303, -2.9887337676830588, -2.573760688804061, 0.7122438537480235, 0.17556811209707204, 121.38532789922193, -2.812101332697135, 3.0687895181142895, -8.975851290090828, -7.287101179849398, -4.418885495672406, -1.7056639001032916, -0.3376782801735176, -0.0392805059912824, -13.361867175008598, 1.8394780051200452, 1.3843021665605892, -5.501231789836153, 0.9726233275770891, -0.5569220074723701, 1.3681972075472397, 0.4471236599702501, 0.7007655834496941, 0.8339825162661187, 0.07560197108786391, -3.026507322164044, -2.5995706754525263, 0.7196566479854759, 0.17556811209707204, 0.03171668215992607, 0.08981898308860324, -0.18470297968012234, 0.004757236327124889, -0.05385006763986662, -1.145879789681117], "scale": [38.592979005558206, 0.5988023434785398, 0.3880666202313587, 1.2651451190799916, 1.245037603437369, 1.1240408839035936, 0.6848026605381858, 0.25756256241253866, 0.06412675345221755, 1.8794767077860175, 0.36873250713136524, 0.15963580740408476, 1.9640795929663162, 0.3465082108844926, 0.20448646067471712, 0.3620435087818863, 0.07959753720287464, 0.08339241874766047, 0.06710865822483786, 0.04139980210192376, 0.6895990966172538, 0.6348438311759198, 0.22707099654607205, 0.03392095256315838, 38.592979005558206, 0.6132050679231041, 0.4198763557915873, 1.38380805397124, 1.293859968160405, 1.0976572767828576, 0.7001444609437095, 0.27757737066080584, 0.06946829639443497, 1.9848421277855721, 0.40314974548105265, 0.16199908419501954, 2.030416672130051, 0.3736486993572914, 0.2893104289558502, 0.3808710393692196, 0.07780374596108659, 0.08320120953109782, 0.06873486075940839, 0.04453472095126764, 0.683807700183431, 0.717116655469136, 0.227680935297412, 0.03392095256315838, 0.32824260283744167, 0.380842200659128, 0.16093052162576027, 0.04337485325968618, 0.19200436145002478, 1.905887391985024], "coef": [[-0.06940070984026342, 0.10218803384155796, -0.10449556855818597, 0.050833713834707965, 0.029471256014503972, 0.2064236683807975, 0.04152579751342489, 0.10011151220408283, 0.06306650783398199, -0.06936550215146765, -0.20170334599159198, 0.0954098067129377, 0.25076826774931626, 0.038048582718493366, 0.0879875745425837, -0.01064770820488679, 0.026355787373272443, 0.1555551371749171, -0.0030870961342364103, 0.12333655514417023, -0.00909000653998989, 0.20242430308752002, 0.050668049306142354, 0.1735736815897637, -0.06940070984026342, 0.06039048607922554, -0.01748078949745143, -0.096050689650006, 0.07428775540638542, 0.10537131205429756, 0.09679734622260205, 0.07487116240977784, 0.141187047357883, -0.15242982747242814, -0.1454710602515456, -0.0627652679699293, 0.1253205177584775, 0.05784810393914934, 0.038311684463502936, 0.028481601375793166, -0.007121847913253451, 0.04922507355464619, -0.01645753290921352, -0.04835848239392935, 0.1206508905697725, -0.010202341557182824, 0.09099733283110376, 0.1735736815897637, 0.07360008058927336, -0.10328463890179257, -0.09773136500216231, 0.06114054601854305, -0.07657508739304277, 0.12491607302423098], [-0.27308200885772593, 0.07526189078809645, -0.131437915642093, 0.04632654763218192, 0.06021011896099205, -0.08068057411102672, 0.07112555467757038, 0.14749293795227192, 0.021988054343681666, -0.05325697085563757, -0.14677512788642086, 0.12930422217682308, -0.028357798855977733, 0.02612857077307902, 0.08910527771044773, -0.09499200887006208, 0.10488026378691331, 0.1461102402041511, 0.06374997892549883, -0.11962192435079316, -0.2357636362704654, 0.39499817742560067, -0.08919275563465683, 0.057262121592808225, -0.27308200885772593, 0.03829509716544983, 0.000957115127064535, -0.17390586339384212, -0.11758339155240273, 0.15184750074263226, 0.04957822465742139, -0.11987325773366131, 0.04934309145576599, -0.14173876858057127, -0.08502829250285676, -0.06351754015466908, 0.07625524754583801, 0.028894485224554557, 0.03255504948781556, -0.027649221572406308, 0.12957942590859553, 0.1861574962571462, 0.14119925310670525, -0.02424730826538737, 0.05606734163902229, 0.012923715468210133, -0.07666212003081248, 0.057262121592808225, 0.06575700025985277, 0.03674763372839612, -0.12329312182938595, -0.03996679887700924, -0.12427036687776219, -0.11046135300243268], [-0.038003372519655874, 0.054385446379199294, -0.10748455153802167, 0.0823558304435, -0.1358783126794774, 0.03432575849173638, 0.12596508791732736, -0.1574865162396906, -0.08668389060268653, 0.00520515123528877, -0.01671192963065932, -0.057084161253563, 0.061060089240904204, -0.07619992889599002, 0.013524216064757264, -0.09223787726621702, -0.03953662735360317, 0.20781529943759902, 0.08410025645093487, -0.0905404756524612, -0.05193249499098788, 0.16358925858517875, 0.05652905888071671, 0.03210405075524166, -0.038003372519655874, 0.04511501669548815, 0.07185279441937975, -0.06706614857985749, -0.0053482165985838685, 0.11338734399096616, 0.06286517391175177, 0.0257639416542483, -0.1722455695857165, -0.17286526353947448, -0.013612154424763729, 0.200912282350288, -0.04944622127359967, -0.05935259596370297, 0.04337316670376969, -0.031186571147161116, 0.0018567452275227779, 0.034407075949474474, 0.2657267286041039, -0.06101832524897019, 0.03920539915498692, 0.041360976986450824, 0.033737315352691845, 0.03210405075524166, 0.014932174627891384, 0.11092920891387523, -0.004191219372867686, -0.07588451956125648, -0.11206028237266398, 0.11560142965269285], [0.1332680928665223, 0.06737936014359873, 0.11751460397045753, 0.04200945835327355, 0.0041718039273808075, 0.16755111759632665, 0.17592958523611485, -0.09032607866848898, 0.024213697063074302, 0.04108580930437467, -0.09864893900712433, 0.2643550964092003, 0.1537267381333343, -0.01146249360148421, 0.19786744019489266, -0.037473191969560345, -0.12052856326691441, 0.18674130452721513, 0.08082209891694721, 0.01699125804310564, -0.19152765386592768, 0.3268084527757364, 0.07029665010273466, 0.14515547279640426, 0.1332680928665223, 0.03961144039534334, 0.05428064980859709, 0.08667627143208023, -0.0753148867651708, 0.020261648377351216, 0.0741688009558052, -0.00822924253844778, -0.18396913163569492, -0.0981451447770254, -0.06176695853222269, 0.15376912376276228, -0.017640482127336904, 0.0016362899544342248, -0.04425782711057732, -0.019296463061803933, -0.07414325364320061, 0.2542743816072348, 0.12937914360677347, 0.19845575921096412, 0.027296110609397718, 0.03384119153802916, 0.015007043973892464, 0.14515547279640426, 0.04891803385395669, 0.17999101138054116, -0.07129621453178196, -0.08818828514674121, -0.03238187880974811, 0.1772135540101047], [-0.05871006424487397, 0.03934862307041067, 0.03223638687048614, 0.1104527141730722, 0.07969179255215743, -0.03595630334327365, -0.038890287992255225, -0.03953068069735346, 0.04405072942206329, 0.02493228504571338, -0.13715980997812535, -0.04107359440390849, 0.14311524721671817, 0.07795842076794328, 0.09683736979335766, 0.026031254957282583, 0.010854263059164506, 0.18876735415611642, 0.15458218123598627, 0.21307213375045253, -0.0784846515059209, 0.16995946739876885, 0.05205149360022238, -0.08547137782605171, -0.05871006424487397, 0.05080816948302928, 0.004177649584047623, -0.10493103171854404, 0.11621843436634965, 0.1927734359279376, -0.07648830427493346, -0.01825451349945741, -0.13234210560728146, 0.031126293774556116, -0.08658176496522903, 0.07174118635716459, -0.017039872201999345, 0.010035066351341647, -0.0006470842124612798, 0.08974680675641947, 0.045023005180355624, 0.016797215477211528, 0.11115705267464769, -0.03600938238829063, -0.12259408683417045, 0.20986734728069797, 0.04753118040252267, -0.08547137782605171, -0.023134654813332416, 0.07068725533117698, -0.0973703679299773, -0.06084137815973197, -0.12894244953440576, 0.1656382105460042], [-0.0020672197228700077, -0.0461165239127655, 0.1190674711482114, -0.10358001420519292, -0.1710210871871977, -0.012622979946681021, 0.14781740691139011, -0.08008406923725495, -0.03036067588561329, 0.11106265999088251, 0.09062302204311332, -0.041304254181566434, -0.10099936050108077, -0.016741223865727742, -0.034349923955211435, 0.05905198150311783, -0.12841996359976052, -0.006816378618359575, -0.15544053812106495, 0.04395702413769389, 0.19769618239277506, -0.2966171553640023, -0.09867288676123652, -0.11428283941347525, -0.0020672197228700077, -0.028922562223976163, 0.09180243632444114, -0.19916767112936065, -0.07902514571765026, 0.017546630281493163, 0.17590638271304262, 0.06485206450715884, 0.16419783152572304, 0.03444962795313122, 0.09135670336136886, -0.09816087593685417, 0.1751056249335141, -0.05110407184048911, 0.12303238062128433, 0.052859276528582924, -0.05254263208860943, 0.07074642797960247, -0.044199813092150354, 0.16157993587443203, 0.0893334711830491, -0.13203177334291355, -0.1035982418123032, -0.11428283941347525, -0.030097314527685336, -0.05759373813207704, -0.021218955558267125, -0.1414160226514413, 0.00649370140735074, -0.2906300579147391], [-0.07260377957217772, -0.05650091927625106, 0.11217872045161677, -0.10265186387461087, -0.030915847305801925, -0.2688439911388818, -0.003907658325077459, -0.05001205460029712, 0.060312404551677384, 0.06266031169322407, 0.09971196839578211, 0.08160903468685606, -0.27001952073488306, -0.008467797108701791, -0.09734634724477692, 0.013162805409444407, 0.052138146754254384, -0.014946408561363556, -0.12341813067976565, -0.042860953186471464, -0.07357594240725203, -0.03165599777423161, -0.1602248307510553, -0.10095736961101835, -0.07260377957217772, -0.02163750358911075, -0.01929858577707289, 0.24015792333068633, -0.09788579091417861, -0.23046090270867703, 0.023412257702746745, 0.11543316621332404, 0.049778513451586, 0.009665109566784406, 0.08487500684730732, 0.013526254441546554, -0.08999764467904896, -0.056066328040701593, -0.1373668051983376, 0.04966633188442922, 0.09726291381816217, -0.24047004971641048, -0.06864374367471361, -0.012859911560588662, 0.2732503174571404, -0.29580505465698537, -0.08519464580238523, -0.10095736961101835, -0.06265078279143543, -0.05006781636397164, 0.015843524669079664, -0.07878645586932338, -0.073701238262309, -0.1823859655250203], [-0.034804455874000655, -0.13371156410191423, 0.017847144226947873, 0.17768912678933516, -0.022165239768046168, -0.16644343630050384, -0.044102756193569466, 0.013863600716955986, 0.24629215520638517, 0.07231345751727339, 0.04182379184976722, 0.15507498413789927, -0.3345616290500546, 0.1865612538960915, -0.2082643834703499, 0.04324391656423562, 0.03242335524204204, 0.010836317031011511, -0.03819435673678314, 0.07900218368240543, -0.09040481443098966, -0.1624718393968381, -0.07321782308211877, -0.23472111366422257, -0.034804455874000655, -0.03495985001766463, 0.030134906703507693, 0.07018608619455759, 0.0025186860241051758, -0.29562812211320266, -0.02191690560347659, 0.06514698250336015, 0.3015638485369947, 0.1715013310858658, 0.0009161777165890526, 0.10557613417286106, -0.21504601912283094, 0.056385049453255426, 0.16137042789049133, 0.054304112027858085, 0.0014028178126831606, -0.155975837868277, -0.17666143601792492, 0.16024834418772357, -0.04039328112926558, -0.028327997404016418, -0.13528622002192886, -0.23472111366422257, -0.17861557342932427, -0.03901008001059355, 0.09353374773898236, 0.05698404855907676, -0.026180052711949623, -0.1156797860313033], [-0.11186816598726078, -0.05329813715113244, -0.026357848194808287, -0.13452445891484247, -0.1502738920623752, -0.1538622998800485, 0.06137069703541959, -0.04662756848333584, 0.13304983903181675, 0.23067198332017794, 0.03659530272608114, 0.3251717441881989, -0.4527533963412981, 0.05316229493869135, -0.0008804180243000996, 0.05671431577803973, 0.11089742594473516, -0.27179530315610256, -0.24064720277873577, 0.16173609258471142, -0.001553204136518404, -0.1004336726757443, -0.10188943586681477, -0.15717637848766927, -0.11186816598726078, 0.012153089427818755, 0.03944969255781264, 0.06588677982917522, -0.004640243423334967, 0.008052550930425112, 0.08316106841542738, 0.013582132267034855, 0.14309706207503697, 0.07963221100994722, -0.008671033916837913, 0.18384629929203342, -0.3287556474519791, -0.010589119989541738, -0.12149895748537101, 0.10191016617352065, 0.08165595058703834, -0.27643645600152655, -0.2650302265728774, -0.025858578612462265, -0.016554804589201163, 0.0370914295934426, -0.1573916091021613, -0.15717637848766927, -0.11993380846025095, -0.042531906338767224, 0.10557104189072898, 0.05703819069639486, -0.09521440498689737, -0.11634095471180392], [0.004413955757619904, -0.06037617646141136, 0.14325875244835803, -0.15297162613061346, 0.1160806326260341, 0.09377882796517237, -0.094141557100761, 0.03303492152856712, -0.057867345187059285, -0.0670852829085587, 0.026553479544434096, -0.05261766720252924, 0.19008209230817044, 0.07607976966142976, 0.23116480413385385, 0.12689407697143298, 0.008741011735136842, -0.19586931539340646, -0.03541851167821635, -0.09809725594426419, -0.01829050181165831, -0.09384371451424485, 0.1301503746003017, 0.12985935195845968, 0.004413955757619904, 0.1661654589626142, -0.08348260848970304, 0.047118910764631254, 0.24100838721258958, 0.27878572213202313, -0.036913750139817104, 0.24426924949973491, 0.08089170561177429, 0.09539125580938197, -0.14576438306905146, 0.15807669468501043, 0.4489297159284768, -0.11542560616252082, 0.11690360005778767, -0.020709679890642842, 0.11535081301503311, 0.3068360883686124, -0.041077669568682064, 0.09713467664806659, -0.07358356292747148, 0.3553893521937178, -0.011303068440765854, 0.12985935195845968, -0.42056362066254066, -0.10141583839687285, 0.42599753190011125, -0.1908700946117736, 0.28035245537555203, -0.2823766102909395], [0.021453169103888243, 0.16234743944269892, -0.1302779945722615, 0.11286520819120713, 0.07484239976969263, 0.24974169587108316, 0.04120396235249916, 0.10089230223401902, 0.06859747523699285, -0.008071636886205621, -0.09591117747604029, 0.16341371401285, 0.4992453620858775, -0.17849059941608028, 0.03343847415696943, -0.08180794520128852, -0.0031940730360464384, 0.3090934644830715, 0.10378554742860795, 0.19637191878830662, 0.11513258483667944, 0.1821003633570029, 0.026566266933552705, 0.10755928638533549, 0.021453169103888243, 0.010320417870782698, 0.057312421354772665, 0.043111412271658614, -0.028491979743118224, 0.03141442169961865, 0.04840085123746539, 0.05663663313799844, 0.04187111782321304, 0.08132620327207232, 0.03372335607171432, -0.02729773983036252, 0.16086610191063794, -0.05332306787845864, 0.02734393981914687, -0.09883534219423853, -0.15586741449825975, -0.11778483493273277, -0.14557708234740233, -0.20460057871941342, -0.03505348461496612, 0.05247789601111855, 0.14474956333856984, 0.10755928638533549, 0.27688512663784237, -0.014890694480156163, -0.3042376974555391, 0.27372607586325903, 0.04179844624576484, 0.3431117782750726], [0.16531381941560475, -0.037083191011983214, 0.08628187415422098, 0.06672280122226679, 0.009961414945704886, 0.022122823048570186, -0.09424987740449534, -0.10944651427674883, -0.07425002303462881, 0.09384590019293126, -0.05775747585715538, -0.2191655375270085, 0.03568633197301756, 0.12554554031773654, 0.028070847042794663, 0.010508805391497168, 0.16825550859336064, -0.023258507886188474, 0.03114888125289252, 0.10055401138175822, -0.04382198296452898, -0.01944743519394531, 0.16085213344036056, 0.06863140167272308, 0.16531381941560475, -0.06974165059519931, 0.010092590753569367, -0.06482533905446734, 0.060083439138573176, -0.013484040834640523, -0.10079061664341647, -0.002112522709807648, -0.14152619221828577, -0.11156783513542529, -0.0005088300858398403, -0.0214009366719473, 0.003122302909437815, 0.11500392851309801, 0.008653651129456796, -0.02782995485971409, 0.09772892766337775, 0.00816625791373644, 0.13630292819901615, -0.0893342116377528, -0.14866734997260456, 0.020684287797757727, 0.18682127922662367, 0.06863140167272308, 0.06263791394209435, 0.01582131692749479, -0.13106229909474543, 0.1334655222743604, 0.0750205281863382, 0.033449626017445055], [0.0327426911422868, -0.04158173829273587, -0.0842499564926695, -0.03485549275907791, 0.15259511906557532, 0.0026720322740353174, -0.11571740845821374, 0.025777418456819034, 0.03437208302655565, -0.060596845033285635, 0.16233150309227115, -0.1708277724640674, 0.06479298470071711, -0.10088551638295175, -0.17493089209627466, -0.04183365154052118, -0.05932880526406804, -0.23055066976175392, 0.04793742214277917, -0.16035621344528844, -0.0003967313105844369, -0.07399582084124565, -0.014802338795916956, -0.059823778666229864, 0.0327426911422868, -0.05826686262858003, -0.06996626147851845, 0.057765807229963, -0.08416247701500662, 0.06620642346381321, -0.17626967386173917, -0.025771456912727333, -0.0651770545503517, 0.1080104181490452, 0.13794019776214062, -0.10341144214874591, 0.01495136106322667, -0.05320778634526337, -0.1840271183456907, -0.023875112234029144, -0.06293876825437329, -0.10162734564886795, 0.1218254529800166, 0.016473464092182612, 0.002544434305153032, -0.09972677766653266, -0.08571584465964088, -0.059823778666229864, 0.03299478198930387, 0.1159814918815069, 0.026386209771182906, 0.004021803857497531, -0.03152148800970293, 0.05084302810950505], [-0.02687962396141555, 0.0009116301333238196, 0.02137251267020715, -0.018768130929337174, 0.14089400255998918, 0.009034779550125749, -0.002942046423951715, 0.15992929930438637, -0.1758830730857085, -0.19686867914438141, -0.04523687150983157, -0.2142550250952029, -0.19469803543753653, 0.04656287579793585, -0.03863143549204249, 0.08116007398659333, -0.03087821123034445, -0.0833369297933882, -0.15736296848586084, -0.017299667694590695, 0.04153804430753591, -0.04035066587139467, 0.026997597002693777, -0.07446521807383034, -0.02687962396141555, -0.019379324256419885, -0.11365170239630687, 0.06896901512984155, -0.08324106603357657, -0.07091024622601741, -0.00764006003218497, 0.06911342295379835, -0.18852568924505395, 0.034830068731558826, -0.06680818400564222, -0.06960936121256224, -0.12633120552102525, 0.10388689239827939, 0.07105203357499246, 0.1073210042901282, -0.014464311865106797, -0.06668014359512082, -0.073221743593955, -0.03795944521891064, 0.007512785450648874, -0.04129367397920023, 0.01931256766959445, -0.07446521807383034, 0.03786646218296451, 0.00875539656186156, 0.06371319267311147, -0.030719456578526087, -0.05985272628307961, -0.0660571305643595], [0.04343487478479568, -0.049802433497836314, -0.03441816675546406, -0.0650279842424463, -0.04021324561186038, 0.04737555198640511, -0.15267730665005103, 0.012190179913465897, -0.02746304805730228, -0.07943611779906963, 0.09163021488590527, -0.1365730013594493, -0.06401170090112644, -0.011443379550243776, -0.061134677717274606, -0.049718086628978746, 0.0653865489804156, -0.11106721112922453, 0.034234678530664336, -0.13688873741533425, 0.07534179567254642, -0.17294882858946972, -0.010509300974618092, -0.001307186963315139, 0.04343487478479568, -0.07216031073451132, 0.024277375697254626, 0.09109284893203662, -0.031751063600452434, -0.062116290320087746, -0.11020105665139436, -0.07076301104486239, -0.09435213463843119, -0.034756388043358045, 0.13254722332013458, -0.23213382763342286, -0.021701626460231382, -0.024588098704016056, -0.18543646269887568, -0.10511010810407784, 0.021118592146499315, -0.16244956154755114, 0.11553663043634903, -0.13559084035140018, -0.14272146983652448, 0.013378828635627577, 0.03771889788517132, -0.001307186963315139, 0.043953022036614366, -0.07193836803202247, -0.12209828367772851, 0.08210984980839903, 0.11475408903390331, -0.04284656670545583], [-0.042270471812587036, 0.012323294315463139, -0.12264634106412328, 0.0008986683594727319, -0.16607113744034968, -0.1186677414578119, 0.04350468657997569, 0.10733132706113521, -0.13258774882778648, -0.01641008097695138, -0.03307278794210514, -0.024197066491384617, -0.25815972445783086, 0.013898067488641815, 0.019393089357308654, -0.020442632362700098, -0.2816308597829322, -0.15663047919477052, 0.015825782958223577, -0.06509318412300605, 0.0845045044854501, -0.07803661799737274, -0.11973104762076213, -0.0064434508188333135, -0.042270471812587036, 0.009732709980774766, -0.08662018695830567, -0.0423456794538851, 0.059272644636123015, -0.139638750973454, -0.007371811257331409, -0.2200936850053404, -0.22780692328103566, 0.05591215671429494, -0.021926001435476673, -0.058732217824832775, -0.29380878259243387, 0.007684530464662662, 0.05108669635595874, -0.06774370611061567, -0.217451630401289, 0.07035998706628152, -0.0910383613835188, -0.17904567239971889, 0.035782590319760416, -0.024582536351464394, -0.10437868527008226, -0.0064434508188333135, 0.004298864371779921, 0.09177937180883818, -0.020850924260284398, -0.12676864623756723, 0.09583372621737227, 0.046963952034570496], [0.18010702329337724, -0.026363117758564734, 0.09017295820308457, -0.053550991761398985, -0.05201231920725817, 0.12276444886498879, -0.04739969483879098, -0.09721658108281975, 0.058285629402613205, -0.08193880454483725, 0.09612515927886903, -0.01111976570125259, 0.053303989470287035, -0.05673220335498133, -0.07476149902096524, 0.0607718448406402, 0.21398478677712726, -0.09322405117823541, 0.13660584649092294, -0.05839380793393332, 0.018518806345961387, -0.07130072441462597, 0.08584849963868478, 0.11209256461272808, 0.18010702329337724, -0.06479038502244362, 0.06279925685661207, 0.2336399590561953, -0.05053646254587932, -0.10237069157839052, 0.01857323593722282, -0.2263695702773786, 0.03589166718184849, -0.012820479135414693, 0.03537465452472763, -0.08602362629616038, -0.030629417350701623, 0.06816164360838306, 0.10380832509948461, 0.0025047180731466315, 0.14662825238331176, -0.024365749921967078, 0.047926045562154115, 0.2727687251111099, -0.06717763236866238, -0.04460079366939273, 0.11056276017336389, 0.11209256461272808, 0.07294450978101734, -0.11937591296044749, 0.13162940004902263, 0.12967040357505522, 0.10962291276329142, 0.08756223389198395], [0.1489562460287349, -0.009311916649754275, 0.0014379186740366813, -0.024223506181497052, 0.10063254084033532, -0.11871337785101375, -0.11441418483655563, -0.029893436085713546, -0.1691327704380572, -0.008747637999471505, 0.18758302346283093, -0.24612075664483307, 0.25178006340144593, -0.1835222341838814, -0.10708951597577077, -0.04838597335806917, -0.13039999471275254, -0.017423862341288135, 0.000776130281205474, -0.14586895776646094, 0.262109702193875, -0.29877754999669237, 0.008280295981769895, 0.008410782161182257, 0.1489562460287349, -0.06273343699262127, -0.05663675458970078, -0.2563125911908638, 0.10459137712522798, -0.07103794484608855, -0.09527116328919237, -0.03820149542475304, 0.19812291574202523, 0.022479030617059925, 0.11940534358548377, -0.06439513938218014, 0.18584604673157668, -0.02587931498246373, -0.10425670015237729, -0.06455785793518883, -0.1530775850784871, 0.14881997505850697, -0.14714562600932854, -0.0517781683276542, -0.00489766841606561, -0.10044407687736394, 0.07309249428654611, 0.008410782161182257, 0.10020778441197661, -0.030583692916989935, 0.13067580002052093, 0.03528521704078535, 0.036824116011988636, 0.061478539184444944]], "intercept": [-0.24156619910319668, -0.2706344949609409, 0.1599590154711437, 0.15208768105334894, 0.30625938485474286, 0.10409653774215712, 0.04202424664962271, -0.4606111789516119, -0.5934719275153107, -0.9130411778695865, -0.8603894527611426, 0.4153259959919418, 0.3842094509062752, 0.36802156260962093, 0.38676548930903965, 0.2783911068181156, 0.3899820806974939, 0.3525918790582875], "classes": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"], "C": 0.05, "W": 1.0, "entropy_ref": 0.5692304418233374, "max_text_tokens": 160, "tok_per_char": 0.19383936500423704, "train_rows": 2699, "source": "experiments/bench/ll_trunc/L160"}''',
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
    good = [d for d in sorted(bins) if all(os.path.isfile(os.path.join(d, 'lib', l)) for l in LIBS)]
    if not good: bad.append(f'ntl-segrun with lib/{", lib/".join(LIBS)} not found (output of the notebook estopadilla/ntl-glm-likelihood-train); folders holding ntl-segrun: {bins}')
    if bad: raise SystemExit('GLM stage input check failed:\n  - ' + '\n  - '.join(bad))
    for k in segs: segs[k].sort(key=os.path.basename)
    assert len(segs['flash']) == 6 and len(segs['glm53']) == 19
    return dict(segs, bin=good[0], lib=os.path.join(good[0], 'lib'))


def main():
    T = time.time(); clock = lambda: f'[{(time.time() - T) / 60:.0f} min]'
    for d in (TEMP, STAGE_DIR, STAGE_OUT, STAGE_BIN): os.makedirs(d, exist_ok=True)
    data_dir = find_data_dir(); test_csv = os.path.join(data_dir, 'test.csv')
    test = pd.read_csv(test_csv, dtype={'id': str}); labels = sorted(pd.read_csv(os.path.join(data_dir, 'train.csv'), usecols=['model']).model.unique())
    assert len(labels) == 18 and test.id.is_unique
    print(f'seven-member blend + GLM likelihood stage; data={data_dir}, {len(test)} test rows, out={OUT}, temp={TEMP}', flush=True)

    # 1. the stage's inputs, before the slow part
    inp = stage_inputs()
    for name, src in STAGE_FILES.items():
        with open(os.path.join(STAGE_DIR, name), 'w', encoding='utf-8') as f: f.write(src)
    model = json.load(open(os.path.join(STAGE_DIR, 'll_model.json')))
    assert model['format'] == 'ntl-v1-ll-model-1' and sorted(model['classes']) == labels and model['max_text_tokens'] == 160, 'the fitted head is not the expected one'
    shutil.copyfile(os.path.join(inp['bin'], 'ntl-segrun'), os.path.join(STAGE_BIN, 'ntl-segrun')); os.chmod(os.path.join(STAGE_BIN, 'ntl-segrun'), 0o755)
    env = dict(os.environ, PYTHONUNBUFFERED='1', LD_LIBRARY_PATH=inp['lib'] + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    sys.path.insert(0, STAGE_DIR)
    import segio
    from v1_stage import PREFIX
    segio.write_texts(os.path.join(STAGE_OUT, 'smoke.bin'), test.text.head(3).fillna('').astype(str).tolist())
    for tag in ('flash', 'glm53'):
        code = run([os.path.join(STAGE_BIN, 'ntl-segrun'), 'tokenize', '--model', inp[tag][0], '--texts', os.path.join(STAGE_OUT, 'smoke.bin'),
                    '--out', os.path.join(STAGE_OUT, f'{tag}-smoke-tokens.bin'), '--max-text-tokens', '160', '--prefix', PREFIX], env)
        if code != 0: raise SystemExit(f'ntl-segrun could not tokenise with the {tag} model (exit code {code}): the tool or its CUDA libraries do not run here')
    print(f'GLM stage inputs ok: 6 + 19 segments, ntl-segrun from {inp["bin"]}, both tokenizers run   {clock()}', flush=True)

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

    # 3. the stage, as in the 0.702 notebook (same arguments)
    report = os.path.join(STAGE_OUT, 'report.json')
    cmd = [sys.executable, os.path.join(STAGE_DIR, 'v1_stage.py'), '--test-csv', test_csv, '--final-logits', SCORES, '--out', OUT, '--report', report,
           '--bin', STAGE_BIN, '--pipeline', os.environ.get('NTL_GLM_PIPELINE') or os.path.join(STAGE_DIR, 'run_pipeline.py'),
           '--flash-segs', json.dumps(inp['flash']), '--glm53-segs', json.dumps(inp['glm53']), '--model', os.path.join(STAGE_DIR, 'll_model.json'),
           '--work', os.path.join(TEMP, 'v1-work'), '--outdir', STAGE_OUT, '--seq-batch', '8', '--ubatch-div', '1']
    code = run(cmd, env)
    for tag in ('flash', 'glm53'):  # the scoring logs, whatever happened
        log = os.path.join(STAGE_OUT, f'{tag}_pipeline.txt')
        if os.path.isfile(log): print(f'--- {tag}_pipeline.txt (last lines)\n' + ''.join(open(log, errors='replace').readlines()[-12:]), flush=True)
    if code != 0: raise SystemExit(f'the GLM likelihood stage failed (exit code {code}); the notebook stops on purpose, see the header')
    rep = json.load(open(report)); status = rep.get('status')
    if status == 'fallback_s10':
        if int(0.15 * len(test)) >= MIN_TEXTS: raise SystemExit(f'the stage selected too few passages on a test of {len(test)} rows: {rep}')
        print(f'test set too small for the stage ({len(test)} rows): the blend\'s submission is kept, as expected in the commit run', flush=True)
    elif status != 'applied': raise SystemExit(f'the stage ended with status {status}: {rep}')

    # 4. final check
    sub = pd.read_parquet(OUT)
    assert list(sub.columns) == ['id', 'model'] and sub.id.astype(str).tolist() == test.id.tolist() and sub.id.is_unique and sub.model.notna().all() and sub.model.isin(labels).all()
    ch = (sub.model.values != before.model.values)
    print(f'stage status {status}: {rep.get("n_selected", 0)} passages scored, {ch.sum()} of {len(sub)} labels changed ({ch.mean():.3f})', flush=True)
    if ch.any(): print('changes, blend -> final:\n' + pd.crosstab(before.model[ch].values, sub.model[ch].values, rownames=['blend'], colnames=['final']).to_string(), flush=True)
    for k in ('temperature', 'weight', 'member_argmax_agrees_s10', 'times', 'total_s'):
        if k in rep: print(f'  {k}: {rep[k]}', flush=True)
    print(f'predictions per class: {sub.model.value_counts().reindex(labels, fill_value=0).to_dict()}', flush=True)
    print(f'done   {clock()}', flush=True)


if __name__ == '__main__':
    main()
