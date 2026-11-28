"""Name That LLM: seven-member blend with the pair-centred head.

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
