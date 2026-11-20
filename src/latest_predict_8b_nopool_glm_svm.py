"""Name That LLM: Qwen3-8B + GLM-4-9B (first 20 layers) + 4-view n-gram SVM, all fitted on the whole of train.csv.

Each member gives 18 class probabilities per test text; the submission is the argmax of the weighted sum of their logs.
The weights are the mean of the 5 fold weights from nested hill climbing (src/blend_hill_climb.py) on the 5-fold
OOF predictions of the same recipes (GroupKFold by prompt_id; 8B epoch-2 no-pool mix, GLM L20 mix from the lr 5e-5
pool adapter, SVM C=0.1): stacked OOF 65.54%. Previous version (src/latest_predict_8b_glm_svm.py, 8B epoch-1 mix
with 20k pool rows): public LB 0.613.

  - Qwen3-8B-Base LoRA, two pool epochs, then all of train.csv x5 without pool rows, full-train fit
    (scripts/run_qwen3_8b_ep2_nopool_final.sh; 5-fold CV of the recipe 62.50%).
  - GLM-4-9B cut to 20 layers, LoRA, same recipe (scripts/run_glm4_9b_final.sh).
  - LinearSVC on 4 TF-IDF views, refitted here on the pool + all of train.csv (as src/latest_predict_svm.py); its
    probabilities are the softmax of its decision scores, as in its OOF file.

The two LLMs do not each fit on one T4, so each base is split across both GPUs (device_map), used, then freed. The
LoRA is not merged: forward hooks add alpha / r * B @ (A @ x) to each target layer. fp16 (the T4 has no native bf16);
rows that overflow are redone in bf16. The SVM runs first, on CPU, and its matrices are freed before the GPU part.

Kaggle: GPU T4 x2, internet off. Inputs:
  - the competition data;
  - Qwen3-8B-Base as a Kaggle Model (a config.json of model_type qwen3 whose path contains "8b" and "base");
  - dataset ogrellier/ntl-qwen3-8b-ep2-nopool-final ("NTL Qwen3-8B ep2 nopool final LoRA");
  - dataset ogrellier/ntl-glm4-9b-l20-base ("GLM-4-9B first 20 layers NTL base");
  - dataset ogrellier/ntl-glm4-9b-l20-mix-final ("GLM-4-9B L20 NTL mix final LoRA");
  - dataset crtproduction/name-that-llm-open-pool (ntl_open_pool.parquet), Version 15 (212,623 rows, the one all CV
    used; later versions add and remove rows).

All inputs (data, pool, both bases with every weight shard, both adapters and their fit to the bases) are checked
before anything slow runs; a failure lists every problem at once.

Env overrides: NTL_DATA_DIR, NTL_POOL, NTL_TF_DIR, NTL_OUT, NTL_BATCH, NTL_BASE_QWEN8B, NTL_BASE_GLM, NTL_SKIP_SVM (tests).
"""
import gc, glob, json, os, re, time
import pyarrow.parquet as pq
from safetensors import safe_open
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, scipy.sparse as sp, torch, transformers
from safetensors.torch import load_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ON_KAGGLE = os.path.isdir('/kaggle/input')
LLM_MEMBERS = [  # (base kind, adapter folder, Kaggle dataset)
    ('qwen8b', 'Qwen3-8B-Base-lora-mix-ep2-nopool-final', 'ntl-qwen3-8b-ep2-nopool-final'),
    ('glm', 'glm-4-9b-hf-L20-lora-mix-lr5e-5-final', 'ntl-glm4-9b-l20-mix-final'),
]
# Log-probability weights: mean over the 5 folds of the hill-climbing weights fitted on the other 4 folds' OOF
# (src/blend_hill_climb.py; fold weights 8B / GLM / SVM .188/.186/.626, .332/.332/.336, .208/.187/.604,
# .184/.204/.612, .184/.204/.612).
WEIGHTS = {'qwen8b': 0.219, 'glm': 0.223, 'svm': 0.558}
LOCAL_BASE = {'qwen8b': 'Qwen/Qwen3-8B-Base', 'glm': 'upload/ntl-glm4-9b-l20-base'}
MAXLEN = 384  # training's max length
POOL_ROWS = 212_623  # open pool Kaggle Version 15, the one the SVM's CV and blend weights were computed with
MEMORY_PER_GPU = '9.5GiB'  # enough for half the weights, with room for activations on each 15 GB card
PRE = 'base_model.model.'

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


def find_base(kind):
    env = os.environ.get(f'NTL_BASE_{kind.upper()}')
    if env: return env
    if not ON_KAGGLE:  # a local folder, or a Hugging Face id resolved to its cached snapshot
        b = LOCAL_BASE[kind]
        if os.path.isdir(b): return b
        from huggingface_hub import snapshot_download
        return snapshot_download(b, local_files_only=True)
    flat = lambda c: c.lower().replace('-', '').replace('_', '')
    cfgs = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/config.json', recursive=True)]
    def ok(c):
        cfg = json.load(open(f'{c}/config.json'))
        if kind == 'qwen8b':
            return cfg.get('model_type') == 'qwen3' and '8b' in flat(c) and 'base' in flat(c) and 'embedding' not in flat(c)
        return cfg.get('model_type') == 'glm' and cfg.get('num_hidden_layers') == 20
    hits = [c for c in cfgs if ok(c)]
    what = 'Qwen3-8B-Base (Kaggle Model)' if kind == 'qwen8b' else 'the 20-layer GLM base (dataset ogrellier/ntl-glm4-9b-l20-base)'
    assert hits, f'{what} not found under /kaggle/input (config.json dirs: {cfgs})'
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

def load_base(base_dir, n_labels, pad_id, max_memory):
    key = 'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'
    m = AutoModelForSequenceClassification.from_pretrained(base_dir, num_labels=n_labels, device_map='auto', max_memory=max_memory, **{key: torch.float16}).eval()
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


@torch.no_grad()
def fill(m, ids, rows, bs, pad_id, out):
    """Softmax for `rows` (right padding, last-token pooling as in training), written to out."""
    device = next(m.parameters()).device
    for s in range(0, len(rows), bs):
        idx = rows[s:s + bs]; L = max(len(ids[i]) for i in idx)
        x = torch.tensor([ids[i] + [pad_id] * (L - len(ids[i])) for i in idx], device=device)
        mask = torch.tensor([[1] * len(ids[i]) + [0] * (L - len(ids[i])) for i in idx], device=device)
        out[idx] = m(input_ids=x, attention_mask=mask).logits.float().softmax(-1).cpu().numpy()


def predict_member(kind, base_dir, adapter_dir, texts, n_labels, bs, max_memory):
    T = time.time()
    tok = AutoTokenizer.from_pretrained(base_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = tok(texts, truncation=True, max_length=MAXLEN)['input_ids']
    m = load_base(base_dir, n_labels, pad_id, max_memory); lora = Lora(m, adapter_dir); lora.load(adapter_dir, torch.float16)
    print(f'{kind}: {base_dir} + {adapter_dir} loaded in {(time.time() - T) / 60:.1f} min', flush=True)
    order = np.argsort([len(x) for x in ids])[::-1]  # longest first: an out-of-memory error shows up at once
    out = np.full((len(ids), n_labels), np.nan, np.float32); fill(m, ids, order, bs, pad_id, out)
    bad = np.where(~np.isfinite(out).all(1))[0]
    if len(bad):
        to_bf16(m); lora.load(adapter_dir, torch.bfloat16); fill(m, ids, bad, min(bs, 8), pad_id, out)
    assert np.isfinite(out).all(), f'{adapter_dir}: non-finite probabilities'
    print(f'{kind}: {(time.time() - T) / 60:.1f} min, {len(bad)} rows redone in bf16', flush=True)
    del m, lora; gc.collect(); torch.cuda.empty_cache()  # free both GPUs for the next base
    return out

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
    want = {'qwen8b': 'qwen3', 'glm': 'glm'}[kind]
    if cfg.get('model_type') != want: bad.append(f'{kind}: {base_dir} has model_type {cfg.get("model_type")}, expected {want}')
    if not glob.glob(os.path.join(base_dir, 'tokenizer*')): bad.append(f'{kind}: no tokenizer files in {base_dir}')
    index = os.path.join(base_dir, 'model.safetensors.index.json')
    if os.path.isfile(index):
        shards = sorted(set(json.load(open(index))['weight_map'].values()))
        missing = [s for s in shards if not os.path.isfile(os.path.join(base_dir, s))]
        if missing: bad.append(f'{kind}: {len(missing)} of {len(shards)} weight shards missing in {base_dir}: {missing[:3]}')
    elif not glob.glob(os.path.join(base_dir, '*.safetensors')):
        bad.append(f'{kind}: no safetensors weights in {base_dir}')
    return bad, cfg


def check_adapter(kind, adapter_dir, cfg, n_labels):
    """Problems with an adapter folder, and its fit to the base: same layer count, same width, 18-class head."""
    bad = []
    for f in ('adapter_config.json', 'adapter_model.safetensors'):
        if not os.path.isfile(os.path.join(adapter_dir, f)): bad.append(f'{kind}: no {f} in {adapter_dir}')
    if bad or cfg is None: return bad
    layers, shape = adapter_layers(adapter_dir)
    n = cfg.get('num_hidden_layers')
    if layers != set(range(n)): bad.append(f'{kind}: adapter covers layers {min(layers)}..{max(layers)}, the base has {n}')
    if shape != (n_labels, cfg.get('hidden_size')): bad.append(f'{kind}: adapter score head {shape}, expected {(n_labels, cfg.get("hidden_size"))}')
    acfg = json.load(open(os.path.join(adapter_dir, 'adapter_config.json')))
    base_name = acfg.get('base_model_name_or_path', '').lower()
    if ('glm' in base_name) != (kind == 'glm'): bad.append(f'{kind}: adapter was trained on {acfg.get("base_model_name_or_path")}')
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
    for kind, name, ds in LLM_MEMBERS:
        base_dir = adapter_dir = cfg = None
        try: base_dir = find_base(kind)
        except Exception as e: bad.append(f'{kind} base: {e}')
        try: adapter_dir = find_adapter(name, ds)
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
    print(f'data={data_dir} gpus={n_gpu} batch={bs} out={out_path} weights={WEIGHTS}', flush=True)
    skip_svm = os.environ.get('NTL_SKIP_SVM') == '1'
    inputs = preflight(data_dir, 18, skip_svm)  # every path and file checked before the slow parts

    train, test = pd.read_csv(f'{data_dir}/train.csv'), pd.read_csv(f'{data_dir}/test.csv')
    labels = sorted(train.model.unique()); assert len(labels) == 18

    probs = {}
    if not skip_svm: probs['svm'] = predict_svm(train, test, labels, inputs['pool'])
    for kind, base_dir, adapter_dir in inputs['llm']:
        probs[kind] = predict_member(kind, base_dir, adapter_dir, list(test.text), len(labels), bs, max_memory)
    for k, P in probs.items(): np.save(out_path.replace('.parquet', f'_probs_{k}.npy'), P.astype(np.float32))

    score = sum(WEIGHTS[k] * np.log(np.clip(P, 1e-9, 1)) for k, P in probs.items())
    pred = score.argmax(1)
    for k, P in probs.items(): print(f'{k}: agrees with the blend on {(P.argmax(1) == pred).mean():.3f} of test rows', flush=True)
    print(f'done in {(time.time() - T) / 60:.1f} min; predictions per class {np.bincount(pred, minlength=len(labels)).tolist()}', flush=True)
    sub = pd.DataFrame({'id': test.id.astype(str), 'model': [labels[i] for i in pred]})
    sub.to_parquet(out_path, index=False)
    print(sub.head(10).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
