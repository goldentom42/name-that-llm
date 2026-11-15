"""Name That LLM: Qwen3-8B-size LoRA classifiers, one or several, each with its own base model; writes submission.parquet.

MEMBERS lists (base kind, adapter folder, weight, Kaggle dataset). The submission is the weighted mean of the members' softmaxes. This
file blends 50/50 the two full-train fits (src/qwen_mix_folds.py --final: pool adapter continued on all of train.csv):
Qwen3-8B-Base and Qwen3-Embedding-8B. The weights are a fixed choice, not fitted (no OOF for the Embedding model yet).
src/latest_predict_emb8b.py is the same code with another MEMBERS.

An 8B does not fit on one T4 (about 16 GB in fp16), so each base is split across both GPUs with device_map, used, and
freed before the next one is loaded. The LoRA is not merged: forward hooks add alpha / r * B @ (A @ x) to each target
layer's output (as in src/latest_predict_8b_folds.py). fp16 because the T4 has no native bf16; rows that overflow are
redone in bf16 at the end of that member.

Kaggle: GPU T4 x2, internet off. Inputs: the competition data; the base models as Kaggle Models (a directory with a
config.json of model_type qwen3 whose path contains "8b" and "embedding" for the Embedding model, "8b" and "base" for
Qwen3-8B-Base); a dataset holding each adapter folder below.

Env overrides: NTL_DATA_DIR, NTL_TF_DIR, NTL_OUT, NTL_BATCH, NTL_BASE_EMBEDDING, NTL_BASE_BASE.
"""
import gc, glob, json, os, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch, transformers
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ON_KAGGLE = os.path.isdir('/kaggle/input')
MEMBERS = [  # (base kind, adapter folder, weight, Kaggle dataset)
    ('base', 'Qwen3-8B-Base-lora-mix-final', 0.5, 'ntl-qwen3-8b-mix-final'),
    ('embedding', 'Qwen3-Embedding-8B-lora-mix-final', 0.5, 'ntl-qwen3-emb8b-mix-final'),
]
LOCAL_BASE = {'embedding': 'Qwen/Qwen3-Embedding-8B', 'base': 'Qwen/Qwen3-8B-Base'}
MAXLEN = 384  # training's max length
MEMORY_PER_GPU = '9.5GiB'  # enough for half the weights, with room for activations on each 15 GB card
PRE = 'base_model.model.'


def find_data_dir():
    if os.environ.get('NTL_DATA_DIR'): return os.environ['NTL_DATA_DIR']
    if not ON_KAGGLE: return '.'
    hits = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)
            if os.path.exists(os.path.join(os.path.dirname(p), 'test.csv'))]
    assert hits, 'competition data not found under /kaggle/input'
    return hits[0]


def find_base(kind):
    if os.environ.get(f'NTL_BASE_{kind.upper()}'): return os.environ[f'NTL_BASE_{kind.upper()}']
    if not ON_KAGGLE: return LOCAL_BASE[kind]
    flat = lambda c: c.lower().replace('-', '').replace('_', '')
    cfgs = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/config.json', recursive=True)]
    ok = lambda c: '8b' in flat(c) and (('embedding' in flat(c)) if kind == 'embedding' else ('base' in flat(c) and 'embedding' not in flat(c)))
    hits = [c for c in cfgs if ok(c) and json.load(open(f'{c}/config.json')).get('model_type') == 'qwen3']
    assert hits, f'Qwen3 8B {kind} model not found under /kaggle/input (config.json dirs: {cfgs})'
    return sorted(hits)[0]


def find_adapter(name, dataset, root='/kaggle/input'):
    """The adapter folder: named after the adapter, or the dataset root itself (Kaggle unpacks a one-folder upload there)."""
    if os.environ.get('NTL_TF_DIR'): return os.path.join(os.environ['NTL_TF_DIR'], name)
    if not ON_KAGGLE and root == '/kaggle/input': return f'models/{name}'
    found = [os.path.dirname(p) for p in glob.glob(f'{root}/**/adapter_config.json', recursive=True)]
    hits = [d for d in found if os.path.basename(d) in (name, dataset)]
    assert hits, f'attach the dataset ogrellier/{dataset} holding the {name} adapter as a notebook input (adapter_config.json dirs: {found})'
    return hits[0]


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


def predict_member(kind, adapter_dir, texts, n_labels, bs, max_memory):
    T = time.time(); base_dir = find_base(kind)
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


def main():
    T = time.time()
    n_gpu = torch.cuda.device_count()
    assert not ON_KAGGLE or n_gpu >= 2, f'{n_gpu} GPUs visible: set the notebook accelerator to GPU T4 x2'
    data_dir = find_data_dir()
    out_path = os.environ.get('NTL_OUT', '/kaggle/working/submission.parquet' if ON_KAGGLE else 'submission.parquet')
    bs = int(os.environ.get('NTL_BATCH', 16))
    max_memory = {i: MEMORY_PER_GPU for i in range(n_gpu)}
    print(f'data={data_dir} gpus={n_gpu} batch={bs} out={out_path} members={MEMBERS}', flush=True)
    train, test = pd.read_csv(f'{data_dir}/train.csv', usecols=['model']), pd.read_csv(f'{data_dir}/test.csv')
    labels = sorted(train.model.unique()); assert len(labels) == 18
    dirs = [find_adapter(name, ds) for _, name, _, ds in MEMBERS]  # all found before the slow loads
    avg = np.zeros((len(test), len(labels)), np.float64); total = sum(m[2] for m in MEMBERS)
    for (kind, name, w, _), d in zip(MEMBERS, dirs):
        P = predict_member(kind, d, list(test.text), len(labels), bs, max_memory)
        np.save(out_path.replace('.parquet', f'_probs_{name}.npy'), P); avg += w / total * P
    pred = avg.argmax(1)
    print(f'done in {(time.time() - T) / 60:.1f} min; predictions per class {np.bincount(pred, minlength=len(labels)).tolist()}', flush=True)
    sub = pd.DataFrame({'id': test.id.astype(str), 'model': [labels[i] for i in pred]})
    sub.to_parquet(out_path, index=False)
    np.save(out_path.replace('.parquet', '_probs.npy'), avg.astype(np.float32))
    print(sub.head(10).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
