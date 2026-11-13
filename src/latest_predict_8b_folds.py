"""Name That LLM: Qwen3-8B-Base LoRA classifier alone, averaged over its 5 fold adapters; writes submission.parquet.

Each adapter continues the full-pool adapter on 4/5 of train.csv (x5) mixed with 20k pool rows, grouped by prompt
(src/qwen_mix_folds.py; 5-fold CV 61.09% in logs/cv_scores.csv). Out-of-fold scores measure one fold model each, so the
value of averaging them is not part of the CV number. No blend and no prompt grouping: this submission tests the model.

The 8B does not fit on one T4 (about 16 GB in fp16), so its layers are split across both GPUs with device_map and the
base is loaded once. The LoRA is not merged: forward hooks add scale * B @ (A @ x) to each target layer's output, and
switching fold only swaps the small A/B matrices and the score head. fp16 because the T4 has no native bf16; rows that
overflow are collected per fold and redone in bf16 at the end, with each fold's adapter loaded again in bf16.

Kaggle: GPU T4 x2, internet off. Inputs: the competition data, the Qwen3-8B-Base weights (a directory whose path contains
"8b" and "base", with a config.json of model_type qwen3) and the dataset ogrellier/ntl-qwen3-8b-folds holding the folders
Qwen3-8B-Base-lora-mix-5fold-fold0/ ... -fold4/. BUDGET_H stops starting new folds in time and averages those done.

Env overrides: NTL_DATA_DIR, NTL_MODEL_DIR, NTL_TF_DIR, NTL_OUT, NTL_BATCH.
"""
import glob, json, os, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch, transformers
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ON_KAGGLE = os.path.isdir('/kaggle/input')
ADAPTER = 'Qwen3-8B-Base-lora-mix-5fold-fold{}'
FOLDS = [0, 1, 2, 3, 4]
MAXLEN, BUDGET_H = 384, 7.5  # training's max length; the notebook limit is 9 h
MEMORY_PER_GPU = '9.5GiB'  # enough for half the weights, with room for activations on each 15 GB card
PRE = 'base_model.model.'


def find_data_dir():
    if os.environ.get('NTL_DATA_DIR'): return os.environ['NTL_DATA_DIR']
    if not ON_KAGGLE: return '.'
    hits = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)
            if os.path.exists(os.path.join(os.path.dirname(p), 'test.csv'))]
    assert hits, 'competition data not found under /kaggle/input'
    return hits[0]


def find_base():
    if os.environ.get('NTL_MODEL_DIR'): return os.environ['NTL_MODEL_DIR']
    if not ON_KAGGLE: return 'Qwen/Qwen3-8B-Base'
    flat = lambda c: c.lower().replace('-', '').replace('_', '')
    cfgs = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/config.json', recursive=True)]
    hits = [c for c in cfgs if '8b' in flat(c) and 'base' in flat(c) and json.load(open(f'{c}/config.json')).get('model_type') == 'qwen3']
    assert hits, f'Qwen3-8B-Base not found under /kaggle/input (config.json dirs: {cfgs})'
    return sorted(hits)[0]


def find_adapter(name):
    if os.environ.get('NTL_TF_DIR'): return os.path.join(os.environ['NTL_TF_DIR'], name)
    if not ON_KAGGLE: return f'models/{name}'
    found = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/adapter_config.json', recursive=True)]
    hits = [d for d in found if os.path.basename(d) == name]
    assert hits, f'attach the dataset holding the {name} adapter as a notebook input (adapter_config.json dirs: {found})'
    return hits[0]


def load_base(base_dir, n_labels, pad_id, max_memory):
    key = 'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'
    m = AutoModelForSequenceClassification.from_pretrained(base_dir, num_labels=n_labels, device_map='auto', max_memory=max_memory, **{key: torch.float16}).eval()
    m.config.pad_token_id = pad_id
    return m


class Lora:
    """LoRA applied by forward hooks: out + B' @ (A @ x), with B' = alpha / r * B. load() swaps in another adapter."""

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
        assert {k[len(PRE):-len('.lora_A.weight')] for k in sd if k.endswith('.lora_A.weight')} == set(self.ab), f'{adapter_dir}: different LoRA layers'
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


def predict_folds(m, lora, dirs, ids, n_labels, bs, pad_id, budget_s=None, t0=None):
    """Softmax of each fold in fp16, then the overflowing rows of every fold redone in bf16. Returns {fold: probs}."""
    order = np.argsort([len(x) for x in ids])[::-1]  # longest first: an out-of-memory error shows up at once
    P, bad = {}, {}
    for k, d in dirs.items():
        if budget_s and P and time.time() - t0 > budget_s:
            print(f'time budget reached: stopping before fold {k}', flush=True); break
        T = time.time(); lora.load(d, torch.float16)
        out = np.full((len(ids), n_labels), np.nan, np.float32); fill(m, ids, order, bs, pad_id, out)
        P[k], bad[k] = out, np.where(~np.isfinite(out).all(1))[0]
        print(f'fold {k}: {time.time() - T:.0f} s, {len(bad[k])} rows overflowed in fp16', flush=True)
    if any(len(b) for b in bad.values()):
        to_bf16(m)
        for k, b in bad.items():
            if len(b): lora.load(dirs[k], torch.bfloat16); fill(m, ids, b, min(bs, 8), pad_id, P[k])
        print(f'redone in bf16: {sum(len(b) for b in bad.values())} rows', flush=True)
    for k in P: assert np.isfinite(P[k]).all(), f'fold {k}: non-finite probabilities'
    return P


def main():
    T = time.time()
    n_gpu = torch.cuda.device_count()
    assert not ON_KAGGLE or n_gpu >= 2, f'{n_gpu} GPUs visible: set the notebook accelerator to GPU T4 x2'
    data_dir, base_dir = find_data_dir(), find_base()
    out_path = os.environ.get('NTL_OUT', '/kaggle/working/submission.parquet' if ON_KAGGLE else 'submission.parquet')
    bs = int(os.environ.get('NTL_BATCH', 16))
    max_memory = {i: MEMORY_PER_GPU for i in range(n_gpu)}
    print(f'data={data_dir} base={base_dir} gpus={n_gpu} batch={bs} out={out_path}', flush=True)
    train, test = pd.read_csv(f'{data_dir}/train.csv', usecols=['model']), pd.read_csv(f'{data_dir}/test.csv')
    labels = sorted(train.model.unique()); assert len(labels) == 18
    dirs = {k: find_adapter(ADAPTER.format(k)) for k in FOLDS}  # all found before the slow load
    tok = AutoTokenizer.from_pretrained(base_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = tok(list(test.text), truncation=True, max_length=MAXLEN)['input_ids']
    m = load_base(base_dir, len(labels), pad_id, max_memory)
    placed = {str(p.device) for p in m.parameters()}
    print(f'loaded in {(time.time() - T) / 60:.1f} min on devices {sorted(placed)}', flush=True)
    assert not placed & {'cpu', 'meta'}, f'model does not fit on the GPUs: {sorted(placed)}'
    lora = Lora(m, dirs[FOLDS[0]])
    P = predict_folds(m, lora, dirs, ids, len(labels), bs, pad_id, BUDGET_H * 3600, T)
    avg = np.mean(list(P.values()), axis=0); pred = avg.argmax(1)
    print(f'done in {(time.time() - T) / 60:.1f} min with folds {sorted(P)}; predictions per class {np.bincount(pred, minlength=len(labels)).tolist()}', flush=True)
    sub = pd.DataFrame({'id': test.id.astype(str), 'model': [labels[i] for i in pred]})
    sub.to_parquet(out_path, index=False)
    np.save(out_path.replace('.parquet', '_probs.npy'), avg)
    print(sub.head(10).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
