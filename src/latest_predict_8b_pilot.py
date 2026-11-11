"""Name That LLM: Qwen3-8B-Base LoRA classifier trained on the open pool only (no train.csv mixing); writes submission.parquet.

The model does not fit on one T4 (about 16 GB in fp16), so its layers are split across both GPUs with device_map.
fp16 because the T4 has no native bf16; rows that overflow are redone in bf16.
Version 1 of the dataset (50,000-row pilot, 52.2% on train.csv) scored 0.506 public LB; version 2 is the full-pool adapter.

Kaggle: GPU T4 x2, internet off. Inputs: the competition data, the Qwen3-8B-Base weights (a directory whose path contains
"8b" and "base", with a config.json of model_type qwen3) and the dataset ogrellier/ntl-qwen3-8b-pilot.

Env overrides: NTL_DATA_DIR, NTL_MODEL_DIR, NTL_TF_DIR, NTL_OUT, NTL_BATCH.
"""
import glob, json, os, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch, transformers
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ON_KAGGLE = os.path.isdir('/kaggle/input')
ADAPTER = 'Qwen3-8B-Base-lora-full'  # dataset version 2; version 1 held Qwen3-8B-Base-lora-pilot (found too: the only adapter attached is used)
MAXLEN = 384  # training's max length
MEMORY_PER_GPU = '9.5GiB'  # enough for half the weights, with room for activations on each 15 GB card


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
    hits = [d for d in found if os.path.basename(d) == name] or (found if len(found) == 1 else [])  # Kaggle flattens a single-folder dataset
    assert hits, f'attach the dataset holding the {name} adapter as a notebook input (adapter_config.json dirs: {found})'
    return hits[0]


def load_merged(base_dir, adapter_dir, n_labels, pad_id, max_memory):
    """The base split over the devices in max_memory, with the LoRA deltas (alpha / r * B @ A, in fp32) merged in by hand and the score head copied in."""
    cfg = json.load(open(os.path.join(adapter_dir, 'adapter_config.json')))
    scale = cfg['lora_alpha'] / cfg['r']
    key = 'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'
    m = AutoModelForSequenceClassification.from_pretrained(base_dir, num_labels=n_labels, device_map='auto', max_memory=max_memory, **{key: torch.float16}).eval()
    m.config.pad_token_id = pad_id
    sd = load_file(os.path.join(adapter_dir, 'adapter_model.safetensors'), device='cpu')
    params, pre, merged = dict(m.named_parameters()), 'base_model.model.', 0
    with torch.no_grad():
        params['score.weight'].copy_(sd[pre + 'score.weight'])
        for k in sd:
            if k.endswith('.lora_A.weight'):
                W = params[k[len(pre):-len('.lora_A.weight')] + '.weight']
                delta = scale * (sd[k.replace('lora_A', 'lora_B')].float().to(W.device) @ sd[k].float().to(W.device))
                W.copy_((W.float() + delta).to(W.dtype)); merged += 1
    expected = m.config.num_hidden_layers * len(cfg['target_modules'])
    assert merged == expected, f'merged {merged} LoRA matrices, expected {expected}'
    return m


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


def predict(m, ids, n_labels, bs, pad_id):
    order = np.argsort([len(x) for x in ids])[::-1]  # longest first: an out-of-memory error shows up at once
    out = np.full((len(ids), n_labels), np.nan, np.float32)
    fill(m, ids, order, bs, pad_id, out)
    bad = np.where(~np.isfinite(out).all(1))[0]
    if len(bad):
        print(f'{len(bad)} rows overflowed in fp16, redone in bf16', flush=True)
        to_bf16(m); fill(m, ids, bad, min(bs, 8), pad_id, out)
    assert np.isfinite(out).all(), 'non-finite probabilities'
    return out


def main():
    n_gpu = torch.cuda.device_count()
    assert not ON_KAGGLE or n_gpu >= 2, f'{n_gpu} GPUs visible: set the notebook accelerator to GPU T4 x2'
    data_dir, base_dir = find_data_dir(), find_base()
    out_path = os.environ.get('NTL_OUT', '/kaggle/working/submission.parquet' if ON_KAGGLE else 'submission.parquet')
    bs = int(os.environ.get('NTL_BATCH', 16))
    max_memory = {i: MEMORY_PER_GPU for i in range(n_gpu)}
    print(f'data={data_dir} base={base_dir} gpus={n_gpu} batch={bs} out={out_path}', flush=True)
    train, test = pd.read_csv(f'{data_dir}/train.csv', usecols=['model']), pd.read_csv(f'{data_dir}/test.csv')
    labels = sorted(train.model.unique()); assert len(labels) == 18
    tok = AutoTokenizer.from_pretrained(base_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = tok(list(test.text), truncation=True, max_length=MAXLEN)['input_ids']
    T = time.time()
    m = load_merged(base_dir, find_adapter(ADAPTER), len(labels), pad_id, max_memory)
    placed = {str(p.device) for p in m.parameters()}
    print(f'loaded in {(time.time() - T) / 60:.1f} min on devices {sorted(placed)}', flush=True)
    assert not placed & {'cpu', 'meta'}, f'model does not fit on the GPUs: {sorted(placed)}'
    P = predict(m, ids, len(labels), bs, pad_id); pred = P.argmax(1)
    print(f'done in {(time.time() - T) / 60:.1f} min; predictions per class {np.bincount(pred, minlength=len(labels)).tolist()}', flush=True)
    sub = pd.DataFrame({'id': test.id.astype(str), 'model': [labels[i] for i in pred]})
    sub.to_parquet(out_path, index=False)
    np.save(out_path.replace('.parquet', '_probs.npy'), P)
    print(sub.head(10).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
