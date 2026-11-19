"""Save the first N decoder layers of a base model as a standalone model folder, for Kaggle (internet off).

The 20-layer GLM-4-9B used by train_qwen_lora.py / qwen_mix_folds.py --keep_layers 20 is a 40-layer model cut at load
time. On Kaggle that would mean shipping the full 19 GB checkpoint; this writes only what the classifier uses: the
embeddings, layers 0..N-1 and the final norm (the language-model head is not part of a sequence classifier). The score
head is saved freshly initialised: the adapter carries the trained one. Tokenizer files and the LICENSE are copied.

Check: the saved model and the original cut at load time give the same hidden states on a few texts (CPU, bf16).

    python src/build_truncated_base.py zai-org/glm-4-9b-hf 20 upload/ntl-glm4-9b-L20-base
"""
import argparse, glob, os, shutil, sys
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


def cut(model, keep):
    inner = model.base_model if hasattr(model, 'score') else model
    assert keep <= len(inner.layers), f'only {len(inner.layers)} layers'
    inner.layers = inner.layers[:keep]; model.config.num_hidden_layers = keep
    if getattr(model.config, 'layer_types', None): model.config.layer_types = model.config.layer_types[:keep]
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base'); ap.add_argument('keep', type=int); ap.add_argument('out')
    ap.add_argument('--labels', type=int, default=18)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 4)))
    src = snapshot_download(a.base, local_files_only=True)

    m = cut(AutoModelForSequenceClassification.from_pretrained(src, num_labels=a.labels, dtype=torch.bfloat16), a.keep)
    m.save_pretrained(a.out, max_shard_size='2GB')
    AutoTokenizer.from_pretrained(src).save_pretrained(a.out)
    for f in ('LICENSE', 'README.md'):
        if os.path.exists(f'{src}/{f}'): shutil.copy(f'{src}/{f}', f'{a.out}/{f}')
    n = sum(p.numel() for p in m.parameters()); del m
    size = sum(os.path.getsize(f) for f in glob.glob(f'{a.out}/*.safetensors')) / 2**30
    print(f'saved {a.out}: {a.keep} layers, {n / 1e9:.2f}B parameters, {size:.1f} GiB of safetensors', flush=True)

    tok = AutoTokenizer.from_pretrained(a.out)
    x = tok(['The quick brown fox jumps over the lazy dog.', 'Name that model: a short test passage, nothing more.'],
            return_tensors='pt', padding=True)
    with torch.no_grad():
        ref = cut(AutoModel.from_pretrained(src, dtype=torch.bfloat16), a.keep).eval()
        h_ref = ref(**x).last_hidden_state; del ref
        new = AutoModel.from_pretrained(a.out, dtype=torch.bfloat16).eval()
        assert new.config.num_hidden_layers == a.keep and len(new.layers) == a.keep
        h_new = new(**x).last_hidden_state
    diff = (h_ref.float() - h_new.float()).abs().max().item()
    print(f'check: max |hidden state difference| = {diff:.3g} (0 expected)', flush=True)
    sys.exit(0 if diff == 0 else 1)


if __name__ == '__main__':
    main()
