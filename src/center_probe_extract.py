"""Features for the centring probe (src/center_probe.py): hidden states of the Qwen3-8B adapters we already have, for
every train.csv row.

For each adapter (the 5 no-pool mixing folds and the pool-only second-epoch adapter, which never saw train.csv):
  - the adapter is loaded and every tensor compared with its file (check_loaded);
  - its class probabilities are recomputed and compared with the predictions saved when it was trained (held-out
    fold rows of oof.npz for a fold adapter, val_<name>.npy for the pool-only one): the run stops if they differ;
  - saved to models/center_probe/<name>.npz: `mean` (rows x depths x hidden, float16: mean over the real tokens without
    position 0 at each of DEPTHS), `last` (rows x hidden: last real token of the final layer, what the score head
    reads), `probs` (rows x 18) and, for a fold adapter, `te` (its held-out rows).
The same features are saved for the pool passages of distractors() (models/center_probe/distractors.parquet,
<name>-distr.npz), used as the rest of the test set by src/center_probe_cluster.py.
Forward passes only, batch 16 (all hidden states of a batch are kept on the GPU). A rerun skips finished adapters.

    python src/center_probe_extract.py
"""
import os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen_mix_folds import load

BASE = 'Qwen/Qwen3-8B-Base'
DEPTHS = [8, 16, 24, 30, 36]
POOL_ONLY = 'Qwen3-8B-Base-lora-full-ep2'
FOLDS = [f'Qwen3-8B-Base-lora-mix-ep2-nopool-fold{k}' for k in range(5)]
OUT = 'models/center_probe'


def forward(tok, model, ids, rows, n_labels):
    """Forward passes over ids[rows] -> (mean, last, probs) arrays over all of ids (zeros outside rows)."""
    order = rows[np.argsort([len(ids[i]) for i in rows])]; H = model.config.hidden_size
    mean = np.zeros((len(ids), len(DEPTHS), H), np.float16); last = np.zeros((len(ids), H), np.float16)
    probs = np.zeros((len(ids), n_labels), np.float32)
    with torch.no_grad():
        for s in range(0, len(order), 16):
            j = order[s:s + 16]; b = tok.pad({'input_ids': [ids[i] for i in j]}, return_tensors='pt').to('cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(**b, output_hidden_states=True)
            assert len(o.hidden_states) == DEPTHS[-1] + 1
            probs[j] = o.logits.float().softmax(-1).cpu().numpy()
            am = b['attention_mask']; m = am.float().clone(); m[:, 0] = 0; m = m.unsqueeze(-1)
            assert (m.sum(1) > 0).all(), 'a text with fewer than 2 tokens has nothing to pool'
            for d, depth in enumerate(DEPTHS):
                h = o.hidden_states[depth].float(); mean[j, d] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
            h = o.hidden_states[-1].float(); last[j] = h[torch.arange(len(j)), am.sum(1) - 1].cpu().numpy()
    assert np.isfinite(mean[rows].astype(np.float32)).all() and np.isfinite(last[rows].astype(np.float32)).all(), 'non-finite features'
    return mean, last, probs


def distractors(n_groups=1850, seed=0):
    """Pool passages that stand in for the rest of a ~4,000-row test set in the clustering test: n_groups prompt groups
    (one per canonical prompt, not near a train.csv prompt), 2 passages from 2 different models each."""
    p = pd.read_parquet('data/open_pool/ntl_open_pool.parquet', columns=['id', 'text', 'model', 'prompt_group', 'prompt_canon', 'flag_near_train_prompt', 'flag_train_prompt_regen'])
    p = p[~p.flag_near_train_prompt & ~p.flag_train_prompt_regen].sample(frac=1, random_state=seed)
    p = p.drop_duplicates(['prompt_group', 'model']); p = p[p.groupby('prompt_group').model.transform('size') >= 2]
    p = p.groupby('prompt_group').head(2)
    groups = p.drop_duplicates('prompt_canon').prompt_group.drop_duplicates().sample(n_groups, random_state=seed)
    p = p[p.prompt_group.isin(groups)].sort_values(['prompt_group', 'id']).reset_index(drop=True)
    assert len(p) == 2 * n_groups and (p.groupby('prompt_group').model.nunique() == 2).all()
    return p[['id', 'text', 'model', 'prompt_group']]


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.makedirs(OUT, exist_ok=True)
    max_rows = int(os.environ.get('PROBE_ROWS', 0))  # smoke test: only the first N rows, nothing saved
    t = pd.read_csv('train.csv'); labels = sorted(t.model.unique()); y = t.model.map({l: i for i, l in enumerate(labels)}).values
    splits = list(GroupKFold(5).split(t, y, t.prompt_id))
    D = distractors(); D.to_parquet(f'{OUT}/distractors.parquet')
    for name in [POOL_ONLY] + FOLDS:
        out = f'{OUT}/{name}.npz'
        have = os.path.exists(out) and not max_rows
        if have and os.path.exists(f'{OUT}/{name}-distr.npz'): print(f'{name}: already extracted', flush=True); continue
        T = time.time(); tok, model = load(labels, BASE, f'models/{name}', 'cuda'); model.eval()
        assert len(model.base_model.model.model.layers) == DEPTHS[-1], 'DEPTHS must end at the last layer'
        if not have:  # train.csv rows (skipped when only the distractors are missing)
            ids = tok(list(t.text), truncation=True, max_length=384)['input_ids']
            rows = np.arange(len(t)) if not max_rows else np.argsort([len(x) for x in ids])[-max_rows:]
            mean, last, probs = forward(tok, model, ids, rows, len(labels))
            # The recomputed predictions must be the ones saved at training time, or the features are not this model's.
            if name == POOL_ONLY: ref_rows, ref = np.arange(len(t)), np.load(f'val_{name}.npy'); te = np.array([], int)
            else:
                z = np.load(f'models/{name}/oof.npz'); te = z['te']; k = int(name[-1])
                assert np.array_equal(te, splits[k][1]), 'fold split changed'
                ref_rows, ref = te, np.zeros_like(probs); ref[te] = z['full']
            ref_rows = np.intersect1d(ref_rows, rows)
            if len(ref_rows):
                agree = (probs[ref_rows].argmax(1) == ref[ref_rows].argmax(1)).mean(); diff = np.abs(probs[ref_rows] - ref[ref_rows]).mean()
                acc = (probs[ref_rows].argmax(1) == y[ref_rows]).mean()
                print(f'{name}: {len(ref_rows)} rows vs saved predictions: same argmax on {agree:.4f}, mean abs prob difference {diff:.5f}, accuracy {acc:.4f}', flush=True)
                assert agree > 0.98 and diff < 0.005, 'recomputed predictions differ from the saved ones'
            else: print(f'{name}: no reference rows in this smoke subset', flush=True)
            if not max_rows:
                np.savez(out + '.tmp.npz', mean=mean, last=last, probs=probs, te=te, depths=np.array(DEPTHS)); os.replace(out + '.tmp.npz', out)
            print(f'{name}: {len(rows)} rows in {time.time() - T:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB' + ('' if max_rows else f' -> {out}'), flush=True)
        dout = f'{OUT}/{name}-distr.npz'
        if not max_rows and not os.path.exists(dout):
            T = time.time(); ids = tok(list(D.text), truncation=True, max_length=384)['input_ids']
            mean, last, _ = forward(tok, model, ids, np.arange(len(D)), len(labels))
            np.savez(dout + '.tmp.npz', mean=mean, last=last, ids=D.id.values); os.replace(dout + '.tmp.npz', dout)
            print(f'{name}: {len(D)} distractor rows in {time.time() - T:.0f} s -> {dout}', flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
