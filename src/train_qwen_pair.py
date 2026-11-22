"""Pairwise reader pilot: LoRA classifier that reads a second passage written on the same prompt before the passage
to attribute. Does reading the pair bring more than the single-passage model (src/train_qwen_lora.py, same base, same
pool rows, same settings)?

Input: <partner passage> + "\\n\\n-----\\n\\n" + <target passage>, each cut to --maxlen tokens; the label is the target's
model, read at the last token (the decoder is causal: the target is read with the partner in view). A target without
a partner is given alone, exactly as in the single-passage model.
Training: the same --rows pool rows as the single-passage pilot (same sample); each one's partner is a random other
passage of its prompt_group (any model), none when the group has no other passage.
Evaluation on train.csv (never trained on), at --evals points: every row alone (`single`, comparable with the
single-passage pilot) and every row with a partner from a fixed random pairing inside its prompt (`pair`: pairs, an
odd prompt's last passage gets a random partner). Outputs:
    models/<name>/                       adapter of the last evaluation
    val_<name>_single.npy, _pair.npy     softmax probabilities of the last evaluation, aligned to train.csv rows
    logs/<name>.jsonl                    one record per evaluation

    python src/train_qwen_pair.py Qwen/Qwen2.5-1.5B --tag=-pilot
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import GroupKFold
from transformers import get_cosine_schedule_with_warmup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_pool import bucketed_batches, sample_weights
from train_qwen_lora import build

SEP = '\n\n-----\n\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base')
    ap.add_argument('--rows', type=int, default=50000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--r', type=int, default=16)
    ap.add_argument('--maxlen', type=int, default=384, help='per passage')
    ap.add_argument('--clip', type=float, default=5.0)
    ap.add_argument('--evals', type=int, default=4)
    ap.add_argument('--eval_bs', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    name = a.base.split('/')[-1] + f'-lora-pair{a.tag}'; out_dir = f'models/{name}'
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    train = pd.read_csv('train.csv'); labels = sorted(train.model.unique()); l2i = {l: i for i, l in enumerate(labels)}
    full = pd.read_parquet('data/open_pool/ntl_open_pool.parquet', columns=['text', 'model', 'match_weight', 'prompt_group'])
    pool = full.sample(a.rows, random_state=a.seed)  # the rows of the single-passage pilot (same call, same order)
    # Partner of each sampled row: a random other passage of its prompt group, from the whole pool.
    members = full.groupby('prompt_group').indices; gsize = full.groupby('prompt_group').text.transform('size').values
    pos = full.index.get_indexer(pool.index); partner = np.full(len(pool), -1)
    for i, (p, g) in enumerate(zip(pos, pool.prompt_group.values)):
        if gsize[p] > 1:
            m = members[g]; j = m[rng.randint(len(m))]
            while j == p: j = m[rng.randint(len(m))]
            partner[i] = j
    assert (full.prompt_group.values[partner[partner >= 0]] == pool.prompt_group.values[partner >= 0]).all() and (partner != pos).all()
    ctx_text = full.text.values[np.maximum(partner, 0)]
    pool = pool.reset_index(drop=True); y_pool, y_val = pool.model.map(l2i).values, train.model.map(l2i).values
    w = sample_weights(pool, y_pool, len(labels), a.clip)

    # Fixed pairing of train.csv inside each prompt, for the `pair` evaluation.
    vrng = np.random.RandomState(12345); vmate = np.full(len(train), -1)
    for p in train.prompt_id.unique():
        g = vrng.permutation(np.where(train.prompt_id.values == p)[0]); assert len(g) >= 2
        for s in range(0, len(g) - 1, 2): vmate[g[s]], vmate[g[s + 1]] = g[s + 1], g[s]
        if len(g) % 2: vmate[g[-1]] = g[vrng.randint(len(g) - 1)]
    assert (vmate >= 0).all() and (vmate != np.arange(len(train))).all() and (train.prompt_id.values[vmate] == train.prompt_id.values).all()

    tok, model = build(a.base, labels, a.r, 'cuda')
    enc = lambda s: tok(list(s), truncation=True, max_length=a.maxlen)['input_ids']
    sep = tok(SEP)['input_ids']; assert 0 < len(sep) < 8
    t_pool, c_pool, t_val = enc(pool.text), enc(ctx_text), enc(train.text)
    ids_pool = [(c_pool[i] + sep if partner[i] >= 0 else []) + t_pool[i] for i in range(len(pool))]
    ids_single, ids_pair = t_val, [t_val[j] + sep + t_val[i] for i, j in enumerate(vmate)]
    assert all(x[-len(t):] == t for x, t in zip(ids_pool[:200], t_pool[:200])), 'the target must end the sequence'
    len_pool = np.array([len(x) for x in ids_pool])
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'pool {len(pool)}: {np.mean(partner >= 0):.3f} with a partner, tokens mean {len_pool.mean():.0f} max {len_pool.max()}; trainable {n_train / 1e6:.1f}M', flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01, fused=True)
    steps = (len(pool) + a.bs - 1) // a.bs; sch = get_cosine_schedule_with_warmup(opt, steps // 20, steps)
    pad = lambda ids_all, idx: tok.pad({'input_ids': [ids_all[i] for i in idx]}, return_tensors='pt').to('cuda')

    def logits(batch):
        with torch.autocast('cuda', dtype=torch.bfloat16): return model(**batch).logits.float()

    def step(idx):
        loss = (F.cross_entropy(logits(pad(ids_pool, idx)), torch.tensor(y_pool[idx], device='cuda'), reduction='none')
                * torch.tensor(w[idx], device='cuda', dtype=torch.float32)).mean()
        if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        return loss.item()

    @torch.no_grad()
    def evaluate(ids_all):
        model.eval(); out = np.zeros((len(train), len(labels)), np.float32); order = np.argsort([len(x) for x in ids_all])
        torch.cuda.empty_cache()
        for s in range(0, len(order), a.eval_bs):
            idx = order[s:s + a.eval_bs]; out[idx] = logits(pad(ids_all, idx)).softmax(-1).cpu().numpy()
        model.train(); return out

    torch.cuda.reset_peak_memory_stats(); model.train()
    step(np.argsort(len_pool)[-a.bs:]); opt.zero_grad(set_to_none=True)  # memory probe on the longest batch
    print(f'longest batch ok, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)

    os.makedirs('logs', exist_ok=True); log, n, run_loss, T = open(f'logs/{name}.jsonl', 'a'), 0, [], time.time()
    eval_every = max(1, steps // a.evals); folds = [te for _, te in GroupKFold(5).split(train, y_val, train.prompt_id)]
    for idx in bucketed_batches(len_pool, a.bs, rng):
        n += 1; run_loss.append(step(idx))
        if n == 200: print(f'speed {200 * a.bs / (time.time() - T):.1f} rows/s -> {steps * a.bs / (200 * a.bs / (time.time() - T)) / 60:.0f} min for this run', flush=True)
        if n % eval_every == 0 or n == steps:
            P = {'single': evaluate(ids_single), 'pair': evaluate(ids_pair)}
            r = dict(step=n, ep=round(n / steps, 2), loss=round(float(np.mean(run_loss)), 4), mins=round((time.time() - T) / 60, 1))
            for k, p in P.items():
                r[k] = round(bacc(y_val, p.argmax(1)), 4); r[k + '_folds'] = [round(bacc(y_val[te], p[te].argmax(1)), 3) for te in folds]
                np.save(f'val_{name}_{k}.npy', p)
            model.save_pretrained(out_dir)
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + '\n'); log.flush(); os.fsync(log.fileno()); run_loss = []
    print(f'done, {(time.time() - T) / 60:.0f} min', flush=True)


if __name__ == '__main__':
    main()
