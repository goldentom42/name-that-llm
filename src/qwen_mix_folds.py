"""Does in-domain data help the Qwen LoRA classifier? 2-fold test on train.csv, grouped by prompt.

For each fold: continue training the pool-trained adapter (--adapter, default models/Qwen2.5-1.5B-lora-full) on
the other fold's train.csv rows (repeated --repeat times) mixed with --pool_rows fresh pool rows,
then predict the held fold. Together the folds give out-of-fold predictions for every train.csv
row, comparable with val_<adapter name>.npy (pool only). Evaluated at 50% and 100% of
the schedule. Outputs oof_qwen_mix<tag>_half.npy / _full.npy (oof_mix_<base name><tag>_* for another
--base) and logs/qwen_mix.jsonl.
With --final: one run on all train.csv rows (same recipe), adapter saved to models/<base name>-lora-mix<tag>/.
--folds sets the number of folds (default 2; 5 is the standard for scoring). With --save_folds each fold's adapter and
held-out predictions go to models/<base name>-lora-mix<tag>-fold<k>/; a rerun skips the folds already finished.
--matched FILE adds the rows of a parquet file (text, model; e.g. src/build_matched_rows.py: public passages in the
host's request format) once to every fit's training set. --balance weights the loss so that every class has the same
total weight in the fit (needed when the added rows cover only some classes, or those classes get over-predicted).

    python src/qwen_mix_folds.py --repeat 5 --pool_rows 20000 --lr 3e-5
    python src/qwen_mix_folds.py --base Qwen/Qwen3-4B-Base --adapter models/Qwen3-4B-Base-lora-full
    python src/qwen_mix_folds.py --base zai-org/glm-4-9b-hf --keep_layers 20 --adapter models/glm-4-9b-hf-L20-lora-full
"""
import argparse, json, os, re, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from peft import PeftModel
from safetensors import safe_open
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup
sys.path.insert(0, os.path.dirname(__file__))
from train_pool import bucketed_batches, sample_weights, split_prompts
from train_qwen_lora import check_loaded

DEFAULT_BASE = 'Qwen/Qwen2.5-1.5B'


def adapter_layers(ADAPTER):
    """Number of decoder layers the adapter's LoRA weights cover (highest layer index + 1)."""
    keys = safe_open(os.path.join(ADAPTER, 'adapter_model.safetensors'), 'pt').keys()
    return 1 + max(int(m.group(1)) for k in keys if (m := re.search(r'\.layers\.(\d+)\.', k)))


def load(labels, BASE, ADAPTER, device, keep=0):
    """keep > 0: only the first `keep` decoder layers are kept, as in train_qwen_lora.py --keep_layers."""
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    m = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(labels), dtype=torch.bfloat16,
        id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)})
    m.config.pad_token_id = tok.pad_token_id
    inner = m.base_model
    if keep:
        assert keep <= len(inner.layers), f'{BASE} has only {len(inner.layers)} layers'
        inner.layers = inner.layers[:keep]; m.config.num_hidden_layers = keep
        if getattr(m.config, 'layer_types', None): m.config.layer_types = m.config.layer_types[:keep]
    n = adapter_layers(ADAPTER)
    assert n == len(inner.layers), f'{ADAPTER} covers {n} layers, the model has {len(inner.layers)}: set --keep_layers {n}'
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    m = PeftModel.from_pretrained(m, ADAPTER, is_trainable=True)
    check_loaded(m, ADAPTER)
    for p in m.parameters():
        if p.requires_grad: p.data = p.data.float()
    return tok, m.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=DEFAULT_BASE)
    ap.add_argument('--adapter', default='models/Qwen2.5-1.5B-lora-full', help='pool-trained LoRA adapter to continue')
    ap.add_argument('--repeat', type=int, default=5, help='times each in-fold train.csv row is seen')
    ap.add_argument('--pool_rows', type=int, default=20000)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--maxlen', type=int, default=384)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--final', action='store_true', help='train once on all train.csv rows + pool, save the adapter')
    ap.add_argument('--folds', type=int, default=2)
    ap.add_argument('--save_folds', action='store_true', help='save each fold (adapter + predictions); a rerun skips finished folds')
    ap.add_argument('--opt', default='adamw', choices=['adamw', 'sf'], help='adamw: AdamW + cosine schedule with 5%% warm-up (default); sf: schedule-free AdamW (schedulefree package), same lr / weight decay / warm-up steps, no schedule; predictions and saved adapters use its averaged weights')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--only_folds', default='', help='comma list, e.g. 0: run only these folds (needs --save_folds; no OOF files written)')
    ap.add_argument('--keep_layers', type=int, default=0, help='keep only the first N decoder layers (0 = all), as the pool run did; adds -L<N> to the names')
    ap.add_argument('--max_prompts', type=int, default=0, help='use only the first N prompts (smoke test)')
    ap.add_argument('--matched', default='', help='parquet file (text, model) whose rows are added once to every fit, weight 1')
    ap.add_argument('--balance', action='store_true', help='class weights so that every class has the same total loss weight in the fit (mean weight unchanged)')
    a = ap.parse_args()

    t = pd.read_csv('train.csv'); labels = sorted(t.model.unique()); l2i = {l: i for i, l in enumerate(labels)}
    held = split_prompts(t.prompt_id.values); keep = np.ones(len(t), bool)
    if a.max_prompts: keep = t.prompt_id.isin(t.prompt_id.unique()[:a.max_prompts]).values
    t, held = t[keep].reset_index(drop=True), held[keep]
    y_t = t.model.map(l2i).values
    pool = pd.read_parquet('data/open_pool/ntl_open_pool.parquet', columns=['text', 'model', 'match_weight'])
    # A fresh random sample (every pool row was already seen once in the first epoch).
    pool = pool.sample(a.pool_rows, random_state=a.seed + 1).reset_index(drop=True)
    y_p = pool.model.map(l2i).values.astype(np.int64)  # --pool_rows 0: train.csv rows only (an empty map is dtype object)
    w_p = sample_weights(pool, y_p, len(labels), 5.0) if len(pool) else np.zeros(0, np.float32)
    matched = pd.read_parquet(a.matched, columns=['text', 'model']) if a.matched else pd.DataFrame({'text': [], 'model': []})
    assert matched.model.isin(labels).all() and not matched.text.isin(set(t.text)).any(), 'matched rows: unknown label or a train.csv passage'
    y_m = matched.model.map(l2i).values.astype(np.int64)
    base_name = a.base.rstrip('/').split('/')[-1] + (f'-L{a.keep_layers}' if a.keep_layers else '')
    oof_prefix = 'oof_qwen_mix' if a.base == DEFAULT_BASE else f'oof_mix_{base_name}'  # keep the 1.5B file names
    base = np.load(f"val_{os.path.basename(a.adapter.rstrip('/'))}.npy")[keep]
    oof = {'half': np.zeros((len(t), len(labels)), np.float32), 'full': np.zeros((len(t), len(labels)), np.float32)}
    log = open('logs/qwen_mix.jsonl', 'a'); T = time.time()

    only = {int(x) for x in a.only_folds.split(',') if x}
    assert not only or (a.save_folds and not a.final), '--only_folds needs --save_folds (and not --final)'
    splits = [(np.arange(len(t)), np.array([], int))] if a.final else list(GroupKFold(a.folds).split(t, y_t, t.prompt_id))
    for f, (tr, te) in enumerate(splits):
        fold_dir = f'models/{base_name}-lora-mix{a.tag}-fold{f}'; fold_done = f'{fold_dir}/oof.npz'
        if only and f not in only: continue
        if a.save_folds and os.path.exists(fold_done):
            z = np.load(fold_done); assert np.array_equal(z['te'], te), 'fold split changed'
            for k in oof: oof[k][te] = z[k]
            print(f'fold {f}: already finished, predictions loaded from {fold_done}', flush=True); continue
        torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed + f)
        tok, model = load(labels, a.base, a.adapter, a.device, a.keep_layers)
        enc = lambda s: tok(list(s), truncation=True, max_length=a.maxlen)['input_ids']
        ids_t, ids_p, ids_m = enc(t.text), (enc(pool.text) if len(pool) else []), (enc(matched.text) if len(matched) else [])
        # Mixed training set: pool rows (class-balanced weights, mean 1) + in-fold train rows x repeat (weight 1) + matched rows (weight 1).
        ids = ids_p + [ids_t[i] for i in np.tile(tr, a.repeat)] + ids_m
        y = np.concatenate([y_p, np.tile(y_t[tr], a.repeat), y_m])
        w = np.concatenate([w_p, np.ones(len(tr) * a.repeat), np.ones(len(matched))]).astype(np.float32)
        if a.balance:  # every class the same total weight; the mean weight stays what it was
            tot = np.bincount(y, weights=w, minlength=len(labels)); assert (tot > 0).all()
            w = (w * (tot.mean() / tot)[y]).astype(np.float32); bal = np.bincount(y, weights=w, minlength=len(labels))
            assert np.allclose(bal, bal.mean(), rtol=1e-4)
            print(f'class balance: rows per class {int(np.bincount(y).min())} to {int(np.bincount(y).max())}, class weights {(tot.mean() / tot).min():.3f} to {(tot.mean() / tot).max():.3f}, mean row weight {w.mean():.3f}', flush=True)
        lens = np.array([len(x) for x in ids])
        steps = (len(ids) + a.bs - 1) // a.bs
        if a.opt == 'sf':  # as in train_qwen_lora.py: opt.eval() before every prediction / adapter save, opt.train() after
            import schedulefree
            opt = schedulefree.AdamWScheduleFree([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01, warmup_steps=steps // 20)
            sch = None; opt.train()
            print(f'optimizer: schedule-free AdamW, lr {a.lr:g}, weight decay 0.01, warm-up {steps // 20} steps, no schedule', flush=True)
        else:
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01, fused=True)
            sch = get_cosine_schedule_with_warmup(opt, steps // 20, steps)
        pad = lambda seqs: tok.pad({'input_ids': seqs}, return_tensors='pt').to(a.device)

        @torch.no_grad()
        def predict():
            model.eval(); out = np.zeros((len(te), len(labels)), np.float32); order = np.argsort([len(ids_t[i]) for i in te])
            for s in range(0, len(order), 64):
                j = order[s:s + 64]
                with torch.autocast(a.device, dtype=torch.bfloat16):
                    out[j] = model(**pad([ids_t[i] for i in te[j]])).logits.float().softmax(-1).cpu().numpy()
            model.train(); return out

        print(f'fold {f}: train rows {len(tr)} x{a.repeat} + pool {len(pool)}' + (f' + matched {len(matched)}' if a.matched else '') + f' = {len(ids)}, {steps} steps', flush=True)
        model.train(); n = 0; run_loss = []; t0 = time.time()
        for idx in bucketed_batches(lens, a.bs, rng):
            with torch.autocast(a.device, dtype=torch.bfloat16):
                lg = model(**pad([ids[i] for i in idx])).logits
            loss = (F.cross_entropy(lg.float(), torch.tensor(y[idx], device=a.device), reduction='none')
                    * torch.tensor(w[idx], device=a.device)).mean()
            if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sch and sch.step(); opt.zero_grad(set_to_none=True); run_loss.append(loss.item()); n += 1
            if n in (50, 200):  # measured speed, to check a launch
                el = time.time() - t0; print(f'step {n}/{steps}: loss {np.mean(run_loss[-50:]):.4f}, {el / n:.2f} s/step -> {el / n * steps / 60:.0f} min for this fit, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
            if not a.final and n in (steps // 2, steps):
                if a.opt == 'sf': opt.eval()  # averaged weights
                stage = 'half' if n < steps else 'full'; P = predict(); oof[stage][te] = P
                if a.opt == 'sf': opt.train()
                ok, ok0 = P.argmax(1) == y_t[te], base[te].argmax(1) == y_t[te]
                r = dict(fold=f, stage=stage, step=n, loss=round(float(np.mean(run_loss)), 4), acc=round(ok.mean(), 4),
                         pool_only_acc=round(ok0.mean(), 4), mins=round((time.time() - T) / 60, 1), **vars(a))
                print(json.dumps(r), flush=True); log.write(json.dumps(r) + '\n'); log.flush(); os.fsync(log.fileno()); run_loss = []
        if a.opt == 'sf': opt.eval()  # the adapters saved below hold the averaged weights
        if a.final:
            out = f'models/{base_name}-lora-mix{a.tag}'; model.save_pretrained(out)
            print(f'saved {out}: {n} steps, last-500 loss {np.mean(run_loss[-500:]):.4f}, {(time.time() - T) / 60:.0f} min', flush=True); return
        if a.save_folds:  # the predictions file is written last: its presence means the fold is complete
            model.save_pretrained(fold_dir)
            np.savez(fold_done + '.tmp.npz', te=te, half=oof['half'][te], full=oof['full'][te]); os.replace(fold_done + '.tmp.npz', fold_done)
        del model, opt; torch.cuda.empty_cache()

    if only:  # partial run: the fold files are kept, a later run without --only_folds completes the OOF
        print(f'folds {sorted(only)} done, {(time.time() - T) / 60:.0f} min', flush=True); return
    for stage, P in oof.items():
        np.save(f'{oof_prefix}{a.tag}_{stage}.npy', P); ok = P.argmax(1) == y_t
        r = dict(fold='all', stage=stage, select=round(ok[~held].mean(), 4), holdout=round(ok[held].mean(), 4), all=round(ok.mean(), 4), **vars(a))
        print(json.dumps(r), flush=True); log.write(json.dumps(r) + '\n')
    ok0 = base.argmax(1) == y_t
    print(f'pool only: select {ok0[~held].mean():.4f} holdout {ok0[held].mean():.4f} all {ok0.mean():.4f}; {(time.time() - T) / 60:.0f} min', flush=True)


if __name__ == '__main__':
    main()
