"""LoRA fine-tune of a Qwen2.5 decoder as an 18-way classifier (last-token pooling) on the open pool.

Pilot:  python src/train_qwen_lora.py Qwen/Qwen2.5-1.5B --rows 50000 --epochs 1
--init_adapter continues a saved adapter (e.g. a second pool epoch, with another --seed for a new batch order).
--depths 2,4,6,8,12,16,20,24 replaces the last-token head by a multi-depth head (MultiDepthHead below).
Evaluates on train.csv several times per epoch; checkpoint selection uses the 120 selection prompts,
the 30-prompt holdout is report-only (split_prompts in train_pool.py). Outputs:
    models/<name>/           best LoRA adapter + trained score head (peft save_pretrained)
    val_<name>.npy           softmax probs of the best evaluation, aligned to train.csv rows
    val_<name>_step<n>.npy   the same at every evaluation
    logs/<name>.jsonl        one record per evaluation
With --ckpt_every N, the trainable weights, optimizer, scheduler and RNG states are saved to
models/<name>-resume.pt every N steps; rerun the same command with --resume to continue after a crash
(batches are regenerated from the seed and the done ones skipped). The file is deleted when the run ends.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup
sys.path.insert(0, os.path.dirname(__file__))
from train_pool import bucketed_batches, sample_weights, split_prompts


def check_loaded(model, adapter_dir):
    """Stop unless every LoRA and score-head tensor of the model equals the one in the adapter file."""
    saved = load_file(os.path.join(adapter_dir, 'adapter_model.safetensors'))
    have = {k: v for k, v in get_peft_model_state_dict(model).items()}
    assert set(have) == set(saved), f'{adapter_dir}: {len(set(saved) - set(have))} saved tensors not in the model, {len(set(have) - set(saved))} model tensors not saved'
    worst = max(((have[k].float().cpu() - saved[k].float()).abs().max() / saved[k].float().abs().max().clamp_min(1e-12)).item() for k in saved)
    assert worst < 1e-2, f'{adapter_dir}: loaded weights differ from the file (worst relative difference {worst:.3g})'
    print(f'adapter {adapter_dir} loaded: {len(saved)} tensors match the file (worst relative difference {worst:.2g})', flush=True)


class MultiDepthHead(torch.nn.Module):
    """Classifier on several depths of the decoder instead of the last token of the last layer: at each depth the
    hidden states are averaged over the real tokens (padding and position 0 excluded), passed through that depth's
    LayerNorm, and the concatenation goes to one linear layer. depths index `hidden_states` (0 = embeddings, d = the
    output of layer d; the last one is after the model's final norm)."""
    def __init__(self, hidden, depths, n_labels):
        super().__init__()
        self.depths = list(depths)
        self.norms = torch.nn.ModuleList(torch.nn.LayerNorm(hidden) for _ in self.depths)
        self.out = torch.nn.Linear(hidden * len(self.depths), n_labels)

    def forward(self, hidden_states, attention_mask):
        m = attention_mask.float().clone(); m[:, 0] = 0
        assert (m.sum(1) > 0).all(), 'a text with fewer than 2 tokens has nothing to pool'
        parts = []
        for d, norm in zip(self.depths, self.norms):
            h = hidden_states[d].float(); mm = m.to(h.device).unsqueeze(-1)
            parts.append(norm(((h * mm).sum(1) / mm.sum(1)).to(self.out.weight.device)))
        return self.out(torch.cat(parts, -1))


def md_head(model):
    """The multi-depth head of a PEFT model built with depths, or None. It is PEFT's wrapper: it holds the frozen
    original and the trainable copy saved with the adapter, and calls the trainable one."""
    hits = [mod for n, mod in model.named_modules() if n.endswith('md_head')]
    return hits[0] if hits else None


def logits_of(model, batch):
    """Class logits (fp32) of a tokenized batch, through the multi-depth head when the model has one."""
    head = md_head(model)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(**batch, output_hidden_states=head is not None)
    return out.logits.float() if head is None else head(out.hidden_states, batch['attention_mask'])


def build(base, labels, r, device, keep=0, init=None, nf4=False, depths=None):
    """depths: attach a MultiDepthHead on these hidden-state depths (trained and saved with the adapter as `md_head`;
    the model's own `score` head is then unused and stays at its initial values).
    keep > 0: only the first `keep` decoder layers are kept (dropped before the model goes to the GPU).
    init: a saved adapter folder to continue from (its LoRA and score head) instead of a fresh LoRA.
    nf4: the frozen base linear layers are loaded in 4-bit NF4 (QLoRA, bitsandbytes, bf16 compute); the score head,
    embeddings and norms stay bf16, the LoRA and score head train in fp32 as usual."""
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    q = {}
    if nf4:
        from transformers import BitsAndBytesConfig
        q = dict(device_map={'': device}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=['score']))
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(labels), dtype=torch.bfloat16, **q,
        id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)})
    model.config.pad_token_id = tok.pad_token_id
    if keep:
        inner = model.base_model; assert keep <= len(inner.layers), f'{base} has only {len(inner.layers)} layers'
        inner.layers = inner.layers[:keep]; model.config.num_hidden_layers = keep
        if getattr(model.config, 'layer_types', None): model.config.layer_types = model.config.layer_types[:keep]
    # Without this, a 16 x 384-token batch needs more than 24 GB of activations (28 layers, 8960-wide MLP).
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    linear = {n.split('.')[-1] for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
    targets = [t for t in ('q_proj', 'k_proj', 'v_proj', 'qkv_proj', 'o_proj', 'gate_proj', 'up_proj', 'gate_up_proj', 'down_proj') if t in linear]  # qkv_proj: Phi-3 / Phi-4-mini fuse the three attention projections
    if depths:
        n_layers = len(model.base_model.layers)
        assert all(0 < d <= n_layers for d in depths) and list(depths) == sorted(set(depths)), f'depths {depths} vs {n_layers} layers'
        model.md_head = MultiDepthHead(model.config.hidden_size, depths, len(labels))
    print(f'LoRA targets: {targets}', flush=True)
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, task_type='SEQ_CLS',
                     target_modules=targets,
                     modules_to_save=['score'] + (['md_head'] if depths else []))
    model = PeftModel.from_pretrained(model, init, is_trainable=True) if init else get_peft_model(model, cfg)
    if init: check_loaded(model, init)
    if depths:
        head = md_head(model); assert head is not None, 'multi-depth head missing'
        live = [p for n, p in head.named_parameters() if 'modules_to_save' in n]
        assert len(live) == 2 * len(depths) + 2 and all(p.requires_grad for p in live), 'multi-depth head: trainable copy missing or frozen'
        assert any('md_head' in k for k in get_peft_model_state_dict(model)), 'multi-depth head would not be saved with the adapter'
    for p in model.parameters():  # frozen base stays bf16; trainable LoRA + head in fp32 for AdamW
        if p.requires_grad: p.data = p.data.float()
    if nf4:  # already on the GPU (device_map); check the base really is 4-bit and the head is not
        import bitsandbytes as bnb
        n4 = sum(isinstance(mod, bnb.nn.Linear4bit) for mod in model.modules())
        assert n4 > 0, 'nf4 requested but no 4-bit linear layer in the model'
        assert not any(isinstance(mod, bnb.nn.Linear4bit) for n, mod in model.named_modules() if n.endswith('score') or '.score.' in n), 'score head was quantized'
        print(f'nf4: {n4} linear layers in 4-bit, {torch.cuda.memory_allocated() / 2**30:.1f} GiB on the GPU', flush=True)
        return tok, model
    return tok, model.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base')
    ap.add_argument('--rows', type=int, default=50000, help='pool rows to sample (0 = all)')
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--r', type=int, default=16)
    ap.add_argument('--maxlen', type=int, default=384)
    ap.add_argument('--clip', type=float, default=5.0)
    ap.add_argument('--evals', type=int, default=4)
    ap.add_argument('--eval_bs', type=int, default=64, help='batch size of the evaluations on train.csv (lower it when the model nearly fills the GPU)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--keep_layers', type=int, default=0, help='keep only the first N decoder layers (0 = all); adds -L<N> to the name')
    ap.add_argument('--ckpt_every', type=int, default=0, help='save a resume checkpoint every N steps (0 = never)')
    ap.add_argument('--init_adapter', default='', help='continue from this saved adapter (e.g. a second pool epoch) instead of a fresh LoRA')
    ap.add_argument('--nf4', action='store_true', help='load the frozen base in 4-bit NF4 (QLoRA) to fit bigger models on 24 GB')
    ap.add_argument('--depths', default='', help='comma-separated hidden-state depths for the multi-depth head, e.g. 2,4,6,8,12,16,20,24 (default: last-token head)')
    ap.add_argument('--opt', default='adamw', choices=['adamw', 'sf'], help='adamw: AdamW + cosine schedule with 5%% warm-up (default); sf: schedule-free AdamW (schedulefree package), same lr / weight decay / warm-up steps, no schedule; evaluations and the saved adapter use its averaged weights')
    ap.add_argument('--classes', default='', help='comma-separated subset of the train.csv classes: a specialist trained on the pool rows of these classes only (head with that many outputs); val_<name>.npy keeps one row per train.csv passage but only these classes as columns, and the logged scores count only the train.csv passages of these classes')
    ap.add_argument('--resume', action='store_true', help='continue from models/<name>-resume.pt if it exists')
    ap.add_argument('--new', default='', help='comma-separated groups of data/ext/new_rows.parquet (src/build_new_rows.py) added to the pool, e.g. claude_panel,panel,blocks1,pool_latest')
    ap.add_argument('--extra', default='', help='comma-separated groups of data/ext/extra_rows.parquet (src/svm_extra_folds.py prep) added to the pool, e.g. blocks,dhruv,v18; never regen (train.csv prompts)')
    a = ap.parse_args()

    name = a.base.split('/')[-1] + (f'-L{a.keep_layers}' if a.keep_layers else '') + f'-lora{a.tag}'
    os.makedirs('logs', exist_ok=True); out_dir = f'models/{name}'
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    train = pd.read_csv('train.csv'); labels = sorted(train.model.unique()); l2i = {l: i for i, l in enumerate(labels)}
    pool = pd.read_parquet('data/open_pool/ntl_open_pool.parquet', columns=['text', 'model', 'match_weight'])
    if a.extra:
        # Public passages the pool (Version 15) does not have. match_weight: the open pool's own (Version 18) for v18 rows, 1.0 otherwise.
        groups = a.extra.split(','); assert 'regen' not in groups, 'regen rows answer train.csv prompts: mixing stage only, by fold'
        e = pd.read_parquet('data/ext/extra_rows.parquet'); assert set(groups) <= set(e.group), f'unknown group in {groups}'
        e = e[e.group.isin(groups)]; assert (e.prompt == '').all() and e.model.isin(labels).all() and not e.text.isin(set(pool.text)).any()
        v18 = pd.read_parquet('data/open_pool_v18/ntl_open_pool.parquet', columns=['text', 'match_weight']).drop_duplicates('text').set_index('text').match_weight
        mw = e.text.map(v18).where((e.group == 'v18').values, 1.0); assert mw.notna().all()
        n0 = len(pool); pool = pd.concat([pool, pd.DataFrame(dict(text=e.text.values, model=e.model.values, match_weight=mw.values))], ignore_index=True)
        print(f'extra rows added to the {n0} pool rows: ' + ', '.join(f'{g} {(e.group == g).sum()}' for g in groups) + f'; match_weight mean {mw.mean():.2f} (pool {pool.match_weight[:n0].mean():.2f})', flush=True)
    if a.new:
        # Public passages found on 2026-11-25 (src/build_new_rows.py): none near a train.csv passage; match_weight is in the file.
        groups = a.new.split(','); e = pd.read_parquet('data/ext/new_rows.parquet'); assert set(groups) <= set(e.group), f'unknown group in {groups}'
        e = e[e.group.isin(groups)]; assert (e.prompt == '').all() and e.model.isin(labels).all() and not e.text.isin(set(pool.text)).any() and not e.text.isin(set(train.text)).any()
        n0 = len(pool); pool = pd.concat([pool, e[['text', 'model', 'match_weight']]], ignore_index=True)
        print(f'new rows added to the {n0} pool rows: ' + ', '.join(f'{g} {(e.group == g).sum()}' for g in groups) + f'; match_weight mean {e.match_weight.mean():.2f} (pool {pool.match_weight[:n0].mean():.2f})', flush=True)
    if a.classes:
        # Specialist: only these classes, in the pool and in the head. Rows of other classes are dropped from the pool.
        cl = sorted(a.classes.split(',')); assert len(cl) >= 2 and set(cl) <= set(labels), f'unknown class in {cl}'
        n0 = len(pool); labels = cl; l2i = {l: i for i, l in enumerate(labels)}
        pool = pool[pool.model.isin(labels)].reset_index(drop=True)
        print(f'specialist on {len(labels)} classes: {len(pool)} of the {n0} rows kept: ' + ', '.join(f'{l} {(pool.model == l).sum()}' for l in labels), flush=True)
    if a.rows: pool = pool.sample(a.rows, random_state=a.seed).reset_index(drop=True)
    in_cls = train.model.isin(labels).values  # all True without --classes
    y_pool, y_val = pool.model.map(l2i).values, train.model.map(l2i).fillna(-1).astype(int).values
    w = sample_weights(pool, y_pool, len(labels), a.clip); held = split_prompts(train.prompt_id.values)
    if a.classes: print(f'scores below: the {in_cls.sum()} train.csv passages of these classes ({(in_cls & ~held).sum()} in the selection prompts)', flush=True)

    depths = [int(d) for d in a.depths.split(',')] if a.depths else None
    tok, model = build(a.base, labels, a.r, 'cuda', a.keep_layers, a.init_adapter or None, a.nf4, depths)
    if depths: print(f'multi-depth head on depths {depths}: {sum(p.numel() for p in md_head(model).parameters() if p.requires_grad) / 1e6:.2f}M trainable parameters', flush=True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    enc = lambda s: tok(list(s), truncation=True, max_length=a.maxlen)['input_ids']
    ids_pool, ids_val = enc(pool.text), enc(train.text)
    len_pool, len_val = np.array([len(x) for x in ids_pool]), np.array([len(x) for x in ids_val])
    print(f'pool {len(pool)} trainable {n_train / 1e6:.1f}M tokens mean {len_pool.mean():.0f} max {len_pool.max()}', flush=True)

    steps_ep = (len(pool) + a.bs - 1) // a.bs; steps = steps_ep * a.epochs
    if a.opt == 'sf':
        # Schedule-free AdamW (Defazio et al. 2024): no schedule. The model holds the gradient point in train mode and
        # the averaged weights in eval mode: opt.eval() before every evaluation / adapter save, opt.train() after.
        import schedulefree
        opt = schedulefree.AdamWScheduleFree([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01, warmup_steps=steps // 20)
        sch = None; opt.train()
        print(f'optimizer: schedule-free AdamW, lr {a.lr:g}, weight decay 0.01, warm-up {steps // 20} steps, no schedule', flush=True)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01, fused=True)
        sch = get_cosine_schedule_with_warmup(opt, steps // 20, steps)
    pad = lambda ids_all, idx: tok.pad({'input_ids': [ids_all[i] for i in idx]}, return_tensors='pt').to('cuda')

    def step(idx):
        lg = logits_of(model, pad(ids_pool, idx))
        loss = (F.cross_entropy(lg, torch.tensor(y_pool[idx], device='cuda'), reduction='none')
                * torch.tensor(w[idx], device='cuda', dtype=torch.float32)).mean()
        if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); sch and sch.step(); opt.zero_grad(set_to_none=True)
        return loss.item()

    @torch.no_grad()
    def evaluate():
        model.eval(); out = np.zeros((len(train), len(labels)), np.float32); order = np.argsort(len_val)
        torch.cuda.empty_cache()  # hand the training step's cached blocks back before the larger evaluation batches
        for s in range(0, len(order), a.eval_bs):
            idx = order[s:s + a.eval_bs]
            out[idx] = logits_of(model, pad(ids_val, idx)).softmax(-1).cpu().numpy()
        model.train(); return out

    # Memory probe: the longest batch first, so an OOM shows up in seconds rather than mid-run.
    torch.cuda.reset_peak_memory_stats(); model.train()
    step(np.argsort(len_pool)[-a.bs:]); opt.zero_grad(set_to_none=True)
    print(f'longest batch ok, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)

    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    resume_path, start, best = f'models/{name}-resume.pt', 0, -1.0
    if a.resume and os.path.exists(resume_path):
        st = torch.load(resume_path, map_location='cuda', weights_only=False)
        for k, v in st['params'].items(): trainable[k].data.copy_(v)
        assert st.get('opt_kind', 'adamw') == a.opt, f"resume checkpoint was written with --opt {st.get('opt_kind', 'adamw')}"
        opt.load_state_dict(st['opt']); sch and sch.load_state_dict(st['sch'])
        if a.opt == 'sf': assert all(g['train_mode'] for g in opt.param_groups), 'schedule-free checkpoint not saved in train mode'
        torch.set_rng_state(st['cpu_rng'].cpu()); torch.cuda.set_rng_state(st['cuda_rng'].cpu())
        start, best = st['n'], st['best']
        print(f'resumed from step {start} of {steps}, best select so far {best:.4f}', flush=True)
    elif a.resume:
        print(f'--resume: no {resume_path}, starting from scratch', flush=True)

    def save_resume(n):
        st = dict(params={k: p.detach().cpu() for k, p in trainable.items()}, opt=opt.state_dict(), sch=sch.state_dict() if sch else None, opt_kind=a.opt,
                  cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), n=n, best=best)
        torch.save(st, resume_path + '.tmp'); os.replace(resume_path + '.tmp', resume_path)  # never a half-written file

    log, n, run_loss, T = open(f'logs/{name}.jsonl', 'a'), 0, [], time.time()
    eval_every = max(1, steps_ep // a.evals)
    for ep in range(a.epochs):
        for idx in bucketed_batches(len_pool, a.bs, rng):  # same seed -> same batches, so a resumed run skips the done ones
            n += 1
            if n <= start: continue
            run_loss.append(step(idx))
            if n == start + 200: print(f'speed {200 * a.bs / (time.time() - T):.1f} rows/s -> {(steps - start) * a.bs / (200 * a.bs / (time.time() - T)) / 60:.0f} min for this run', flush=True)
            if n % eval_every == 0 or n == steps:
                if a.opt == 'sf': opt.eval()  # averaged weights for the evaluation and for the adapter saved below
                P = evaluate(); ok = P.argmax(1) == y_val; pred = P.argmax(1)
                r = dict(step=n, ep=round(n / steps_ep, 2), loss=round(float(np.mean(run_loss)), 4),
                         select=round(ok[~held & in_cls].mean(), 4), holdout=round(ok[held & in_cls].mean(), 4), all=round(ok[in_cls].mean(), 4),
                         min_class_preds=int(np.bincount(pred[in_cls], minlength=len(labels)).min()),
                         max_class_preds=int(np.bincount(pred[in_cls], minlength=len(labels)).max()), mins=round((time.time() - T) / 60, 1))
                np.save(f'val_{name}_step{n}.npy', P)  # every evaluation kept, to study the curve and blends later
                saved = r['select'] > best
                if saved:
                    best = r['select']; model.save_pretrained(out_dir); tok.save_pretrained(out_dir); np.save(f'val_{name}.npy', P)
                    if depths: json.dump(dict(depths=depths, pooling='mean over real tokens without position 0, LayerNorm per depth, concat, linear'), open(f'{out_dir}/md_head.json', 'w'))
                if a.opt == 'sf': opt.train()  # back to the gradient point before the next step or resume checkpoint
                print(json.dumps(r) + (' *' if saved else ''), flush=True); log.write(json.dumps(r) + '\n'); log.flush(); os.fsync(log.fileno())
                run_loss = []
            if a.ckpt_every and n % a.ckpt_every == 0 and n < steps:
                save_resume(n); print(f'resume checkpoint at step {n}, {(time.time() - T) / 60:.0f} min', flush=True)
    if os.path.exists(resume_path): os.remove(resume_path)
    print(f'done, best select {best:.4f}, {(time.time() - T) / 60:.0f} min', flush=True)


if __name__ == '__main__':
    main()
