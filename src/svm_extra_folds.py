"""Extra-data test for the n-gram SVM, on the 5 prompt folds: do the public passages that our pool (open pool Version
15) does not have improve the SVM and the blend? Inventory of the sources: do-it-next.md, plan step 7.

Extra rows (labels among the 18, 36-275 words, text not in the pool nor in train.csv, duplicates dropped), by group:
    regen   prvsiyan/prvsiyans-extended-name-that-llm-dataset, splits train_regen and train_regen_w1: the 150 train.csv
            prompts (community reconstructions) answered by the 18 LLMs; rows passing the author's filter
            (passes_funnel_regen). Each row carries its train.csv prompt_id.
    blocks  same dataset, splits new and new2 (300 + 300 new prompts, each answered by the 18 LLMs), same filter.
    dhruv   dhruvtibarewal/nlm-matched-clean, nlm_pool_v5.parquet, rows that are not prvsiyan's.
    v18     rows of the open pool Version 18 that Version 15 does not have.
A row of a later group that repeats an earlier one is dropped. No leak across folds: a regen row is used for fold k
only if its prompt is not in the held-out fold; any other extra row whose word-view cosine to a train.csv passage is
>= NEAR (the open pool's own threshold for "too similar to a train passage") is tied to that passage's prompt and
treated the same way.
The SVM is the one of src/ngram_svm_folds.py (same views with the vocabulary of the pool, C, pool weights); regen rows
weigh 1.0 like train.csv rows, the other extra rows 0.5 (the mean weight of pool rows). Weights fixed before the run.
The vectorisers were not saved by ngram_svm_folds.py: `prep` refits them on the pool and checks that they reproduce
the cached train.csv matrices before transforming the extra rows. CPU only, one thread per process.

    python src/svm_extra_folds.py prep                       # -> data/ext/extra_rows.parquet, cache/ngram_svm/*_extra.npz
    python src/svm_extra_folds.py fold 0 --variant regen     # -> models/ngram-svm-extra-regen/fold0.npz
    python src/svm_extra_folds.py collect --variant regen    # -> oof_ngram_svm-extra-regen.npy
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import argparse, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ngram_svm_folds import CACHE, VIEWS, load_data, stacked
from train_pool import sample_weights

ROWS, NEAR = 'data/ext/extra_rows.parquet', 0.3
VARIANTS = {'regen': ['regen'], 'blocks': ['blocks'], 'dhruv': ['dhruv'], 'v18': ['v18'], 'all': ['regen', 'blocks', 'dhruv', 'v18']}
WEIGHT = {'regen': 1.0, 'blocks': 0.5, 'dhruv': 0.5, 'v18': 0.5}
norm = lambda s: s.fillna('').astype(str).str.lower().str.replace(r'\W+', ' ', regex=True).str.strip()


def extra_rows(t, pool, labels):
    pv = pd.read_csv('data/ext/prvsiyan-extended/passages.csv', low_memory=False)
    ok = pv.passes_funnel_regen.astype(str).str.lower().isin(['true', '1', '1.0'])
    assert 0.5 < ok.mean() < 1, f'unexpected passes_funnel_regen values: {pv.passes_funnel_regen.unique()[:5]}'
    rg = pv[ok & pv.split.isin(['train_regen', 'train_regen_w1'])]; assert rg.source_prompt_id.isin(set(t.prompt_id)).all()
    bl = pv[ok & pv.split.isin(['new', 'new2'])]
    dh = pd.read_parquet('data/ext/nlm-matched-clean/nlm_pool_v5.parquet'); dh = dh[~norm(dh.text).isin(set(norm(pv.text)))]
    v18 = pd.read_parquet('data/open_pool_v18/ntl_open_pool.parquet', columns=['text', 'model'])
    parts = [pd.DataFrame(dict(text=d.text.values, model=d.model.values, group=g, prompt=p)) for d, g, p in
             ((rg, 'regen', rg.source_prompt_id.values), (bl, 'blocks', ''), (dh, 'dhruv', ''), (v18, 'v18', ''))]
    e = pd.concat(parts, ignore_index=True); e['key'] = norm(e.text); n0 = e.group.value_counts()
    nw = e.text.astype(str).str.split().str.len()
    e = e[e.model.isin(labels) & nw.between(36, 275) & ~e.key.isin(set(norm(pool.text))) & ~e.key.isin(set(norm(t.text)))]
    e = e.drop_duplicates('key').drop(columns='key').reset_index(drop=True)  # first group in the order above wins
    print('extra rows read / kept: ' + ', '.join(f'{g} {n0[g]} / {(e.group == g).sum()}' for g in WEIGHT), flush=True)
    return e


def prep():
    t, pool, labels, y_t, y_p = load_data(); e = extra_rows(t, pool, labels)
    for name, (make, f) in VIEWS.items():
        T = time.time(); v = make(); tx = (lambda s: [f(x) for x in s]) if f else list
        v.fit(tx(pool.text)); Xt = v.transform(tx(t.text)).tocsr(); ref = sp.load_npz(f'{CACHE}/{name}_train.npz')
        assert Xt.shape == ref.shape and abs(Xt - ref).max() < 1e-6, f'{name}: the refitted vectoriser does not reproduce the cached train.csv matrix'
        Xe = v.transform(tx(e.text)).tocsr(); sp.save_npz(f'{CACHE}/{name}_extra.npz', Xe, compressed=False)
        print(f'{name}: {Xt.shape[1]} features, cached train.csv matrix reproduced, {Xe.nnz / Xe.shape[0]:.0f} per extra row, {time.time() - T:.0f} s', flush=True)
        if name == 'word':  # rows are L2-normalised: the dot product is the cosine
            near = np.zeros(len(e), np.float32); arg = np.zeros(len(e), int)
            for s in range(0, len(e), 4000):
                S = (Xe[s:s + 4000] @ ref.T).toarray(); near[s:s + 4000] = S.max(1); arg[s:s + 4000] = S.argmax(1)
            e['cos_train'] = near; tie = (near >= NEAR) & (e.group != 'regen').values
            e.loc[tie, 'prompt'] = t.prompt_id.values[arg[tie]]
            print(f'rows tied to a train.csv prompt by cosine >= {NEAR}: ' + ', '.join(f'{g} {tie[(e.group == g).values].sum()}' for g in WEIGHT)
                  + f'; regen rows with cosine >= {NEAR} to a train.csv passage: {(near[(e.group == "regen").values] >= NEAR).mean():.3f}', flush=True)
    e.to_parquet(ROWS)
    print(pd.crosstab(e.model, e.group).to_string(), flush=True); print('prep done', flush=True)


def fold(k, C, variant):
    t, pool, labels, y_t, y_p = load_data(); l2i = {l: i for i, l in enumerate(labels)}
    tr, te = list(GroupKFold(5).split(t, y_t, t.prompt_id))[k]
    e = pd.read_parquet(ROWS); Xe = stacked('extra'); assert Xe.shape[0] == len(e)
    held = set(t.prompt_id.values[te]); assert not held & set(t.prompt_id.values[tr])
    use = np.where(e.group.isin(VARIANTS[variant]).values & ~e.prompt.isin(held).values)[0]
    Xp, Xt = stacked('pool'), stacked('train'); assert Xe.shape[1] == Xp.shape[1]
    w_p = 0.5 * sample_weights(pool, y_p, len(labels), 5.0)
    X = sp.vstack([Xp, Xt[tr], Xe[use]], format='csr'); y = np.concatenate([y_p, y_t[tr], e.model.map(l2i).values[use]])
    w = np.concatenate([w_p, np.ones(len(tr)), e.group.map(WEIGHT).values[use]])
    assert X.shape[0] == len(y) == len(w) == len(pool) + len(tr) + len(use)
    T = time.time(); svc = LinearSVC(C=C, max_iter=3000).fit(X, y, sample_weight=w)
    S = svc.decision_function(Xt[te]).astype(np.float32)
    out = f'models/ngram-svm-extra-{variant}'; os.makedirs(out, exist_ok=True)
    np.savez(f'{out}/fold{k}.npz', te=te, scores=S, n_iter=svc.n_iter_)
    print(f'fold {k} {variant}: {len(use)} extra rows (' + ', '.join(f'{g} {(e.group.values[use] == g).sum()}' for g in VARIANTS[variant])
          + f'), fit {time.time() - T:.0f} s on {X.shape[0]} rows; SVM balanced accuracy {balanced_accuracy_score(y_t[te], S.argmax(1)):.4f}', flush=True)


def collect(variant):
    t, pool, labels, y_t, y_p = load_data(); out = f'models/ngram-svm-extra-{variant}'
    S = np.zeros((len(t), len(labels)), np.float32); seen = np.zeros(len(t), int)
    for k in range(5):
        z = np.load(f'{out}/fold{k}.npz'); S[z['te']] = z['scores']; seen[z['te']] += 1
    assert (seen == 1).all(), 'folds do not cover train.csv exactly once'
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    np.save(f'oof_ngram_svm-extra-{variant}.npy', P)
    f = [balanced_accuracy_score(y_t[te], S[te].argmax(1)) for _, te in GroupKFold(5).split(t, y_t, t.prompt_id)]
    rec = pd.Series(S.argmax(1) == y_t).groupby(t.model.values).mean()
    print(f'ngram-svm-extra-{variant}: 5-fold mean {np.mean(f):.4f} +/- {np.std(f):.4f} | ' + ' '.join(f'{x:.3f}' for x in f) + f' -> oof_ngram_svm-extra-{variant}.npy\n'
          '   recall ' + ' '.join(f'{m} {r:.2f}' for m, r in rec.items()), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step', choices=['prep', 'fold', 'collect']); ap.add_argument('k', nargs='?', type=int)
    ap.add_argument('--C', type=float, default=0.1); ap.add_argument('--variant', choices=list(VARIANTS))
    a = ap.parse_args(); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    prep() if a.step == 'prep' else fold(a.k, a.C, a.variant) if a.step == 'fold' else collect(a.variant)
