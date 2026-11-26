"""Does coltondowning/ntl-panel-completion (1,745 passages: gemini-3.7-flash 1,134 and qwen3.8-max 611, the two scarcest
classes of the open pool, generated through OpenRouter with the provider pinned) improve the n-gram SVM and the blend?
5 prompt folds, same SVM as src/ngram_svm_folds.py (views fitted on the pool, C=0.1, pool weights), same rules as
src/svm_extra_folds.py: rows with a label among the 18, 36-275 words, text neither in the pool nor in train.csv,
duplicates dropped; a row whose word-view cosine to a train.csv passage is >= 0.3 is tied to that passage's prompt and
left out of the fold that holds it; every panel row weighs 0.5 (the mean weight of a pool row). Weight fixed before
the run. CPU only, one thread per process.

    python src/svm_panel_folds.py prep       # -> data/ext/panel_rows.parquet, cache/ngram_svm/*_panel.npz
    python src/svm_panel_folds.py fold 0     # -> models/ngram-svm-extra-panel/fold0.npz
    python src/svm_panel_folds.py collect    # -> oof_ngram_svm-extra-panel.npy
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
from svm_extra_folds import NEAR, norm
from train_pool import sample_weights

SRC, ROWS, OUT, WEIGHT = 'data/ext/ntl-panel-completion/ntl_panel_completion.csv', 'data/ext/panel_rows.parquet', 'models/ngram-svm-extra-panel', 0.5


def prep():
    t, pool, labels, y_t, y_p = load_data()
    e = pd.read_csv(SRC)[['text', 'model']]; n0 = len(e); e['key'] = norm(e.text); nw = e.text.astype(str).str.split().str.len()
    e = e[e.model.isin(labels) & nw.between(36, 275) & ~e.key.isin(set(norm(pool.text))) & ~e.key.isin(set(norm(t.text)))]
    e = e.drop_duplicates('key').drop(columns='key').reset_index(drop=True); e['prompt'] = ''
    print(f'panel rows read / kept: {n0} / {len(e)}: {e.model.value_counts().to_dict()}', flush=True)
    for name, (make, f) in VIEWS.items():
        T = time.time(); v = make(); tx = (lambda s: [f(x) for x in s]) if f else list
        v.fit(tx(pool.text)); Xt = v.transform(tx(t.text)).tocsr(); ref = sp.load_npz(f'{CACHE}/{name}_train.npz')
        assert Xt.shape == ref.shape and abs(Xt - ref).max() < 1e-6, f'{name}: the refitted vectoriser does not reproduce the cached train.csv matrix'
        Xe = v.transform(tx(e.text)).tocsr(); sp.save_npz(f'{CACHE}/{name}_panel.npz', Xe, compressed=False)
        print(f'{name}: {Xt.shape[1]} features, cached train.csv matrix reproduced, {Xe.nnz / Xe.shape[0]:.0f} per panel row, {time.time() - T:.0f} s', flush=True)
        if name == 'word':  # rows are L2-normalised: the dot product is the cosine
            S = (Xe @ ref.T).toarray(); near = S.max(1); tie = near >= NEAR
            e['cos_train'] = near; e.loc[tie, 'prompt'] = t.prompt_id.values[S.argmax(1)[tie]]
            print(f'rows tied to a train.csv prompt by cosine >= {NEAR}: {tie.sum()}', flush=True)
    e.to_parquet(ROWS); print('prep done', flush=True)


def fold(k, C):
    t, pool, labels, y_t, y_p = load_data(); l2i = {l: i for i, l in enumerate(labels)}
    tr, te = list(GroupKFold(5).split(t, y_t, t.prompt_id))[k]
    e = pd.read_parquet(ROWS); Xe = stacked('panel'); assert Xe.shape[0] == len(e)
    held = set(t.prompt_id.values[te]); assert not held & set(t.prompt_id.values[tr])
    use = np.where(~e.prompt.isin(held).values)[0]
    Xp, Xt = stacked('pool'), stacked('train'); assert Xe.shape[1] == Xp.shape[1]
    X = sp.vstack([Xp, Xt[tr], Xe[use]], format='csr'); y = np.concatenate([y_p, y_t[tr], e.model.map(l2i).values[use]])
    w = np.concatenate([0.5 * sample_weights(pool, y_p, len(labels), 5.0), np.ones(len(tr)), np.full(len(use), WEIGHT)])
    assert X.shape[0] == len(y) == len(w) == len(pool) + len(tr) + len(use)
    T = time.time(); svc = LinearSVC(C=C, max_iter=3000).fit(X, y, sample_weight=w)
    S = svc.decision_function(Xt[te]).astype(np.float32); os.makedirs(OUT, exist_ok=True)
    np.savez(f'{OUT}/fold{k}.npz', te=te, scores=S, n_iter=svc.n_iter_)
    print(f'fold {k}: {len(use)} panel rows, fit {time.time() - T:.0f} s on {X.shape[0]} rows; SVM balanced accuracy {balanced_accuracy_score(y_t[te], S.argmax(1)):.4f}', flush=True)


def collect():
    t, pool, labels, y_t, y_p = load_data()
    S = np.zeros((len(t), len(labels)), np.float32); seen = np.zeros(len(t), int)
    for k in range(5):
        z = np.load(f'{OUT}/fold{k}.npz'); S[z['te']] = z['scores']; seen[z['te']] += 1
    assert (seen == 1).all(), 'folds do not cover train.csv exactly once'
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); np.save('oof_ngram_svm-extra-panel.npy', P)
    B = np.load('oof_ngram_svm-C0.1.npy'); splits = list(GroupKFold(5).split(t, y_t, t.prompt_id))
    for name, Q in (('baseline SVM', B), ('SVM + panel rows', P)):
        f = [balanced_accuracy_score(y_t[te], Q[te].argmax(1)) for _, te in splits]
        print(f'{name}: 5-fold mean {np.mean(f):.4f} +/- {np.std(f):.4f} | ' + ' '.join(f'{x:.3f}' for x in f), flush=True)
    rb, rp = (pd.Series(Q.argmax(1) == y_t).groupby(t.model.values).mean() for Q in (B, P))
    nb, npn = (pd.Series(Q.argmax(1)).map(dict(enumerate(labels))).value_counts() for Q in (B, P))
    print(pd.DataFrame({'recall base': rb.round(3), 'recall panel': rp.round(3), 'predicted base': nb, 'predicted panel': npn}).to_string(), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step', choices=['prep', 'fold', 'collect']); ap.add_argument('k', nargs='?', type=int)
    ap.add_argument('--C', type=float, default=0.1)
    a = ap.parse_args(); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    prep() if a.step == 'prep' else fold(a.k, a.C) if a.step == 'fold' else collect()
