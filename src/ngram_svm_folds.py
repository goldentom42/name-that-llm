"""4-view n-gram LinearSVC trained on the open pool + train.csv, scored on the same 5 prompt folds as every other model.

Views (TF-IDF, sublinear tf, fitted on the pool only, so no train.csv text shapes the vocabulary):
  char   character n-grams 1-5 inside word boundaries
  word   word and punctuation unigrams + bigrams
  shape  character 1-4-grams of the word-shape string (Xx for capitalised words, x for lower case, 9 for digits)
  func   1-3-grams over function words, every other word replaced by _
The four are stacked side by side and one LinearSVC (one-vs-rest) is fitted. Pool rows get the LLM runs' weights
(match_weight capped at 5, every class the same total) scaled to mean 0.5; train.csv rows weigh 1.0.
CPU only: the GPU is hidden and each process uses one thread.

    python src/ngram_svm_folds.py prep                   # build and save the views (once, ~15 min)
    python src/ngram_svm_folds.py fold 0 --C 0.1         # one fold -> models/ngram-svm<tag>/fold0.npz
    python src/ngram_svm_folds.py collect --C 0.1        # OOF -> oof_ngram_svm<tag>.npy (softmax of the scores)
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import argparse, re, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_pool import sample_weights

CACHE = 'cache/ngram_svm'
FW = set(('the a an and or but of to in on at for with by from as that which who whom whose this these those it its is are was '
          'were be been being have has had do does did not no nor so if then than there their they them he she we you i me my our '
          'your his her can could would should may might must will shall just very also however therefore thus moreover although '
          'because while when where why how what all any each every some such only even still yet into about over under between '
          'through during before after above below up down out off again further once here both few more most other own same too').split())
WORD_RE = re.compile(r"\w+|[^\w\s]")


def shape(t): return re.sub(r'[a-z]+', 'x', re.sub(r'[A-Z][a-z]*', 'X', re.sub(r'\d+', '9', t)))
def func(t): return ' '.join(w if w.lower() in FW else '_' for w in WORD_RE.findall(t))


VIEWS = {
    'char': (lambda: TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 5), min_df=3, sublinear_tf=True, max_features=1_000_000, dtype=np.float32), None),
    'word': (lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False, max_features=1_000_000, dtype=np.float32), None),
    'shape': (lambda: TfidfVectorizer(analyzer='char', ngram_range=(1, 4), min_df=3, sublinear_tf=True, lowercase=False, dtype=np.float32), shape),
    'func': (lambda: TfidfVectorizer(ngram_range=(1, 3), min_df=3, sublinear_tf=True, token_pattern=r"\S+", lowercase=False, dtype=np.float32), func),
}


def load_data():
    t = pd.read_csv('train.csv'); labels = sorted(t.model.unique()); l2i = {l: i for i, l in enumerate(labels)}
    pool = pd.read_parquet('data/open_pool/ntl_open_pool.parquet', columns=['text', 'model', 'match_weight'])
    return t, pool, labels, t.model.map(l2i).values, pool.model.map(l2i).values


def prep():
    t, pool, labels, y_t, y_p = load_data(); os.makedirs(CACHE, exist_ok=True)
    for name, (make, f) in VIEWS.items():
        T = time.time(); v = make()
        tx = (lambda s: [f(x) for x in s]) if f else list
        Xp = v.fit_transform(tx(pool.text)); Xt = v.transform(tx(t.text))
        sp.save_npz(f'{CACHE}/{name}_pool.npz', Xp.tocsr(), compressed=False); sp.save_npz(f'{CACHE}/{name}_train.npz', Xt.tocsr(), compressed=False)
        print(f'{name}: {Xp.shape[1]} features, {Xp.nnz / Xp.shape[0]:.0f} per pool row, {time.time() - T:.0f} s', flush=True)
    print('prep done', flush=True)


def stacked(part):
    return sp.hstack([sp.load_npz(f'{CACHE}/{n}_{part}.npz') for n in VIEWS], format='csr', dtype=np.float32)


def fold(k, C, tag):
    t, pool, labels, y_t, y_p = load_data()
    splits = list(GroupKFold(5).split(t, y_t, t.prompt_id)); tr, te = splits[k]
    Xp, Xt = stacked('pool'), stacked('train')
    w_p = 0.5 * sample_weights(pool, y_p, len(labels), 5.0)
    X = sp.vstack([Xp, Xt[tr]], format='csr'); y = np.concatenate([y_p, y_t[tr]]); w = np.concatenate([w_p, np.ones(len(tr))])
    T = time.time(); svc = LinearSVC(C=C, max_iter=3000).fit(X, y, sample_weight=w)
    S = svc.decision_function(Xt[te]).astype(np.float32); acc = (S.argmax(1) == y_t[te]).mean()
    out = f'models/ngram-svm{tag}'; os.makedirs(out, exist_ok=True)
    np.savez(f'{out}/fold{k}.npz', te=te, scores=S, n_iter=svc.n_iter_)
    print(f'fold {k}: C={C} fit {time.time() - T:.0f} s on {X.shape[0]} rows x {X.shape[1]} features, held-out accuracy {acc:.4f}', flush=True)


def collect(tag):
    t, pool, labels, y_t, y_p = load_data(); out = f'models/ngram-svm{tag}'
    S = np.zeros((len(t), len(labels)), np.float32)
    for k in range(5):
        z = np.load(f'{out}/fold{k}.npz'); S[z['te']] = z['scores']
    np.save(f'oof_ngram_svm{tag}_scores.npy', S)
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)  # argmax unchanged; temperature left to the blend
    np.save(f'oof_ngram_svm{tag}.npy', P); print(f'saved oof_ngram_svm{tag}.npy', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step', choices=['prep', 'fold', 'collect']); ap.add_argument('k', nargs='?', type=int)
    ap.add_argument('--C', type=float, default=0.1); ap.add_argument('--tag', default='')
    a = ap.parse_args(); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tag = a.tag or f'-C{a.C:g}'
    prep() if a.step == 'prep' else fold(a.k, a.C, tag) if a.step == 'fold' else collect(tag)
