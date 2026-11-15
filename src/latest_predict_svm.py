"""Name That LLM: 4-view n-gram LinearSVC alone, fitted on the open pool + all of train.csv; writes submission.parquet.

Same model as src/ngram_svm_folds.py (5-fold CV in logs/cv_scores.csv), refitted here because the vectorizers are not
saved: TF-IDF views fitted on the pool only (characters 1-5, words 1-2, word shapes 1-4, function words 1-3), stacked,
one LinearSVC. Pool rows weigh 0.5 x class-balanced match_weight, train.csv rows 1.0. Besides the submission, the raw
decision scores are saved to <out>_scores.npy (test rows x 18 classes, labels sorted) for a blend.

Kaggle: CPU is enough (GPU not used), internet off, about 17 GB of RAM for the fit. Inputs: the competition data and
the public dataset crtproduction/name-that-llm-open-pool (ntl_open_pool.parquet).

Env overrides: NTL_DATA_DIR, NTL_POOL, NTL_OUT.
"""
import glob, os, re, time
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ON_KAGGLE = os.path.isdir('/kaggle/input')
C = 0.1
POOL_WEIGHT, CLIP = 0.5, 5.0
FW = set(('the a an and or but of to in on at for with by from as that which who whom whose this these those it its is are was '
          'were be been being have has had do does did not no nor so if then than there their they them he she we you i me my our '
          'your his her can could would should may might must will shall just very also however therefore thus moreover although '
          'because while when where why how what all any each every some such only even still yet into about over under between '
          'through during before after above below up down out off again further once here both few more most other own same too').split())
WORD_RE = re.compile(r"\w+|[^\w\s]")


def shape(t): return re.sub(r'[a-z]+', 'x', re.sub(r'[A-Z][a-z]*', 'X', re.sub(r'\d+', '9', t)))
def func(t): return ' '.join(w if w.lower() in FW else '_' for w in WORD_RE.findall(t))


VIEWS = {  # identical to src/ngram_svm_folds.py
    'char': (lambda: TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 5), min_df=3, sublinear_tf=True, max_features=1_000_000, dtype=np.float32), None),
    'word': (lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False, max_features=1_000_000, dtype=np.float32), None),
    'shape': (lambda: TfidfVectorizer(analyzer='char', ngram_range=(1, 4), min_df=3, sublinear_tf=True, lowercase=False, dtype=np.float32), shape),
    'func': (lambda: TfidfVectorizer(ngram_range=(1, 3), min_df=3, sublinear_tf=True, token_pattern=r"\S+", lowercase=False, dtype=np.float32), func),
}


def find_data_dir():
    if os.environ.get('NTL_DATA_DIR'): return os.environ['NTL_DATA_DIR']
    if not ON_KAGGLE: return '.'
    hits = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)
            if os.path.exists(os.path.join(os.path.dirname(p), 'test.csv'))]
    assert hits, 'competition data not found under /kaggle/input'
    return hits[0]


def find_pool():
    if os.environ.get('NTL_POOL'): return os.environ['NTL_POOL']
    if not ON_KAGGLE: return 'data/open_pool/ntl_open_pool.parquet'
    hits = glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)
    assert hits, 'attach the dataset crtproduction/name-that-llm-open-pool as a notebook input'
    return hits[0]


def sample_weights(pool, y, n_classes, clip):
    """As src/train_pool.py: clipped match_weight, every class the same total, mean 1."""
    w = np.minimum(pool.match_weight.values, clip)
    w = w / np.bincount(y, weights=w, minlength=n_classes)[y]
    return w / w.mean()


def main():
    T = time.time()
    data_dir, pool_path = find_data_dir(), find_pool()
    out_path = os.environ.get('NTL_OUT', '/kaggle/working/submission.parquet' if ON_KAGGLE else 'submission.parquet')
    train, test = pd.read_csv(f'{data_dir}/train.csv'), pd.read_csv(f'{data_dir}/test.csv')
    pool = pd.read_parquet(pool_path, columns=['text', 'model', 'match_weight'])
    labels = sorted(train.model.unique()); assert len(labels) == 18; l2i = {l: i for i, l in enumerate(labels)}
    y_p, y_t = pool.model.map(l2i).values, train.model.map(l2i).values
    assert not np.isnan(y_p.astype(float)).any(), 'pool labels differ from train.csv labels'
    print(f'data={data_dir} pool={pool_path} ({len(pool)} rows) train={len(train)} test={len(test)} C={C}', flush=True)

    parts = {'pool': [], 'train': [], 'test': []}
    for name, (make, f) in VIEWS.items():
        t0 = time.time(); v = make(); tx = (lambda s: [f(x) for x in s]) if f else list
        parts['pool'].append(v.fit_transform(tx(pool.text)))
        parts['train'].append(v.transform(tx(train.text))); parts['test'].append(v.transform(tx(test.text)))
        print(f'{name}: {len(v.vocabulary_)} features, {time.time() - t0:.0f} s', flush=True)
        del v
    Xp, Xt, Xs = (sp.hstack(parts[k], format='csr', dtype=np.float32) for k in ('pool', 'train', 'test')); del parts

    X = sp.vstack([Xp, Xt], format='csr'); del Xp
    y = np.concatenate([y_p, y_t]); w = np.concatenate([POOL_WEIGHT * sample_weights(pool, y_p, len(labels), CLIP), np.ones(len(train))])
    t0 = time.time(); svc = LinearSVC(C=C, max_iter=3000).fit(X, y, sample_weight=w)
    print(f'fit {time.time() - t0:.0f} s on {X.shape[0]} rows x {X.shape[1]} features ({svc.n_iter_} iterations)', flush=True)

    S = svc.decision_function(Xs).astype(np.float32); pred = S.argmax(1)
    sub = pd.DataFrame({'id': test.id.astype(str), 'model': [labels[i] for i in pred]})
    sub.to_parquet(out_path, index=False); np.save(out_path.replace('.parquet', '_scores.npy'), S)
    print(f'done in {(time.time() - T) / 60:.1f} min; predictions per class {np.bincount(pred, minlength=len(labels)).tolist()}', flush=True)
    print(sub.head(10).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
