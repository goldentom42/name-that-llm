"""Pseudo-labelling test for the n-gram SVM, on the 5 prompt folds: does adding the held-out fold's own passages with
labels predicted by the blend (as the test set would be inside the Kaggle run) improve the SVM and the blend?

For fold k:
  1. blend weights are fitted by hill climbing (src/blend_hill_climb.py) on the 4 other folds' OOF predictions of the
     members (8B no-pool mix, GLM mix, plain SVM); the blend's argmax on fold k is the pseudo-label, the gap between
     its best and second-best blend score the confidence. The true labels of fold k are never used.
  2. the SVM of src/ngram_svm_folds.py (same views, C, weights) is refitted on pool + the 4 other folds + the selected
     fold-k rows with their pseudo-labels, and predicts fold k.
Variants: all (every fold-k row, weight 1), half (the more confident half, weight 1), half3 (the same half, weight 3).
CPU only, one thread per process.

    python src/svm_pseudo_folds.py fold 0 --variant all      # -> models/ngram-svm-pl-all/fold0.npz
    python src/svm_pseudo_folds.py collect --variant all     # -> oof_ngram_svm-pl-all.npy
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import argparse, sys, time
import numpy as np, scipy.sparse as sp
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blend_hill_climb import run_optimization
from ngram_svm_folds import load_data, stacked
from train_pool import sample_weights

MEMBERS = ['oof_mix_Qwen3-8B-Base-ep2-nopool_full.npy', 'oof_mix_glm-4-9b-hf-L20-lr5e-5-5fold_full.npy', 'oof_ngram_svm-C0.1.npy']
VARIANTS = {'all': (1.0, 1.0), 'half': (0.5, 1.0), 'half3': (0.5, 3.0)}  # (fraction of fold-k rows kept, their weight)


def pseudo_labels(y_t, tr, te):
    """Blend scores of fold te with weights fitted on tr only -> (pseudo-label, confidence, weights)."""
    X = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS])
    assert X.shape[1] == len(y_t)
    w = run_optimization(X[:, tr], y_t[tr], X[:, te], y_t[te], MEMBERS, 200, lambda s: None)  # the val arguments only feed the (muted) log
    S = np.tensordot(w, X[:, te], axes=1); top = np.sort(S, 1)
    return S.argmax(1), top[:, -1] - top[:, -2], w


def fold(k, C, variant):
    frac, weight = VARIANTS[variant]
    t, pool, labels, y_t, y_p = load_data()
    tr, te = list(GroupKFold(5).split(t, y_t, t.prompt_id))[k]
    pl, conf, bw = pseudo_labels(y_t, tr, te)
    keep = np.argsort(-conf, kind='stable')[:int(round(frac * len(te)))]
    Xp, Xt = stacked('pool'), stacked('train')
    w_p = 0.5 * sample_weights(pool, y_p, len(labels), 5.0)
    X = sp.vstack([Xp, Xt[tr], Xt[te[keep]]], format='csr'); y = np.concatenate([y_p, y_t[tr], pl[keep]])
    w = np.concatenate([w_p, np.ones(len(tr)), np.full(len(keep), weight)])
    assert X.shape[0] == len(y) == len(w) == len(pool) + len(tr) + len(keep)
    T = time.time(); svc = LinearSVC(C=C, max_iter=3000).fit(X, y, sample_weight=w)
    S = svc.decision_function(Xt[te]).astype(np.float32); pred = S.argmax(1)
    out = f'models/ngram-svm-pl-{variant}'; os.makedirs(out, exist_ok=True)
    np.savez(f'{out}/fold{k}.npz', te=te, scores=S, pseudo=pl, conf=conf, keep=keep, blend_w=bw, n_iter=svc.n_iter_)
    used = np.zeros(len(te), bool); used[keep] = True
    print(f'fold {k} {variant}: blend weights ' + ' '.join(f'{x:.3f}' for x in bw) + f', {len(keep)} pseudo rows (weight {weight:g}), '
          f'pseudo-label accuracy {(pl[keep] == y_t[te][keep]).mean():.4f} on them ({(pl == y_t[te]).mean():.4f} on the whole fold); '
          f'fit {time.time() - T:.0f} s on {X.shape[0]} rows; SVM balanced accuracy {balanced_accuracy_score(y_t[te], pred):.4f}, '
          f'SVM = pseudo-label on {(pred[used] == pl[used]).mean():.3f} of the added rows and {(pred[~used] == pl[~used]).mean() if (~used).any() else float("nan"):.3f} of the others', flush=True)


def collect(variant):
    t, pool, labels, y_t, y_p = load_data(); out = f'models/ngram-svm-pl-{variant}'
    S = np.zeros((len(t), len(labels)), np.float32); seen = np.zeros(len(t), int)
    for k in range(5):
        z = np.load(f'{out}/fold{k}.npz'); S[z['te']] = z['scores']; seen[z['te']] += 1
    assert (seen == 1).all(), 'folds do not cover train.csv exactly once'
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    np.save(f'oof_ngram_svm-pl-{variant}.npy', P)
    f = [balanced_accuracy_score(y_t[te], S[te].argmax(1)) for _, te in GroupKFold(5).split(t, y_t, t.prompt_id)]
    print(f'ngram-svm-pl-{variant}: 5-fold mean {np.mean(f):.4f} +/- {np.std(f):.4f} | ' + ' '.join(f'{x:.3f}' for x in f) + f' -> oof_ngram_svm-pl-{variant}.npy', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step', choices=['fold', 'collect']); ap.add_argument('k', nargs='?', type=int)
    ap.add_argument('--C', type=float, default=0.1); ap.add_argument('--variant', choices=list(VARIANTS), required=True)
    a = ap.parse_args(); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    fold(a.k, a.C, a.variant) if a.step == 'fold' else collect(a.variant)
