"""Label spreading test: can the test set's own structure correct predictions? Passages by the same LLM may resemble
each other in the 8B's features; spreading each passage's predicted probabilities to its nearest neighbours (and
theirs) would then fix isolated errors. No labels of the scored passages are used, no model is trained.

Test sets (features: src/center_probe_extract.py, each row from an adapter that never trained on it):
    fold   the 540 passages of one held-out prompt fold, features of that fold's adapter (30 passages per LLM);
    all    all 2,699 train.csv passages at once (150 per LLM; five adapters, feature spaces assumed close).
The real test set has ~4,000 passages (~220 per LLM) on prompts with few passages each, so neighbours on the same
prompt are excluded from the graph: a passage can only be linked to passages on other prompts.
Graph: cosine similarity of the features minus the test-set mean, k nearest neighbours (symmetrised), similarity as
weight. Spreading (Zhou et al. 2004): F = (1 - alpha) (I - alpha S)^-1 Y0 with S the normalised graph and Y0 the base
probabilities; alpha = 0 is the base. Features: `last` (last token of the final layer, what the classifier head
reads), `mean36` (mean over tokens, final layer), `both`, and `probs` (the base's own log-probabilities).
Bases: the 8B no-pool OOF, and the 3-member blend (weights fitted without the scored fold; softmax of its score).
The configuration (features, k, alpha; the base itself is a candidate) is chosen for fold k on the 4 other folds.
`purity` = share of a passage's 10 nearest neighbours that have its true label. Balanced accuracy, 5 prompt folds. CPU.

    python src/label_spread_probe.py
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blend_hill_climb import run_optimization
from center_probe import MEMBERS, feats
from center_probe_extract import DEPTHS, FOLDS

KS, ALPHAS = [10, 30], [0.2, 0.5, 0.8, 0.95]
FEATS = ['last', 'mean36', 'both', 'probs']


def sims(X, prompts):
    """Cosine similarity of the rows of X minus their mean; -inf on the diagonal and between rows of the same prompt."""
    X = X - X.mean(0); X = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-9)
    S = X @ X.T; S[prompts[:, None] == prompts[None, :]] = -np.inf
    return S


def spread(S, Y0, k, alpha):
    n = len(S); nn = np.argpartition(-S, k, axis=1)[:, :k]; W = np.zeros((n, n))
    r = np.repeat(np.arange(n), k); W[r, nn.ravel()] = np.maximum(S[r, nn.ravel()], 0)
    W = np.maximum(W, W.T); d = W.sum(1).clip(1e-9); Sn = W / np.sqrt(d[:, None] * d[None, :])
    return (1 - alpha) * np.linalg.solve(np.eye(n) - alpha * Sn, Y0)


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv'); labels = sorted(t.model.unique()); y = t.model.map({l: i for i, l in enumerate(labels)}).values
    prompts = np.unique(t.prompt_id.values, return_inverse=True)[1]; N = len(t); splits = list(GroupKFold(5).split(t, y, prompts))  # prompt codes
    fold_of = np.zeros(N, int)
    for k, (_, te) in enumerate(splits): fold_of[te] = k
    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS]); assert Xm.shape[1] == N
    Fk = [feats(n)[0] for n in FOLDS]; H = Fk[0].shape[1] // (len(DEPTHS) + 1)
    Fh = np.zeros_like(Fk[0])
    for k in range(5): Fh[splits[k][1]] = Fk[k][splits[k][1]]
    W = [run_optimization(Xm[:, tr], y[tr], Xm[:, te], y[te], MEMBERS, 200, lambda s: None) for tr, te in splits]
    B = np.zeros_like(Xm[0])
    for k, (_, te) in enumerate(splits): B[te] = np.tensordot(W[k], Xm[:, te], axes=1)
    sm = lambda L: np.exp(L - L.max(1, keepdims=True)) / np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)
    bases = {'8B alone': np.exp(Xm[0]), '3-member blend': sm(B)}
    block = {'last': slice(5 * H, 6 * H), 'mean36': slice(4 * H, 5 * H), 'both': slice(4 * H, 6 * H)}
    fmt = lambda f: f'{100 * np.mean(f):.2f}% (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    per_fold = lambda P: [bacc(y[te], P[te].argmax(1)) for _, te in splits]

    for mode in ('fold', 'all'):
        sets = [te for _, te in splits] if mode == 'fold' else [np.arange(N)]
        print(f'\n== test set: {"each held-out fold on its own (540 passages)" if mode == "fold" else "all 2,699 passages at once"}   [{time.time() - T:.0f} s]', flush=True)
        for bname, Y0 in bases.items():
            res = {('base',): Y0}; pur = {}
            for f in FEATS:
                P = {(f, k, a): np.zeros_like(Y0) for k in KS for a in ALPHAS}; pu = []
                for rows in sets:
                    X = np.log(np.clip(Y0[rows], 1e-9, 1)) if f == 'probs' else (Fh[rows, block[f]] if mode == 'all' else Fk[fold_of[rows[0]]][rows, block[f]])
                    S = sims(X.astype(np.float64), prompts[rows]); nn = np.argpartition(-S, 10, axis=1)[:, :10]
                    pu.append((y[rows][nn] == y[rows][:, None]).mean(1))
                    for k in KS:
                        for a in ALPHAS: P[f, k, a][rows] = spread(S, Y0[rows], k, a)
                res.update(P); pur[f] = np.concatenate(pu).mean()
            f0 = per_fold(Y0); f1, picks = [], []
            sc = {c: per_fold(P) for c, P in res.items()}
            for k in range(5):
                best = max(sc, key=lambda c: (round(np.mean([sc[c][j] for j in range(5) if j != k]), 6), c == ('base',)))
                f1.append(sc[best][k]); picks.append(best)
            print(f'{bname}: base {fmt(f0)} -> nested {fmt(f1)}  gain {100 * (np.mean(f1) - np.mean(f0)):+.2f}\n   picks {picks}\n   purity of the 10 nearest neighbours: '
                  + '  '.join(f'{f} {v:.3f}' for f, v in pur.items()) + '  (chance 0.056)', flush=True)
            for f in FEATS:
                print(f'   {f:<7} ' + '  '.join(f'k={k} a={a:g}: {100 * np.mean(sc[f, k, a]):.2f}' for k in KS for a in ALPHAS), flush=True)
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
