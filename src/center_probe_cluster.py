"""Clustering test for the centring probe (src/center_probe.py): how much of the pair-centring gain survives when the
pairs are not given but must be found, as in the Kaggle run?

Simulated test sets: each train.csv prompt's passages are split at random into groups (sizes given by the scenario:
pairs, pairs and lone passages, threes); every test set holds one group of each prompt plus pool passages (prompt
groups of distractors() in center_probe_extract.py, 2 passages or 1 per group) that stand in for the rest of the test
set. The test sets of a scenario cover every train.csv row once; REPS independent splits.
Pair finding inside a test set: cosine similarity, two rows are paired when each is the other's nearest neighbour and
the pair passes a criterion: `tau` (similarity at least tau) or `margin` (for both rows, the similarity exceeds the
one to their second neighbour by the margin). Similarities:
    tfidf     TF-IDF of words and word pairs, fitted on the test set itself;
    feat16    mean-pooled hidden states of the pool-only 8B adapter at depth 16, minus the test-set mean.
Scoring: the pair-centred head of the probe (fitted for fold k on the true pairs of the 4 other folds, features from
adapters that did not train on the row) is applied to each train.csv row centred with the partner that was FOUND
(right or wrong, a distractor included), features from the row's own fold adapter; rows left unpaired keep the base
score. Base = the 3-member blend with weights fitted without the scored fold; head weight a and L2 are chosen for
fold k on the 4 other folds. `true` = a true group-mate (reference). Balanced accuracy, GroupKFold(5) by prompt.
The first version (2 per prompt only, depths 8 / 16 / 24) is in logs/center_probe_cluster.out.

    python src/center_probe_cluster.py
"""
import os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blend_hill_climb import run_optimization
from center_probe import MEMBERS, centred, feats
from center_probe_extract import DEPTHS, FOLDS, OUT, POOL_ONLY

L2 = [1e-3, 1e-4, 1e-5]
A = [0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0]
PAIRINGS, REPS = 4, 2
FIXED_TABLE = False  # src/center_probe_retune.py sets it: also print the blend at every fixed head weight


def dfeats(name):
    z = np.load(f'{OUT}/{name}-distr.npz', allow_pickle=True)  # ids are strings, saved as an object array by our own extraction
    return np.concatenate([z['mean'].reshape(len(z['mean']), -1), z['last']], 1).astype(np.float32), z['ids']


def fit_head(Xtr, ytr, l2, n_cls):
    """L2 multinomial logistic regression (L-BFGS, GPU) -> function giving log-probabilities for a feature matrix."""
    Xtr = torch.tensor(Xtr, device='cuda'); mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6); scale = Xtr.shape[1] ** 0.5
    Xtr = (Xtr - mu) / sd / scale; y = torch.tensor(ytr, device='cuda')
    W = torch.zeros(Xtr.shape[1], n_cls, device='cuda', requires_grad=True); b = torch.zeros(n_cls, device='cuda', requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=300, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=1e-6)

    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Xtr @ W + b, y) + 0.5 * l2 * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure); assert torch.isfinite(W).all(), 'head fit diverged'
    W, b = W.detach(), b.detach()
    return lambda X: ((torch.tensor(X, device='cuda') - mu) / sd / scale @ W + b).log_softmax(-1).cpu().numpy()


def mutual_pairs(S, x, crit='tau'):
    """partner[i] = j when i and j are each other's nearest neighbour and the pair passes the criterion, else -1.
    tau: similarity >= x. margin: for both rows, similarity minus the similarity to their second neighbour >= x."""
    S = S.copy(); np.fill_diagonal(S, -np.inf); nn = S.argmax(1); i = np.arange(len(S)); best = S[i, nn]
    if crit == 'tau': ok = best >= x
    else:
        S[i, nn] = -np.inf; gap = best - S.max(1); ok = (gap >= x) & (gap[nn] >= x)
    return np.where((nn[nn] == i) & ok, nn, -1)


def pairs_and_singles(f):
    """Group sizes for a prompt of n passages: a fraction f of the passages alone, the others in pairs."""
    def sizes(n): k = int(round(n * (1 - f) / 2)); return [2] * k + [1] * (n - 2 * k)
    return sizes


# scenario -> (group sizes of a prompt's passages, number of distractor prompt groups that give both passages; the
# other groups give one, so the distractors have about the same share of lone passages as the train.csv rows)
SCENARIOS = {
    '2 per prompt': (pairs_and_singles(0.0), 1850),
    'half of the passages alone': (pairs_and_singles(0.5), 617),
    '80% of the passages alone': (pairs_and_singles(0.8), 206),
    '3 per prompt (still paired two by two)': (lambda n: [3] * (n // 3) + ([n % 3] if n % 3 else []), 1850),
}
CRIT = {'tfidf': {'tau': [0, 0.1, 0.15, 0.2, 0.25, 0.3], 'margin': [0.02, 0.05, 0.1]},
        'feat16': {'tau': [-1, 0.6, 0.7, 0.8], 'margin': [0.05, 0.1, 0.2]}}


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv'); labels = sorted(t.model.unique()); y = t.model.map({l: i for i, l in enumerate(labels)}).values
    prompts = t.prompt_id.values; N = len(t); splits = list(GroupKFold(5).split(t, y, prompts))
    fold_of = np.zeros(N, int)
    for k, (_, te) in enumerate(splits): fold_of[te] = k
    D = pd.read_parquet(f'{OUT}/distractors.parquet'); M = len(D)
    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS]); assert Xm.shape[1] == N
    Fk, Dk = [feats(n)[0] for n in FOLDS], []
    for n in FOLDS:
        d, ids = dfeats(n); assert np.array_equal(ids, D.id.values), 'distractor features are not those of distractors.parquet'; Dk.append(d)
    Fp, (Dp, ids) = feats(POOL_ONLY)[0], dfeats(POOL_ONLY); assert np.array_equal(ids, D.id.values)
    Fh = np.zeros_like(Fp)
    for k in range(5): Fh[splits[k][1]] = Fk[k][splits[k][1]]
    H = Fp.shape[1] // (len(DEPTHS) + 1)
    texts = np.concatenate([t.text.values, D.text.values])  # global row index: train.csv rows, then the distractors
    print(f'{N} train.csv rows, {M} distractors in {D.prompt_group.nunique()} prompt groups   [{time.time() - T:.0f} s]', flush=True)

    heads = {}  # (fold, l2) -> head fitted on the true pairs of the 4 other folds
    for k, (tr, te) in enumerate(splits):
        Xtr = np.concatenate([centred(Fh, tr, prompts, 'pair', np.random.RandomState(100 * k + r)) for r in range(PAIRINGS)])
        for l2 in L2: heads[k, l2] = fit_head(Xtr, np.tile(y[tr], PAIRINGS), l2, len(labels))
    print(f'heads fitted   [{time.time() - T:.0f} s]', flush=True)

    def head_scores(partner):
        """partner: global index of each train.csv row's partner, or -1 -> {l2: N x 18 log-probabilities, 0 when unpaired}."""
        out = {l2: np.zeros((N, len(labels)), np.float32) for l2 in L2}
        for k in range(5):
            rows = np.where((fold_of == k) & (partner >= 0))[0]
            if not len(rows): continue
            p = partner[rows]; Xp = np.where((p < N)[:, None], Fk[k][np.minimum(p, N - 1)], Dk[k][np.maximum(p - N, 0)])
            Xc = (Fk[k][rows] - Xp) / 2  # the row minus the mean of the pair
            for l2 in L2: out[l2][rows] = heads[k, l2](Xc)
        return out

    W = [run_optimization(Xm[:, tr], y[tr], Xm[:, te], y[te], MEMBERS, 200, lambda s: None) for tr, te in splits]
    blend = [np.tensordot(w, Xm, axes=1) for w in W]
    base = [bacc(y[te], blend[k][te].argmax(1)) for k, (_, te) in enumerate(splits)]
    fmt = lambda f: f'{100 * np.mean(f):.2f}% (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    i16 = DEPTHS.index(16)
    configs = ['true'] + [f'{k} {crit}={x:g}' for k in ('tfidf', 'feat16') for crit in ('tau', 'margin') for x in CRIT[k][crit]]
    for name, (sizes_of, n_dpairs) in SCENARIOS.items():
        # distractors of this scenario: the first n_dpairs prompt groups give both passages, the others one
        drows = np.concatenate([np.arange(2 * n_dpairs), np.arange(2 * n_dpairs, M, 2)]); n_sets = max(len(sizes_of(n)) for n in (17, 18))
        C = {c: [] for c in configs}; stats = {c: [] for c in configs}
        for rep in range(REPS):
            rng = np.random.RandomState(7 + rep); group = np.full(N, -1); slot = np.zeros(N, int); mate = np.full(N, -1); gid = 0
            for p in np.unique(prompts):
                g = rng.permutation(np.where(prompts == p)[0]); sizes = sizes_of(len(g)); assert sum(sizes) == len(g)
                for s, n, o in zip(rng.permutation(n_sets)[:len(sizes)], sizes, np.cumsum([0] + sizes[:-1])):
                    q = g[o:o + n]; group[q] = gid; slot[q] = s; gid += 1
                    if n > 1: mate[q] = np.roll(q, 1)  # one true group-mate, for the reference
            found = {c: np.full(N, -1) for c in configs}; found['true'] = mate
            for s in range(n_sets):
                tr_rows = np.where(slot == s)[0]; rows = np.concatenate([tr_rows, N + drows]); n = len(tr_rows)
                V = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2).fit_transform(texts[rows])
                E = np.concatenate([Fp[tr_rows, i16 * H:(i16 + 1) * H], Dp[drows, i16 * H:(i16 + 1) * H]])
                E = E - E.mean(0); E /= np.linalg.norm(E, axis=1, keepdims=True); sims = {'tfidf': (V @ V.T).toarray(), 'feat16': E @ E.T}
                for c in configs[1:]:
                    kind, crit = c.split(' '); crit, x = crit.split('=')
                    pr = mutual_pairs(sims[kind], float(x), crit)[:n]
                    found[c][tr_rows] = np.where(pr >= 0, rows[np.maximum(pr, 0)], -1)
            has = mate >= 0
            for c in configs:
                f = found[c]; right = (f >= 0) & (f < N) & (group[np.clip(f, 0, N - 1)] == group)
                stats[c].append((right[has].mean(), ((f >= 0) & ~right)[has].mean(), (f[~has] >= 0).mean() if (~has).any() else np.nan))
                C[c].append(head_scores(f))
        print(f'\n== {name}: {n_sets} test sets of ~{int(round(N / n_sets))} train.csv rows + {len(drows)} distractors ({2 * n_dpairs} in pairs); '
              f'{100 * has.mean():.0f}% of train.csv rows have a group-mate   [{time.time() - T:.0f} s]\n'
              f'base blend {fmt(base)}\n{"pairing":<20} rows with a mate: right wrong none | lone rows paired | blend, nested                       gain   picks (a, l2)', flush=True)
        for c in configs:
            f1, picks = [], []
            for k, (_, te) in enumerate(splits):
                sc = lambda l2, a, rows: np.mean([bacc(y[rows], (blend[k][rows] + a * Cr[l2][rows]).argmax(1)) for Cr in C[c]])
                cand = [(0.0, L2[0])] + [(a, l2) for l2 in L2 for a in A if a > 0]
                best = max(cand, key=lambda q: (round(np.mean([sc(q[1], q[0], splits[j][1]) for j in range(5) if j != k]), 6), -q[0]))
                f1.append(sc(best[1], best[0], te)); picks.append(best)
            r, w, al = np.mean(np.array(stats[c], float), 0)
            print(f'{c:<20}                   {r:.3f} {w:.3f} {1 - r - w:.3f} | {al:16.3f} | {fmt(f1)}  {100 * (np.mean(f1) - np.mean(base)):+.2f}   {picks}', flush=True)
            if FIXED_TABLE:  # not nested: the blend at each fixed head weight a (mean of the 5 folds), one line per L2
                for l2 in L2: print(f'    fixed l2={l2:g}: ' + '  '.join(f'a={a:g} {100 * np.mean([np.mean([bacc(y[te], (blend[k][te] + a * Cr[l2][te]).argmax(1)) for Cr in C[c]]) for k, (_, te) in enumerate(splits)]):.2f}' for a in A), flush=True)
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
