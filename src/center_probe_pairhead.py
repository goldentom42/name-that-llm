"""Pairwise head test: does a non-linear head that sees both passages of a pair beat the linear head on their
difference (the pair-centred head of src/center_probe.py)?

Same frame as src/center_probe_cluster.py (simulated test sets of train.csv groups + pool distractors, pairs = the
true group-mate or TF-IDF mutual nearest neighbours, features of the 8B fold adapters, base = the 3-member blend,
head weight a chosen for fold k on the 4 other folds, balanced accuracy on the 5 prompt folds). Heads, all fitted for
fold k on pairs of the same prompt from the 4 other folds (features from adapters that did not train on the row),
each giving log-probabilities for the first passage of a pair (i, j):
    lin        logistic regression on (x_i - x_j) / 2, all 24,576 features, L2 1e-4: the head of the Kaggle script;
    lin-pca    the same on the first PCA components (control: what the reduction to PCA_K components costs);
    mlp-d      one hidden layer on the PCA components of the difference (non-linearity on the same information);
    mlp-ijd    one hidden layer on the PCA components of x_i, x_j and their difference (the pairwise head).
PCA: features standardised on the training rows, PCA_K whitened components. MLPs: 1,024 hidden units, GELU, dropout
0.2 on the input and 0.5 on the hidden layer, AdamW (lr 1e-3, weight decay 0.05, cosine), EPOCHS epochs with a new
random pairing of every prompt at each epoch, mean of the log-probabilities of SEEDS initialisations.

    python src/center_probe_pairhead.py
"""
import os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blend_hill_climb import run_optimization
from center_probe import MEMBERS, centred, feats
from center_probe_cluster import SCENARIOS, dfeats, fit_head, mutual_pairs
from center_probe_extract import FOLDS, OUT

HEADS = ['lin', 'lin-pca', 'mlp-d', 'mlp-ijd']
A = [0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0]
PCA_K, EPOCHS, SEEDS, PAIRINGS, REPS = 256, 40, 3, 4, 2
RUN = ['2 per prompt', 'half of the passages alone']


def random_mates(rows, prompts, rng):
    """For each of rows, another row of the same prompt: random pairs, the odd one out gets a random mate."""
    mate = np.empty(len(rows), int); pos = {r: i for i, r in enumerate(rows)}
    for p in np.unique(prompts[rows]):
        g = rng.permutation(rows[prompts[rows] == p]); assert len(g) >= 2
        for s in range(0, len(g) - 1, 2): mate[pos[g[s]]], mate[pos[g[s + 1]]] = g[s + 1], g[s]
        if len(g) % 2: mate[pos[g[-1]]] = g[rng.randint(len(g) - 1)]
    return mate


def fit_fold(X, tr, y, prompts, k, n_cls):
    """X: features of all train.csv rows (each from the adapter that did not train on it). -> {head: f(Xi, Xj) -> log-probs}."""
    dev = 'cuda'; out = {}
    lin = fit_head(np.concatenate([centred(X, tr, prompts, 'pair', np.random.RandomState(100 * k + r)) for r in range(PAIRINGS)]), np.tile(y[tr], PAIRINGS), 1e-4, n_cls)
    out['lin'] = lambda Xi, Xj: lin((Xi - Xj) / 2)
    Xt = torch.tensor(X[tr], device=dev); mu, sd = Xt.mean(0), Xt.std(0).clamp_min(1e-6)
    U, S, V = torch.linalg.svd((Xt - mu) / sd, full_matrices=False)
    P = V[:PCA_K].T / (S[:PCA_K] / (len(tr) - 1) ** 0.5)  # whitened components
    z = lambda M: ((torch.tensor(M, device=dev) - mu) / sd) @ P
    Z = np.zeros((len(X), PCA_K), np.float32); Z[tr] = z(X[tr]).cpu().numpy()
    linp = fit_head(np.concatenate([centred(Z, tr, prompts, 'pair', np.random.RandomState(100 * k + r)) for r in range(PAIRINGS)]), np.tile(y[tr], PAIRINGS), 1e-4, n_cls)
    out['lin-pca'] = lambda Xi, Xj: linp(((z(Xi) - z(Xj)) / 2).cpu().numpy())

    def inputs(zi, zj, kind): return (zi - zj) / 2 if kind == 'mlp-d' else torch.cat([zi, zj, (zi - zj) / 2], 1)
    Zt = torch.tensor(Z, device=dev); yt = torch.tensor(y, device=dev)
    for kind in ('mlp-d', 'mlp-ijd'):
        nets = []
        for seed in range(SEEDS):
            torch.manual_seed(1000 * k + seed); rng = np.random.RandomState(1000 * k + seed)
            net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(PCA_K * (1 if kind == 'mlp-d' else 3), 1024), torch.nn.GELU(),
                                      torch.nn.Dropout(0.5), torch.nn.Linear(1024, n_cls)).to(dev)
            steps = EPOCHS * ((len(tr) + 255) // 256); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
            for ep in range(EPOCHS):
                mate = random_mates(tr, prompts, rng); perm = rng.permutation(len(tr))
                for s in range(0, len(tr), 256):
                    b = perm[s:s + 256]; i, j = torch.tensor(tr[b], device=dev), torch.tensor(mate[b], device=dev)
                    loss = torch.nn.functional.cross_entropy(net(inputs(Zt[i], Zt[j], kind)), yt[i])
                    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            assert np.isfinite(loss.item()), f'{kind}: training diverged'
            nets.append(net.eval())

        def f(Xi, Xj, kind=kind, nets=nets):
            with torch.no_grad():
                x = inputs(z(Xi), z(Xj), kind); return torch.stack([n(x).log_softmax(-1) for n in nets]).mean(0).cpu().numpy()
        out[kind] = f
    return out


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
    Fh = np.zeros_like(Fk[0])
    for k in range(5): Fh[splits[k][1]] = Fk[k][splits[k][1]]
    texts = np.concatenate([t.text.values, D.text.values])
    heads = [fit_fold(Fh, tr, y, prompts, k, len(labels)) for k, (tr, _) in enumerate(splits)]
    print(f'heads fitted   [{time.time() - T:.0f} s]', flush=True)

    def head_scores(partner):
        out = {h: np.zeros((N, len(labels)), np.float32) for h in HEADS}
        for k in range(5):
            rows = np.where((fold_of == k) & (partner >= 0))[0]
            if not len(rows): continue
            p = partner[rows]; Xp = np.where((p < N)[:, None], Fk[k][np.minimum(p, N - 1)], Dk[k][np.maximum(p - N, 0)])
            for h in HEADS: out[h][rows] = heads[k][h](Fk[k][rows], Xp)
        return out

    W = [run_optimization(Xm[:, tr], y[tr], Xm[:, te], y[te], MEMBERS, 200, lambda s: None) for tr, te in splits]
    blend = [np.tensordot(w, Xm, axes=1) for w in W]
    base = [bacc(y[te], blend[k][te].argmax(1)) for k, (_, te) in enumerate(splits)]
    fmt = lambda f: f'{100 * np.mean(f):.2f}% (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    for name in RUN:
        sizes_of, n_dpairs = SCENARIOS[name]
        drows = np.concatenate([np.arange(2 * n_dpairs), np.arange(2 * n_dpairs, M, 2)]); n_sets = max(len(sizes_of(n)) for n in (17, 18))
        C = {c: [] for c in ('true', 'tfidf')}
        for rep in range(REPS):  # same splits as center_probe_cluster.py
            rng = np.random.RandomState(7 + rep); slot = np.zeros(N, int); mate = np.full(N, -1)
            for p in np.unique(prompts):
                g = rng.permutation(np.where(prompts == p)[0]); sizes = sizes_of(len(g))
                for s, n, o in zip(rng.permutation(n_sets)[:len(sizes)], sizes, np.cumsum([0] + sizes[:-1])):
                    q = g[o:o + n]; slot[q] = s
                    if n > 1: mate[q] = np.roll(q, 1)
            found = np.full(N, -1)
            for s in range(n_sets):
                tr_rows = np.where(slot == s)[0]; rows = np.concatenate([tr_rows, N + drows])
                V = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2).fit_transform(texts[rows])
                pr = mutual_pairs((V @ V.T).toarray(), 0.0)[:len(tr_rows)]
                found[tr_rows] = np.where(pr >= 0, rows[np.maximum(pr, 0)], -1)
            C['true'].append(head_scores(mate)); C['tfidf'].append(head_scores(found))
        print(f'\n== {name}   [{time.time() - T:.0f} s]\nbase blend {fmt(base)}\n{"pairing":<7} {"head":<8} alone on paired rows | blend, nested                       gain   a per fold', flush=True)
        for c in C:
            for h in HEADS:
                f1, picks = [], []
                for k, (_, te) in enumerate(splits):
                    sc = lambda a, rows: np.mean([bacc(y[rows], (blend[k][rows] + a * Cr[h][rows]).argmax(1)) for Cr in C[c]])
                    best = max(A, key=lambda a: (round(np.mean([sc(a, splits[j][1]) for j in range(5) if j != k]), 6), -a))
                    f1.append(sc(best, te)); picks.append(best)
                alone = np.mean([(Cr[h].argmax(1) == y)[np.abs(Cr[h]).sum(1) > 0].mean() for Cr in C[c]])
                print(f'{c:<7} {h:<8} {alone:20.4f} | {fmt(f1)}  {100 * (np.mean(f1) - np.mean(base)):+.2f}   {picks}', flush=True)
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
