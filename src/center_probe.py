"""Centring probe: does a linear head on features centred inside a prompt group add anything to our 8B / our blend,
when the group holds only 2 passages (the test set has few passages per prompt)?

Features: src/center_probe_extract.py (mean-pooled hidden states at 5 depths + last token of the final layer, 24,576
values per row). A multinomial logistic regression (L2, features standardised on the training rows) is fitted on the
4 other prompt folds and predicts the held-out fold; its log-probabilities C are added to a base score:
    score = base + a * C
Head inputs (`mode`):
    none   raw features: the control, a second plain head on the same features;
    pair   features minus the mean of a random group of 2 passages of the same prompt (3 when the prompt has an odd
           number); training rows are centred under PAIRINGS random pairings, the held-out fold under 3 (scores averaged);
    full   features minus the mean of all the prompt's passages (18): the upper bound, not what the test set offers.
Feature sources (`src`):
    fold     fold k's adapter for both its training rows (which it was trained on) and its held-out rows;
    heldout  every row from the adapter that did not train on it (the head never sees features of memorised rows; the
             5 adapters start from the same pool adapter, their feature spaces are assumed close);
    pool     the pool-only adapter, which never saw train.csv (base = its own predictions).
Bases: the 8B no-pool OOF alone, and the 3-member blend (8B + GLM + SVM, hill-climbed weights fitted without the
scored fold). L2 strength and a are chosen for fold k on the 4 other folds (a = 0, no change, is always a candidate).
Balanced accuracy, GroupKFold(5) by prompt. GPU for the fits (seconds each).

    python src/center_probe.py
"""
import os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blend_hill_climb import run_optimization
from center_probe_extract import FOLDS, OUT, POOL_ONLY

MEMBERS = ['oof_mix_Qwen3-8B-Base-ep2-nopool_full.npy', 'oof_mix_glm-4-9b-hf-L20-lr5e-5-5fold_full.npy', 'oof_ngram_svm-C0.1.npy']
L2 = [1e-2, 1e-3, 1e-4]
A = [0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.5]
PAIRINGS, TEST_SEEDS = 4, 3


def feats(name):
    z = np.load(f'{OUT}/{name}.npz')
    return np.concatenate([z['mean'].reshape(len(z['mean']), -1), z['last']], 1).astype(np.float32), z['probs']


def centred(X, rows, prompts, mode, rng):
    """Features of `rows` (same order), centred inside groups of their prompt."""
    if mode == 'none': return X[rows]
    out = np.empty((len(rows), X.shape[1]), np.float32); pos = {r: i for i, r in enumerate(rows)}
    for p in np.unique(prompts[rows]):
        g = rows[prompts[rows] == p]
        if mode == 'pair':
            g = rng.permutation(g); n = len(g); assert n >= 2
            groups = [g[i:i + 2] for i in range(0, n - n % 2, 2)]
            if n % 2: groups[-1] = np.concatenate([groups[-1], g[-1:]])
        else: groups = [g]
        for q in groups: out[[pos[r] for r in q]] = X[q] - X[q].mean(0)
    return out


def fit_predict(Xtr, ytr, Xte_list, l2, n_cls):
    """L2 multinomial logistic regression by L-BFGS on the GPU -> log-probabilities for each test matrix."""
    Xtr = torch.tensor(Xtr, device='cuda'); mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6); scale = Xtr.shape[1] ** 0.5
    Xtr = (Xtr - mu) / sd / scale; y = torch.tensor(ytr, device='cuda')
    W = torch.zeros(Xtr.shape[1], n_cls, device='cuda', requires_grad=True); b = torch.zeros(n_cls, device='cuda', requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=300, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=1e-6)

    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Xtr @ W + b, y) + 0.5 * l2 * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        assert torch.isfinite(W).all(), 'head fit diverged'
        return [((torch.tensor(X, device='cuda') - mu) / sd / scale @ W + b).log_softmax(-1).cpu().numpy() for X in Xte_list]


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv'); labels = sorted(t.model.unique()); y = t.model.map({l: i for i, l in enumerate(labels)}).values
    prompts = t.prompt_id.values; N = len(t); splits = list(GroupKFold(5).split(t, y, prompts))
    fold_of = np.zeros(N, int)
    for k, (_, te) in enumerate(splits): fold_of[te] = k
    logp = lambda P: np.log(np.clip(P, 1e-9, 1))
    Xm = np.stack([logp(np.load(f)) for f in MEMBERS]); assert Xm.shape[1] == N
    Fk = [feats(n) for n in FOLDS]; Fp, Pp = feats(POOL_ONLY)
    for k, (F, P) in enumerate(Fk):  # the features must come from the model whose OOF predictions are the base
        te = splits[k][1]; assert np.abs(P[te] - np.exp(Xm[0][te])).mean() < 0.005, f'fold {k}: extracted probabilities are not the 8B OOF'
    Fh = np.zeros_like(Fp)
    for k in range(5): Fh[splits[k][1]] = Fk[k][0][splits[k][1]]
    print(f'{N} rows, {Fp.shape[1]} features, {len(np.unique(prompts))} prompts, passages per prompt: {np.bincount(np.unique(prompts, return_inverse=True)[1]).min()}-{np.bincount(np.unique(prompts, return_inverse=True)[1]).max()}', flush=True)

    # C[src][mode][l2] = list over test seeds of OOF log-probabilities (N x 18)
    C = {}
    for src in ('fold', 'heldout', 'pool'):
        C[src] = {}
        for mode in ('none', 'pair', 'full'):
            n_seeds = TEST_SEEDS if mode == 'pair' else 1
            C[src][mode] = {l2: [np.zeros((N, len(labels)), np.float32) for _ in range(n_seeds)] for l2 in L2}
            for k, (tr, te) in enumerate(splits):
                X = Fk[k][0] if src == 'fold' else Fh if src == 'heldout' else Fp
                reps = PAIRINGS if mode == 'pair' else 1
                Xtr = np.concatenate([centred(X, tr, prompts, mode, np.random.RandomState(100 * k + r)) for r in range(reps)])
                ytr = np.tile(y[tr], reps)
                Xte = [centred(X, te, prompts, mode, np.random.RandomState(1000 + 100 * k + s)) for s in range(n_seeds)]
                for l2 in L2:
                    for s, lp in enumerate(fit_predict(Xtr, ytr, Xte, l2, len(labels))): C[src][mode][l2][s][te] = lp
            alone = {l2: np.mean([np.mean([bacc(y[te], c[te].argmax(1)) for _, te in splits]) for c in C[src][mode][l2]]) for l2 in L2}
            print(f'head alone  src={src:<7} mode={mode:<4} ' + '  '.join(f'l2={l2:g}: {v:.4f}' for l2, v in alone.items()) + f'   [{time.time() - T:.0f} s]', flush=True)

    def nested(base_of_fold, src, mode):
        """base_of_fold(k) -> N x 18 base scores usable for fold k. Returns per-fold baseline, per-fold nested score, choices."""
        f0, f1, picks = [], [], []
        for k, (tr, te) in enumerate(splits):
            B = base_of_fold(k)
            sc = lambda l2, a, rows: np.mean([bacc(y[rows], (B[rows] + a * c[rows]).argmax(1)) for c in C[src][mode][l2]])
            cand = [(0.0, L2[0])] + [(a, l2) for l2 in L2 for a in A if a > 0]
            # mean of the 4 other folds' scores; ties go to the smaller a (a = 0 first)
            best = max(cand, key=lambda c: (round(np.mean([sc(c[1], c[0], splits[j][1]) for j in range(5) if j != k]), 6), -c[0]))
            f0.append(sc(L2[0], 0.0, te)); f1.append(sc(best[1], best[0], te)); picks.append(best)
        return f0, f1, picks

    fmt = lambda f: f'{100 * np.mean(f):.2f}% (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    print('\n== base: 8B alone (no-pool OOF; pool-only predictions for src=pool)', flush=True)
    for src in ('fold', 'heldout', 'pool'):
        base = logp(Pp) if src == 'pool' else Xm[0]
        for mode in ('none', 'pair', 'full'):
            f0, f1, picks = nested(lambda k: base, src, mode)
            grid = '  '.join(f'a={a:g}: ' + '/'.join(f"{100 * np.mean([np.mean([bacc(y[te], (base[te] + a * c[te]).argmax(1)) for _, te in splits]) for c in C[src][mode][l2]]):.2f}" for l2 in L2) for a in A[1:])
            print(f'src={src:<7} mode={mode:<4} base {fmt(f0)} -> nested {fmt(f1)}  gain {100 * (np.mean(f1) - np.mean(f0)):+.2f}  picks (a, l2) {picks}\n    not nested, by l2 {"/".join(f"{l:g}" for l in L2)}: {grid}', flush=True)

    print('\n== base: 3-member blend (weights fitted without the scored fold)', flush=True)
    W = [run_optimization(Xm[:, tr], y[tr], Xm[:, te], y[te], MEMBERS, 200, lambda s: None) for tr, te in splits]
    blend = [np.tensordot(w, Xm, axes=1) for w in W]
    for src in ('fold', 'heldout'):
        for mode in ('none', 'pair', 'full'):
            f0, f1, picks = nested(lambda k: blend[k], src, mode)
            print(f'src={src:<7} mode={mode:<4} base {fmt(f0)} -> nested {fmt(f1)}  gain {100 * (np.mean(f1) - np.mean(f0)):+.2f}  picks (a, l2) {picks}', flush=True)
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
