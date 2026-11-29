"""A small extra head for claude-fable-5 against the two GLMs, on the GLM likelihood features, after the stage.

After the stage (src/glm_stage_cv.py, 0.7046) glm-5.3 against glm-5.3-flash is solved, and the largest block of
errors that cross labs is claude-fable-5 with the two GLMs (82 errors; fixing them all would give +0.031). The stage's
member is an 18-class regression; here a head fitted only on the passages of those three classes re-decides, among
the three, the passages the stage has labelled as one of them.

For the scored fold k (GroupKFold(5) by prompt), after the stage at its submitted settings (cover 0.30, W 1.5, C 0.05;
staged scores s = z + (W / T') * log p_member on the kept passages):
  trio     3-class logistic regression (fable, glm-5.3, glm-5.3-flash) on the 54 features, fitted on the passages of
           those classes in the other four folds; for a kept passage labelled as one of the three,
           label = argmax over the three of s + w * log p_trio.
  binary   the same with two classes (fable against GLM): w * log p is added to fable, and the GLM term to both GLMs,
           so the choice between the two GLMs stays the stage's.
  stacked  3-class regression on the 54 features + the blend's three log-probs; its argmax replaces the label. The
           blend scores of its training passages come from weights fitted without their fold and without fold k.
           Shown at fixed settings only (not part of the nested choice).
Grid shown whole; NESTED choice among {no head} + trio/binary x C x w: for fold k the setting that is best on the
other four folds, each scored with a blend, a member and heads fitted without it and without fold k.

    OMP_NUM_THREADS=2 python src/glm_stage_fable_head.py > logs/glm_stage_fable_head.out 2>&1
"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bacc, recall_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blend_hill_climb import run_optimization
from center_probe_retune import SETS
from glm_stage_cv import FEAT_DIR, STAGE, match_temperature, member

MEMBERS = SETS['seven']
COVER, W_STAGE, C_STAGE = STAGE
TRIO = ['claude-fable-5', 'glm-5.3', 'glm-5.3-flash']
CS, WS = [0.05, 0.25, 1.0], [0.5, 1.0, 2.0, 4.0]


def fit_lr(X, y, C):
    mu, sd = X.mean(0), X.std(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); lr = LogisticRegression(C=C, max_iter=5000).fit((X - mu) / sd, y)
    return lambda Z: lr.predict_log_proba((Z - mu) / sd), list(lr.classes_)


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv', dtype={'id': str}); labels = sorted(t.model.unique()); K = len(labels)
    y = t.model.map({l: i for i, l in enumerate(labels)}).values; N = len(t)
    splits = list(GroupKFold(5).split(t, y, t.prompt_id.values)); fold_of = np.zeros(N, int)
    for k, (_, te) in enumerate(splits): fold_of[te] = k
    fmt = lambda f: f'{np.mean(f):.4f} (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    trio = np.array([labels.index(l) for l in TRIO]); glm_cols = list(trio[1:]); in_trio = np.isin(y, trio)
    y3 = np.searchsorted(trio, y)  # 0 fable, 1 glm-5.3, 2 glm-5.3-flash (trio is sorted); only read where in_trio
    assert list(trio) == sorted(trio)

    head = json.load(open(f'{FEAT_DIR}/ll_model_716.json')); h_ref = head['entropy_ref']; F = {}
    for tag in ('flash', 'glm53'):
        f = pd.concat([pd.read_csv(f'{FEAT_DIR}/{d}/{tag}_features.csv', dtype={'id': str}) for d in ('v1_800', 'v2_1899')]).set_index('id')
        assert f.index.is_unique and set(f.index) == set(t.id); F[tag] = f.reindex(t.id).add_prefix(f'{tag}:')
    X = pd.concat([F['flash'], F['glm53']], axis=1)
    for col in head['diff_features']: X[f'd:{col}'] = X[f'flash:{col}'] - X[f'glm53:{col}']
    X = X[head['features']].to_numpy(np.float64); assert np.allclose(X.mean(0), head['mean'])
    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS]); assert Xm.shape[1] == N
    fit_w = lambda tr: run_optimization(Xm[:, tr], y[tr], Xm[:, tr], y[tr], MEMBERS, 200, lambda s: None)

    def world(excl):
        """Everything fitted without the folds in `excl` and, for each row, without its own fold: blend log-probs,
        staged scores and labels (each remaining fold one test set), trio and binary head log-probs per C."""
        rest = [j for j in range(5) if j not in excl]; Z = np.zeros((N, K)); S = np.zeros((N, K)); pred = np.full(N, -1); kept = np.zeros(N, bool)
        H = {('trio', C): np.zeros((N, 3)) for C in CS}; H.update({('binary', C): np.zeros((N, 3)) for C in CS})
        for j in rest:
            te = np.where(fold_of == j)[0]; tr = np.where(~np.isin(fold_of, list(excl) + [j]))[0]
            zl = log_softmax(np.tensordot(fit_w(tr), Xm, axes=1)[te], 1); ll = member(X, y, tr, te, C_STAGE, K)
            tp = match_temperature(zl, h_ref); sel = np.argsort(-np.exp(zl[:, glm_cols]).sum(1), kind='stable')[:int(COVER * len(te))]
            s = zl.copy(); s[sel] += (W_STAGE / tp) * ll[sel]
            Z[te] = zl; S[te] = s; pred[te] = s.argmax(1); kept[te[sel]] = True
            tr3 = tr[in_trio[tr]]
            for C in CS:
                f3, cl = fit_lr(X[tr3], y3[tr3], C); assert cl == [0, 1, 2]; H['trio', C][te] = f3(X[te])
                f2, cl = fit_lr(X[tr3], (y3[tr3] > 0).astype(int), C); assert cl == [0, 1]; p = f2(X[te]); H['binary', C][te] = p[:, [0, 1, 1]]
        return Z, S, pred, kept, H

    def apply(S, pred, kept, h, w):
        """re-decide among the three the kept rows the stage labelled as one of them."""
        out = pred.copy(); rows = np.where(kept & np.isin(pred, trio))[0]
        out[rows] = trio[(S[rows][:, trio] + w * h[rows]).argmax(1)]
        return out

    Z, S, pred, kept, H = world(())
    folds = lambda p: [bacc(y[te], p[te]) for _, te in splits]; base = folds(pred)
    rec = lambda p: recall_score(y, p, average=None)[trio]
    cand = kept & np.isin(pred, trio)
    print(f'after the stage: {fmt(base)}   recall fable/glm-5.3/glm-5.3-flash ' + '/'.join(f'{r:.2f}' for r in rec(pred)) + f'   [{time.time() - T:.0f} s]')
    print(f'rows the head may change (kept and labelled as one of the three): {cand.sum()} of {N}; of them true class in the three: {in_trio[cand].sum()}, '
          f'wrong inside the three: {(cand & in_trio & (pred != y)).sum()}, true class elsewhere: {(cand & ~in_trio).sum()}')
    perfect = pred.copy(); m = cand & in_trio; perfect[m] = y[m]
    print(f'ceiling on those rows (every one whose true class is among the three made right): {fmt(folds(perfect))}  {np.mean(folds(perfect)) - np.mean(base):+.4f}')
    print('heads alone on the passages of the three classes, out of fold (accuracy): ' + ';  '.join(
        f'{kind} C {C:g}: {(H[kind, C][in_trio].argmax(1) == (y3[in_trio] if kind == "trio" else np.minimum(y3[in_trio], 1))).mean():.3f}' for kind in ('trio', 'binary') for C in CS))

    print('\n== whole grid: 5-fold mean, difference to the stage alone (columns: w)')
    grid = {}
    for kind in ('trio', 'binary'):
        print(f'  {kind:<14}' + ''.join(f'w {w:<7g}' for w in WS))
        for C in CS:
            for w in WS: grid[kind, C, w] = folds(apply(S, pred, kept, H[kind, C], w))
            print(f'    C {C:<9g}' + ''.join(f'{np.mean(grid[kind, C, w]) - np.mean(base):+.4f}  ' for w in WS))
    best = max(grid, key=lambda g: np.mean(grid[g])); pb = apply(S, pred, kept, H[best[0], best[1]], best[2]); ch = pb != pred
    print(f'  best cell (chosen on the scored folds, optimistic): {best}: {fmt(grid[best])}; labels changed {ch.sum()}: {(ch & (pb == y)).sum()} now right, {(ch & (pred == y)).sum()} now wrong; '
          'recall ' + '/'.join(f'{r:.2f}' for r in rec(pb)))

    print(f'\n== stacked head (54 features + the blend\'s three log-probs), fixed settings   [{time.time() - T:.0f} s]', flush=True)
    worlds = {k: world((k,)) for k in range(5)}
    for C in CS:
        ps = pred.copy()
        for k, (tr, te) in enumerate(splits):
            Zk = worlds[k][0]; tr3 = tr[in_trio[tr]]
            f, cl = fit_lr(np.hstack([X[tr3], Zk[tr3][:, trio]]), y3[tr3], C); assert cl == [0, 1, 2]
            rows = te[cand[te]]; ps[rows] = trio[f(np.hstack([X[rows], Z[rows][:, trio]])).argmax(1)]
        ch = ps != pred
        print(f'  C {C:<5g} {fmt(folds(ps))}  {np.mean(folds(ps)) - np.mean(base):+.4f}   labels changed {ch.sum()}: {(ch & (ps == y)).sum()} now right, {(ch & (pred == y)).sum()} now wrong')

    print(f'\n== nested choice among no head + trio/binary x C x w   [{time.time() - T:.0f} s]', flush=True)
    nested = pred.copy()
    for k in range(5):
        Zi, Si, pi, ki, Hi = worlds[k]; sets = [np.where(fold_of == j)[0] for j in range(5) if j != k]
        sc = {g: np.mean([bacc(y[s], apply(Si, pi, ki, Hi[g[0], g[1]], g[2])[s]) for s in sets]) for g in grid}
        none = np.mean([bacc(y[s], pi[s]) for s in sets]); g = max(sc, key=sc.get); te = splits[k][1]
        if sc[g] > none: nested[te] = apply(S, pred, kept, H[g[0], g[1]], g[2])[te]
        print(f'  fold {k}: inner stage alone {none:.4f}, best inner {g} {sc[g]:.4f} ({sc[g] - none:+.4f}) -> ' + ('head used' if sc[g] > none else 'no head'), flush=True)
    f = folds(nested)
    print(f'  nested: {fmt(f)}   {np.mean(f) - np.mean(base):+.4f} over the stage alone; per fold ' + ' '.join(f'{a - b:+.3f}' for a, b in zip(f, base)))
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
