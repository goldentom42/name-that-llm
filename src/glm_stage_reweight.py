"""Blend weights refitted with the GLM likelihood stage in place.

Today the seven blend weights are hill-climbed to maximise the balanced accuracy of the blend alone
(src/blend_hill_climb.py), and the stage is applied afterwards (src/glm_stage_cv.py: 0.6672 -> 0.7046). Part of what
the weights are chosen for is telling glm-5.3 from glm-5.3-flash, which the stage now does. Here the same hill
climbing maximises the balanced accuracy AFTER the stage instead.

For the scored fold k (GroupKFold(5) by prompt):
  - the weights are fitted on the other four folds. Their score during the search = balanced accuracy of those rows
    after the stage, where each row's likelihood member is fitted without its own fold and without fold k, and the
    four folds are handled as one test set (ranking by GLM probability, top 30%, temperature match, W 1.5);
  - fold k is then scored with those weights and the usual member (fitted on the four other folds): fold k's labels
    touch neither the weights nor anything used to fit them.
Stage settings fixed at the submitted ones (cover 0.30, W 1.5, C 0.05). The hill climbing is src/blend_hill_climb.py's,
unchanged (start at equal weights, steps 1/7, 1/70, 1/700); only its score function is replaced.
Shown: both objectives side by side, before and after the stage, and the weights.

    OMP_NUM_THREADS=2 python src/glm_stage_reweight.py > logs/glm_stage_reweight.out 2>&1
"""
import json, os, sys, time
import numpy as np, pandas as pd
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score as bacc, recall_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blend_hill_climb as bh
from center_probe_retune import SETS
from glm_stage_cv import FEAT_DIR, STAGE, entropy, member, stage

MEMBERS = SETS['seven']; NAMES = ['qwen8b', 'glm', 'svm', 'llama', 'danube', 'gemma', 'mistral']
COVER, W_STAGE, C_STAGE = STAGE
PLAIN_SCORE = bh.score


def fast_stage(z, ll, glm_cols, h_ref):
    """glm_stage_cv.stage with a shorter bisection (40 halvings of [1e-3, 1e3]: T' to 1e-9), for the search."""
    zl = log_softmax(z, 1); lo, hi = 1e-3, 1e3
    if entropy(log_softmax(zl * hi, 1)) > h_ref or entropy(log_softmax(zl * lo, 1)) < h_ref: return zl.argmax(1)  # no temperature reaches the reference: stage not applied
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if entropy(log_softmax(zl * mid, 1)) > h_ref: lo = mid
        else: hi = mid
    sel = np.argsort(-np.exp(zl[:, glm_cols]).sum(1), kind='stable')[:int(COVER * len(z))]
    pred = zl.argmax(1); pred[sel] = (zl[sel] + (W_STAGE / np.sqrt(lo * hi)) * ll[sel]).argmax(1)
    return pred


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv', dtype={'id': str}); labels = sorted(t.model.unique()); K = len(labels)
    y = t.model.map({l: i for i, l in enumerate(labels)}).values; N = len(t)
    splits = list(GroupKFold(5).split(t, y, t.prompt_id.values)); fold_of = np.zeros(N, int)
    for k, (_, te) in enumerate(splits): fold_of[te] = k
    fmt = lambda f: f'{np.mean(f):.4f} (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    folds = lambda pred: [bacc(y[te], pred[te]) for _, te in splits]
    glm_cols = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]

    head = json.load(open(f'{FEAT_DIR}/ll_model_716.json')); h_ref = head['entropy_ref']; F = {}
    for tag in ('flash', 'glm53'):
        f = pd.concat([pd.read_csv(f'{FEAT_DIR}/{d}/{tag}_features.csv', dtype={'id': str}) for d in ('v1_800', 'v2_1899')]).set_index('id')
        assert f.index.is_unique and set(f.index) == set(t.id); F[tag] = f.reindex(t.id).add_prefix(f'{tag}:')
    X = pd.concat([F['flash'], F['glm53']], axis=1)
    for col in head['diff_features']: X[f'd:{col}'] = X[f'flash:{col}'] - X[f'glm53:{col}']
    X = X[head['features']].to_numpy(np.float64); assert np.allclose(X.mean(0), head['mean'])
    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS]); assert Xm.shape == (len(NAMES), N, K)

    LL = np.zeros((N, K))  # member for scoring: fitted on the four other folds
    for tr, te in splits: LL[te] = member(X, y, tr, te, C_STAGE, K)

    res = {o: {'pre': np.full(N, -1), 'post': np.full(N, -1), 'w': [], 'trn': []} for o in ('blend', 'after stage')}
    for k, (tr, te) in enumerate(splits):
        Li = np.zeros((N, K))  # members for the search: without the row's fold and without fold k
        for j in range(5):
            if j != k: Li[fold_of == j] = member(X, y, np.where((fold_of != k) & (fold_of != j))[0], np.where(fold_of == j)[0], C_STAGE, K)
        ll_tr = Li[tr]
        staged_score = lambda yy, XX, w: bacc(yy, fast_stage(np.tensordot(w, XX, axes=1), ll_tr, glm_cols, h_ref))
        for o, fn in (('blend', PLAIN_SCORE), ('after stage', staged_score)):
            bh.score = fn
            w = bh.run_optimization(Xm[:, tr], y[tr], Xm[:, tr], y[tr], NAMES, 200, lambda s: None)
            z = np.tensordot(w, Xm, axes=1)
            res[o]['w'].append(w); res[o]['pre'][te] = z[te].argmax(1); res[o]['post'][te] = stage(z[te], LL[te], glm_cols, COVER, W_STAGE, h_ref)[0]
            res[o]['trn'].append((PLAIN_SCORE(y[tr], Xm[:, tr], w), staged_score(y[tr], Xm[:, tr], w)))
        print(f'fold {k}   [{time.time() - T:.0f} s]\n' + '\n'.join(
            f'  objective {o:<12} training rows: blend {res[o]["trn"][-1][0]:.4f}, after stage {res[o]["trn"][-1][1]:.4f};  weights ' + ' '.join(f'{n} {x:.3f}' for n, x in zip(NAMES, res[o]['w'][-1])) for o in res), flush=True)
    bh.score = PLAIN_SCORE

    print('\n== scored folds')
    for o in res:
        pre, post = folds(res[o]['pre']), folds(res[o]['post'])
        print(f'  weights fitted on the {o} score:  blend {fmt(pre)}   after the stage {fmt(post)}')
    a, b = folds(res['blend']['post']), folds(res['after stage']['post'])
    print(f'  after the stage, new weights against current: {np.mean(b) - np.mean(a):+.4f}; per fold ' + ' '.join(f'{q - p:+.3f}' for p, q in zip(a, b)))
    diff = res['blend']['post'] != res['after stage']['post']
    print(f'  labels that differ {diff.sum()} of {N}: {(diff & (res["after stage"]["post"] == y)).sum()} right with the new weights, {(diff & (res["blend"]["post"] == y)).sum()} right with the current ones')
    r0, r1 = recall_score(y, res['blend']['post'], average=None), recall_score(y, res['after stage']['post'], average=None)
    print('  recall, current -> new (changes of 0.01 or more): ' + (', '.join(f'{l} {p:.2f}->{q:.2f}' for l, p, q in zip(labels, r0, r1) if abs(p - q) >= 0.01) or 'none'))
    print('  mean weights over the five folds (std):')
    for o in res:
        w = np.array(res[o]['w']); print(f'    {o:<12} ' + '  '.join(f'{n} {m:.3f} ({s:.3f})' for n, m, s in zip(NAMES, w.mean(0), w.std(0))))
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
