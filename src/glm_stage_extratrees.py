"""ExtraTrees stacker (shallow: depth <= 3, 3,000 trees) in place of the weighted blend, with and without the GLM
likelihood features.

Today: weighted sum of the seven members' log-probabilities (0.6672), then the GLM likelihood stage adds its member's
log-probabilities on the top 30% GLM-looking passages (0.7046). Here an ExtraTreesClassifier is fitted, for the scored
fold k, on the other four folds' rows (GroupKFold(5) by prompt, the usual folds), with as inputs:
  members        the seven members' out-of-fold log-probabilities (7 x 18 = 126 columns)       -> compare with 0.6672
  members + ll   the same + the 54 GLM likelihood features of every passage (180 columns)      -> compare with 0.7046
  members, then the stage applied to the stacker's log-probabilities as it is to the blend's   -> compare with 0.7046
As for the blend weights, the members' predictions of the training rows are out of fold but come from models that saw
fold k (the usual stacking protocol here). Nothing is chosen: depth x max_features is shown whole, one seed, plus a
second seed for the noise of the forest itself.

    OMP_NUM_THREADS=2 python src/glm_stage_extratrees.py > logs/glm_stage_extratrees.out 2>&1
"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score as bacc, recall_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from center_probe_retune import SETS
from glm_stage_cv import FEAT_DIR, STAGE, member, stage

MEMBERS, TREES = SETS['seven'], 3000
COVER, W_STAGE, C_STAGE = STAGE
DEPTHS, MAXF = [2, 3], ['sqrt', 0.3, 1.0]
WATCH = ['glm-5.3', 'glm-5.3-flash', 'claude-fable-5', 'gemini-3.7-flash']


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv', dtype={'id': str}); labels = sorted(t.model.unique()); K = len(labels)
    y = t.model.map({l: i for i, l in enumerate(labels)}).values; N = len(t)
    splits = list(GroupKFold(5).split(t, y, t.prompt_id.values))
    fmt = lambda f: f'{np.mean(f):.4f} (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    folds = lambda pred: [bacc(y[te], pred[te]) for _, te in splits]
    glm_cols = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]
    rec = lambda pred: ', '.join(f'{l} {recall_score(y, pred, average=None)[labels.index(l)]:.2f}' for l in WATCH)

    head = json.load(open(f'{FEAT_DIR}/ll_model_716.json')); h_ref = head['entropy_ref']; F = {}
    for tag in ('flash', 'glm53'):
        f = pd.concat([pd.read_csv(f'{FEAT_DIR}/{d}/{tag}_features.csv', dtype={'id': str}) for d in ('v1_800', 'v2_1899')]).set_index('id')
        assert f.index.is_unique and set(f.index) == set(t.id); F[tag] = f.reindex(t.id).add_prefix(f'{tag}:')
    X = pd.concat([F['flash'], F['glm53']], axis=1)
    for col in head['diff_features']: X[f'd:{col}'] = X[f'flash:{col}'] - X[f'glm53:{col}']
    X = X[head['features']].to_numpy(np.float64); assert np.allclose(X.mean(0), head['mean'])
    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS]); assert Xm.shape == (len(MEMBERS), N, K)
    M = Xm.transpose(1, 0, 2).reshape(N, -1)  # rows x 126
    LL = np.zeros((N, K))
    for tr, te in splits: LL[te] = member(X, y, tr, te, C_STAGE, K)

    # references with nothing fitted on the blend side: equal weights, then the stage
    E = Xm.mean(0); e_stage = np.full(N, -1)
    for _, te in splits: e_stage[te] = stage(E[te], LL[te], glm_cols, COVER, W_STAGE, h_ref)[0]
    print(f'references: hill-climbed blend 0.6672 / + stage 0.7046 (src/glm_stage_cv.py); equal weights {fmt(folds(E.argmax(1)))} / + stage {fmt(folds(e_stage))}')
    print(f'{TREES} trees, {N} rows, inputs: members {M.shape[1]} columns, + ll {M.shape[1] + X.shape[1]} columns\n')

    def fit(inputs, depth, maxf, seed=0):
        P = np.zeros((N, K))
        for tr, te in splits:
            et = ExtraTreesClassifier(n_estimators=TREES, max_depth=depth, max_features=maxf, n_jobs=2, random_state=seed).fit(inputs[tr], y[tr])
            assert list(et.classes_) == list(range(K)); P[te] = et.predict_proba(inputs[te])
        return P

    best = {}
    for name, inputs in (('members', M), ('members + ll', np.hstack([M, X]))):
        print(f'== ExtraTrees on {name}')
        for depth in DEPTHS:
            for maxf in MAXF:
                P = fit(inputs, depth, maxf); pred = P.argmax(1); f = folds(pred); line = f'  depth {depth}, max_features {maxf!s:<5} {fmt(f)}   recall {rec(pred)}'
                if name == 'members':
                    s = np.full(N, -1); lp = np.log(np.clip(P, 1e-12, 1))
                    for _, te in splits: s[te] = stage(lp[te], LL[te], glm_cols, COVER, W_STAGE, h_ref)[0]
                    line += f'\n      then the stage: {fmt(folds(s))}   recall {rec(s)}'
                print(line + f'   [{time.time() - T:.0f} s]', flush=True)
                best[name, depth, maxf] = np.mean(f)
    g = max((k for k in best if k[0] == 'members + ll'), key=best.get)
    f2 = folds(fit(np.hstack([M, X]), g[1], g[2], seed=1).argmax(1))
    print(f'\nforest noise: members + ll, depth {g[1]}, max_features {g[2]}, second seed: {fmt(f2)} (first seed {best[g]:.4f})')
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
