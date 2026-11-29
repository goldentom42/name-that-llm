"""5-fold CV of the GLM likelihood stage (second version, user-turn prefix) on our seven-member blend.

The stage (src/latest_predict_seven_center_glm2.py) scores the passages our blend finds most GLM-like under the real
GLM-5.3-Flash and GLM-5.3, turns 54 likelihood features into 18 class log-probabilities with a logistic regression
and adds them to the blend's scores for those passages. On Kaggle the regression is the one its authors fitted on all
of train.csv, so it has no CV. Its train features are public (output of the notebook estopadilla/ntl-glm-prefix-ab,
versions 1 and 2: 800 + 1,899 passages = all of train.csv, both models, same prefix and 160-token cut as the stage;
a refit on all rows reproduces the published head). Here the regression is refitted WITHOUT the scored fold.

For the scored fold k (GroupKFold(5) by prompt, the usual folds):
  base    seven-member blend, weights fitted on the other four folds (the 0.6672 of do-it-next.md). No pair-centred
          head: it needs simulated test sets and is not part of the 0.6672 reference.
  member  StandardScaler + LogisticRegression(C) on the 54 features of the other four folds.
  stage   as v1_stage.py: the fold's passages are ranked by the blend's probability of glm-5.3 + glm-5.3-flash, the
          top `cover` share is kept; the blend's log-probs z are rescaled by the temperature T' that brings their
          mean entropy over the fold to the head's entropy_ref (0.5692, from ll_model.json); on the kept passages the
          label becomes argmax(z + (W / T') * log p_member).
Shown: the stage's own settings (cover 0.30, W 1.5, C 0.05), the whole grid, and a NESTED choice: for fold k the
(cover, W, C) that is best on the other four folds, where each of those folds is itself scored with a blend and a
member fitted without it and without fold k (so fold k's labels touch nothing that chooses its settings).

Not covered: the first version of the stage (empty user turn; its train features are in another notebook), the
effect of the pair-centred head on the ranking, and the time limit (on Kaggle the stage may score fewer passages).

    OMP_NUM_THREADS=2 python src/glm_stage_cv.py > logs/glm_stage_cv.out 2>&1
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

MEMBERS = SETS['seven']
FEAT_DIR = 'data/ext/glm_prefix_features'
COVERS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.00]
WS = [0.5, 1.0, 1.5, 2.0, 3.0]
CS = [0.01, 0.05, 0.25]
STAGE = (0.30, 1.5, 0.05)  # cover, W, C of the stage as submitted
WATCH = ['glm-5.3', 'glm-5.3-flash', 'claude-fable-5']


def entropy(z): return float(-(np.exp(z) * z).sum(1).mean())


def match_temperature(z, h_ref):
    """v1_stage.py's: T' with mean entropy of log_softmax(T' z) equal to h_ref."""
    lo, hi = 1e-3, 1e3
    if entropy(log_softmax(z * hi, 1)) > h_ref or entropy(log_softmax(z * lo, 1)) < h_ref: raise ValueError('entropy_ref out of reach')
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if entropy(log_softmax(z * mid, 1)) > h_ref: lo = mid
        else: hi = mid
    return float(np.sqrt(lo * hi))


def member(X, y, tr, te, C, n_classes):
    """log-probs of the rows te from a regression fitted on the rows tr (the published head's recipe: standardise, L2 logistic regression)."""
    mu, sd = X[tr].mean(0), X[tr].std(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lr = LogisticRegression(C=C, max_iter=5000).fit((X[tr] - mu) / sd, y[tr])
    assert list(lr.classes_) == list(range(n_classes))
    return lr.predict_log_proba((X[te] - mu) / sd)


def stage(z, ll, glm_cols, cover, W, h_ref):
    """z: blend scores of one test set, ll: member log-probs of the same rows -> labels after the stage, rows kept, T'."""
    zl = log_softmax(z, 1); order = np.argsort(-np.exp(zl[:, glm_cols]).sum(1), kind='stable')
    sel = order[:int(cover * len(z))]; tp = match_temperature(zl, h_ref)
    pred = zl.argmax(1); pred[sel] = (zl[sel] + (W / tp) * ll[sel]).argmax(1)
    return pred, sel, tp


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv', dtype={'id': str}); labels = sorted(t.model.unique()); K = len(labels)
    y = t.model.map({l: i for i, l in enumerate(labels)}).values; N = len(t)
    splits = list(GroupKFold(5).split(t, y, t.prompt_id.values)); fold_of = np.zeros(N, int)
    for k, (_, te) in enumerate(splits): fold_of[te] = k
    fmt = lambda f: f'{np.mean(f):.4f} (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    glm_cols = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]

    # the public train features, both runs joined, in the head's column order
    head = json.load(open(f'{FEAT_DIR}/ll_model_716.json')); assert head['classes'] == labels
    F = {}
    for tag in ('flash', 'glm53'):
        parts = [pd.read_csv(f'{FEAT_DIR}/{d}/{tag}_features.csv', dtype={'id': str}) for d in ('v1_800', 'v2_1899')]
        f = pd.concat(parts).set_index('id'); assert f.index.is_unique and set(f.index) == set(t.id)
        F[tag] = f.reindex(t.id).add_prefix(f'{tag}:')
    X = pd.concat([F['flash'], F['glm53']], axis=1)
    for c in head['diff_features']: X[f'd:{c}'] = X[f'flash:{c}'] - X[f'glm53:{c}']
    X = X[head['features']].to_numpy(np.float64); assert X.shape == (N, 54) and np.isfinite(X).all()
    assert np.allclose(X.mean(0), head['mean']) and np.allclose(X.std(0), head['scale']), 'not the features the published head was fitted on'
    h_ref = head['entropy_ref']
    print(f'train.csv {N} rows, features {X.shape} = those of the published head (same means and scales); entropy_ref {h_ref:.4f}')

    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS]); assert Xm.shape == (len(MEMBERS), N, K)
    fit_w = lambda tr: run_optimization(Xm[:, tr], y[tr], Xm[:, tr], y[tr], MEMBERS, 200, lambda s: None)
    B = np.zeros((N, K))
    for k, (tr, te) in enumerate(splits): B[te] = np.tensordot(fit_w(tr), Xm, axes=1)[te]
    folds = lambda pred: [bacc(y[te], pred[te]) for _, te in splits]
    base = folds(B.argmax(1)); rec = lambda pred: recall_score(y, pred, average=None)
    print(f'seven-member blend (base): {fmt(base)}   recall ' + ', '.join(f'{l} {rec(B.argmax(1))[labels.index(l)]:.2f}' for l in WATCH) + f'   [{time.time() - T:.0f} s]', flush=True)

    # the member alone, out of fold, and the published head on the same rows (it has seen them: for reference only)
    LL = {C: np.zeros((N, K)) for C in CS}
    for C in CS:
        for tr, te in splits: LL[C][te] = member(X, y, tr, te, C, K)
    pub = log_softmax(((X - np.array(head['mean'])) / np.array(head['scale'])) @ np.array(head['coef']).T + np.array(head['intercept']), 1)
    print('\nmember alone, all rows, out of fold: ' + ';  '.join(f'C {C:g}: {fmt(folds(LL[C].argmax(1)))}' for C in CS))
    print(f'published head on its own training rows (not a CV number): {bacc(y, pub.argmax(1)):.4f}')

    def run(z_of, ll_of, cover, W, rows_sets):
        """labels after the stage, each test set (a fold) handled on its own, as on Kaggle."""
        pred = np.full(N, -1); sel_all = []; tps = []
        for rows in rows_sets:
            p, sel, tp = stage(z_of[rows], ll_of[rows], glm_cols, cover, W, h_ref); pred[rows] = p; sel_all.append(rows[sel]); tps.append(tp)
        return pred, np.concatenate(sel_all), tps

    tests = [te for _, te in splits]
    print('\n== the stage as submitted: cover 0.30, W 1.5, C 0.05 (member refitted without the scored fold)')
    pred, sel, tps = run(B, LL[STAGE[2]], STAGE[0], STAGE[1], tests); f = folds(pred); b0 = B.argmax(1); ch = pred != b0
    print(f'  {fmt(f)}   {np.mean(f) - np.mean(base):+.4f} over the base; per fold ' + ' '.join(f'{a - b:+.3f}' for a, b in zip(f, base)))
    print(f'  temperature T\' per fold: ' + ' '.join(f'{x:.2f}' for x in tps) + f'  (weight on the member = W / T\'; base entropy {entropy(log_softmax(B, 1)):.3f})')
    print(f'  rows kept {len(sel)} of {N}; labels changed {ch.sum()} ({ch.mean():.3f} of all, {ch.sum() / len(sel):.3f} of the kept): {(ch & (pred == y)).sum()} now right, {(ch & (b0 == y)).sum()} now wrong, {(ch & (pred != y) & (b0 != y)).sum()} wrong before and after')
    insel = np.zeros(N, bool); insel[sel] = True
    print('  recall base -> stage (share of the class among the kept rows): ' + ', '.join(f'{l} {rec(b0)[labels.index(l)]:.2f} -> {rec(pred)[labels.index(l)]:.2f} ({insel[y == labels.index(l)].mean():.2f})' for l in WATCH))
    print('  recall of every class, base -> stage: ' + ', '.join(f'{l} {a:.2f}->{b:.2f}' for l, a, b in zip(labels, rec(b0), rec(pred)) if abs(a - b) >= 0.005))
    pp, _, _ = run(B, pub, STAGE[0], STAGE[1], tests)
    print(f'  with the published head instead (it has seen every row: NOT a CV number, shown to size the optimism): {fmt(folds(pp))}')

    print('\n== whole grid, 5-fold mean, difference to the base (rows: cover; columns: W)')
    grid = {}
    for C in CS:
        print(f'  C {C:g}' + ' ' * 6 + ''.join(f'W {W:<7g}' for W in WS))
        for cover in COVERS:
            for W in WS: grid[cover, W, C] = folds(run(B, LL[C], cover, W, tests)[0])
            print(f'    cover {cover:<5.2f}' + ''.join(f'{np.mean(grid[cover, W, C]) - np.mean(base):+.4f}  ' for W in WS))
    best = max(grid, key=lambda g: np.mean(grid[g]))
    print(f'  best cell (chosen on the scored folds, optimistic): cover {best[0]}, W {best[1]}, C {best[2]}: {fmt(grid[best])}')
    print('  recall glm-5.3 / glm-5.3-flash / claude-fable-5 by cover (W 1.5, C 0.05): ' + ';  '.join(
        f'{cover:g}: ' + '/'.join(f'{rec(run(B, LL[0.05], cover, 1.5, tests)[0])[labels.index(l)]:.2f}' for l in WATCH) for cover in COVERS))

    print(f'\n== nested choice of (cover, W, C)   [{time.time() - T:.0f} s]', flush=True)
    nested = np.full(N, -1); chosen = []
    for k in range(5):
        inner = [j for j in range(5) if j != k]; Bi = np.zeros((N, K)); Li = {C: np.zeros((N, K)) for C in CS}
        for j in inner:
            tr = np.where((fold_of != k) & (fold_of != j))[0]; te = np.where(fold_of == j)[0]
            Bi[te] = np.tensordot(fit_w(tr), Xm, axes=1)[te]
            for C in CS: Li[C][te] = member(X, y, tr, te, C, K)
        sets = [np.where(fold_of == j)[0] for j in inner]; rows = np.concatenate(sets)
        sc = {g: np.mean([bacc(y[s], run(Bi, Li[g[2]], g[0], g[1], sets)[0][s]) for s in sets]) for g in grid}
        inner_base = np.mean([bacc(y[s], Bi[s].argmax(1)) for s in sets])
        g = max(sc, key=sc.get); chosen.append(g); te = tests[k]
        nested[te] = stage(B[te], LL[g[2]][te], glm_cols, g[0], g[1], h_ref)[0]
        print(f'  fold {k}: chosen cover {g[0]}, W {g[1]}, C {g[2]} (inner {sc[g]:.4f}, inner base {inner_base:.4f}, inner at the stage\'s settings {sc[STAGE]:.4f})   [{time.time() - T:.0f} s]', flush=True)
    f = folds(nested)
    print(f'  nested: {fmt(f)}   {np.mean(f) - np.mean(base):+.4f} over the base; per fold ' + ' '.join(f'{a - b:+.3f}' for a, b in zip(f, base)))
    print(f'  for comparison, the stage\'s settings: {fmt(grid[STAGE])}')
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
