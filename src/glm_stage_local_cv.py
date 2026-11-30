"""5-fold CV of the GLM likelihood stage with the features of OUR local scoring pass, against the public features.

src/glm_stage_cv.py gave 0.7046 for the stage as submitted (cover 0.30, W 1.5, C 0.05), with the head refitted
without the scored fold on the public train features: the first 160 tokens of each passage, scored on Kaggle's two T4.
scripts/run_glm_local_scores.sh scored the same 2,699 passages on this machine at FULL length and kept the per-token
scores (data/ext/glm_local/train_full). Question: does the stage do better when the features see the whole passage
(38% of the train passages are longer than 160 tokens)?

Same protocol as src/glm_stage_cv.py, its functions imported: GroupKFold(5) by prompt, seven-member blend with weights
fitted on the other four folds (base 0.6672), head = StandardScaler + LogisticRegression on the 54 features of the
other four folds, stage applied to each scored fold on its own. Only the 54 features change:
  public 160    the public features (reference: must give 0.7046);
  local 160     our per-token scores cut to the first 160 tokens. The control: same window as the public features,
                other machine (one RTX 3090; typical gap 0.09 to 0.13 sd of a feature, and 51 passages for GLM-5.3,
                17 for Flash, where the public run gives a much lower likelihood than ours:
                logs/glm_local_full_glm53_groups.out);
  local full    our per-token scores, whole passage: the question;
  local L       other windows, for the shape of the curve;
  run 160       a second local pass cut at 160 tokens INSIDE the run (data/ext/glm_local/train_cut160, when it is
                there): exactly what Kaggle computes, on this machine. The clean candidate for refitting the head.
The windows are cut offline from ONE full-length pass. The tool's scores are not causal (the scores of the first
tokens change a little when the rest of the passage is there, logs/glm_local_diag.out), so "local 160" is not exactly
what a pass cut at 160 would give; "local full" is exact.
Read "local full" against "local 160" (same machine, same pass, only the window differs) and "local 160" against
"public 160" (same window, other machine).
Then the head fitted on one machine's features and applied to the other's (what a head fitted here and run on Kaggle
would meet), at 160 tokens.

For each variant: the head alone on all rows, the stage at the submitted settings, the mean over the 12 neighbouring
settings (cover 0.20 to 0.40, W 1 to 2, C 0.05: less dependent on one cell), and against a reference variant the
out-of-fold labels that differ and how many of them each side has right.
The .npz files come out of the sandbox: read without pickle, ids from the features CSV.

    OMP_NUM_THREADS=2 python -I src/glm_stage_local_cv.py > logs/glm_stage_local_cv.out 2>&1
"""
import ast, json, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bacc, recall_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blend_hill_climb import run_optimization
from center_probe_retune import SETS
from glm_stage_cv import stage, STAGE, WATCH, FEAT_DIR

MEMBERS = SETS['seven']
LOCAL = 'data/ext/glm_local/train_full'
RUN160 = 'data/ext/glm_local/train_cut160'
WINDOWS = [64, 96, 128, 160, 200, 256, 320]
NEAR = [(c, w) for c in (0.20, 0.25, 0.30, 0.40) for w in (1.0, 1.5, 2.0)]
CS = [0.01, 0.05, 0.25]


def fit_predict(Xa, Xb, y, tr, te, C, n_classes):
    """log-probs of the rows te of Xb from the head fitted on the rows tr of Xa (standardised with Xa[tr])."""
    mu, sd = Xa[tr].mean(0), Xa[tr].std(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lr = LogisticRegression(C=C, max_iter=5000).fit((Xa[tr] - mu) / sd, y[tr])
    assert list(lr.classes_) == list(range(n_classes))
    return lr.predict_log_proba((Xb[te] - mu) / sd)


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv', dtype={'id': str}); labels = sorted(t.model.unique()); K = len(labels)
    y = t.model.map({l: i for i, l in enumerate(labels)}).values; N = len(t)
    splits = list(GroupKFold(5).split(t, y, t.prompt_id.values)); tests = [te for _, te in splits]
    fmt = lambda f: f'{np.mean(f):.4f} (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    folds = lambda pred: [bacc(y[te], pred[te]) for te in tests]
    rec = lambda pred: recall_score(y, pred, average=None)
    glm_cols = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]
    head = json.load(open(f'{FEAT_DIR}/ll_model_716.json')); assert head['classes'] == labels; h_ref = head['entropy_ref']
    chars = t.set_index('id').text.astype(str).str.len()

    def matrix(F):
        X = pd.concat([F[tag].reindex(t.id).add_prefix(f'{tag}:') for tag in ('flash', 'glm53')], axis=1)
        for c in head['diff_features']: X[f'd:{c}'] = X[f'flash:{c}'] - X[f'glm53:{c}']
        X = X[head['features']].to_numpy(np.float64); assert X.shape == (N, 54) and np.isfinite(X).all()
        return X

    # the public features (as in glm_stage_cv.py)
    F = {}
    for tag in ('flash', 'glm53'):
        f = pd.concat([pd.read_csv(f'{FEAT_DIR}/{d}/{tag}_features.csv', dtype={'id': str}) for d in ('v1_800', 'v2_1899')]).set_index('id')
        assert f.index.is_unique and set(f.index) == set(t.id); F[tag] = f
    XS = {'public 160': matrix(F)}
    assert np.allclose(XS['public 160'].mean(0), head['mean']) and np.allclose(XS['public 160'].std(0), head['scale']), 'not the features the published head was fitted on'

    # our per-token scores, cut offline at each window with the stage's own features.py
    tree = ast.parse(open('src/latest_predict_seven_center_glm2.py').read())
    files = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'STAGE_FILES')
    ns = {}; exec(files['features.py'], ns); one = ns['one']
    S = {}
    for tag in ('flash', 'glm53'):
        z = np.load(f'{LOCAL}/{tag}_scores.npz', allow_pickle=False); sc, off = z['scores'], z['offsets']
        own = pd.read_csv(f'{LOCAL}/{tag}_features.csv', dtype={'id': str}); ids = own['id'].values
        assert len(ids) == len(off) - 1 == N and set(ids) == set(t.id) and sc.shape == (off[-1], 4)
        S[tag] = (sc, off, ids, own.set_index('id'))
    n_tok = pd.Series(np.diff(S['flash'][1]), index=S['flash'][2]).reindex(t.id).values
    assert (n_tok == pd.Series(np.diff(S['glm53'][1]), index=S['glm53'][2]).reindex(t.id).values).all()

    def local(L):
        out = {}
        for tag, (sc, off, ids, own) in S.items():
            out[tag] = pd.DataFrame([one(sc[off[i]:(off[i + 1] if L is None else min(off[i + 1], off[i] + L))], chars[ids[i]]) for i in range(N)], index=ids)
            if L is None: assert np.abs(out[tag] - own[out[tag].columns]).max().max() < 1e-5   # the whole passage = the run's own CSV
        return matrix(out)
    for L in WINDOWS: XS[f'local {L}'] = local(L)
    XS['local full'] = local(None)
    has_run = all(os.path.exists(f'{RUN160}/{tag}_scores.npz') for tag in ('flash', 'glm53'))
    if has_run:
        R = {}
        for tag in ('flash', 'glm53'):
            f = pd.read_csv(f'{RUN160}/{tag}_features.csv', dtype={'id': str}).set_index('id'); assert f.index.is_unique and set(f.index) == set(t.id)
            assert (f.n_tok.reindex(t.id).values == np.minimum(n_tok, 160)).all(); R[tag] = f
        XS['run 160'] = matrix(R)
    print(f'train.csv {N} rows; tokens per passage: median {int(np.median(n_tok))}, max {n_tok.max()}; longer than 160 tokens: {(n_tok > 160).sum()} ({(n_tok > 160).mean():.1%}); '
          + 'passages cut by each window: ' + ', '.join(f'{L}: {(n_tok > L).mean():.0%}' for L in WINDOWS))

    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS]); assert Xm.shape == (len(MEMBERS), N, K)
    B = np.zeros((N, K))
    for tr, te in splits: B[te] = np.tensordot(run_optimization(Xm[:, tr], y[tr], Xm[:, tr], y[tr], MEMBERS, 200, lambda s: None), Xm, axes=1)[te]
    base = folds(B.argmax(1)); b0 = B.argmax(1)
    print(f'seven-member blend (base): {fmt(base)}   [{time.time() - T:.0f} s]\n', flush=True)

    def run(ll, cover, W):
        pred = np.full(N, -1); kept = np.zeros(N, bool)
        for te in tests:
            p, sel, _ = stage(B[te], ll[te], glm_cols, cover, W, h_ref); pred[te] = p; kept[te[sel]] = True
        return pred, kept

    def oof(Xa, Xb, C):
        ll = np.zeros((N, K))
        for tr, te in splits: ll[te] = fit_predict(Xa, Xb, y, tr, te, C, K)
        return ll

    def paired(p, q):
        d = p != q; return f'{d.sum():>3d} labels differ, right: {(d & (p == y)).sum():>3d} here / {(d & (q == y)).sum():>3d} there'

    res = {}
    def report(name, ll, ref=None):
        pred, kept = run(ll, STAGE[0], STAGE[1]); f = folds(pred); near = np.mean([np.mean(folds(run(ll, c, w)[0])) for c, w in NEAR])
        res[name] = pred; r = rec(pred)
        print(f'  {name:<34s} head alone {np.mean(folds(ll.argmax(1))):.4f}   stage {fmt(f)}  {np.mean(f) - np.mean(base):+.4f} over the base   12 nearby settings {near:.4f}   '
              f'recall ' + ' / '.join(f'{r[labels.index(l)]:.2f}' for l in WATCH) + (f'   against {ref}: {paired(pred, res[ref])}' if ref else ''), flush=True)
        return np.mean(f)

    print(f'== the stage as submitted (cover {STAGE[0]}, W {STAGE[1]}, C {STAGE[2]}), head refitted without the scored fold; recall of ' + ' / '.join(WATCH))
    LL = {name: oof(X, X, STAGE[2]) for name, X in XS.items()}
    report('public 160', LL['public 160'])
    report('local 160', LL['local 160'], 'public 160')
    report('local full', LL['local full'], 'local 160')
    p_full, p_160, p_pub = res['local full'], res['local 160'], res['public 160']
    print(f'  local full against public 160: {paired(p_full, p_pub)}')
    long = n_tok > 160
    for nm, m in (('passages longer than 160 tokens', long), ('passages that fit in 160 tokens', ~long)):
        print(f'  {nm} ({m.sum()}): plain accuracy  public 160 {(p_pub[m] == y[m]).mean():.4f}   local 160 {(p_160[m] == y[m]).mean():.4f}   local full {(p_full[m] == y[m]).mean():.4f}   base {(b0[m] == y[m]).mean():.4f}')

    print('\n== window length (cut offline from the full-length pass; an approximation except "full")')
    for L in WINDOWS: report(f'local {L}', LL[f'local {L}'], 'local 160' if L != 160 else None)
    report('local full', LL['local full'], 'local 160')

    print('\n== other C for the head (not chosen: shown for robustness)')
    for C in CS:
        if C == STAGE[2]: continue
        for name in ('public 160', 'local 160', 'local full'): report(f'{name}, C {C:g}', oof(XS[name], XS[name], C))

    print('\n== head fitted on one machine\'s features, applied to the other\'s (160 tokens, C 0.05)')
    report('fit public 160, test public 160', LL['public 160'])
    report('fit local 160, test public 160', oof(XS['local 160'], XS['public 160'], STAGE[2]), 'fit public 160, test public 160')
    report('fit public 160, test local 160', oof(XS['public 160'], XS['local 160'], STAGE[2]), 'local 160')
    report('fit local full, test public 160', oof(XS['local full'], XS['public 160'], STAGE[2]), 'fit public 160, test public 160')
    if has_run:
        print('\n== the pass cut at 160 inside the run ("run 160"), C 0.05')
        report('run 160', LL['run 160'], 'public 160')
        print(f'  run 160 against local 160 (same machine, other decodes): {paired(res["run 160"], res["local 160"])}')
        report('fit public 160, test public 160', LL['public 160'])
        report('fit run 160, test public 160', oof(XS['run 160'], XS['public 160'], STAGE[2]), 'fit public 160, test public 160')
        report('fit local 160, test public 160', oof(XS['local 160'], XS['public 160'], STAGE[2]), 'fit public 160, test public 160')
        report('fit run 160, test local 160', oof(XS['run 160'], XS['local 160'], STAGE[2]), 'local 160')
        report('fit local 160, test run 160', oof(XS['local 160'], XS['run 160'], STAGE[2]), 'run 160')
        report('fit public 160, test run 160', oof(XS['public 160'], XS['run 160'], STAGE[2]), 'run 160')
        # two local copies of each training row (run 160 and local 160: the same passages scored in other decodes)
        def oof2(Xtest):
            ll = np.zeros((N, K)); Xa = np.concatenate([XS['run 160'], XS['local 160']]); ya = np.concatenate([y, y])
            for tr, te in splits:
                tr2 = np.concatenate([tr, tr + N]); mu, sd = Xa[tr2].mean(0), Xa[tr2].std(0)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore'); lr = LogisticRegression(C=STAGE[2], max_iter=5000).fit((Xa[tr2] - mu) / sd, ya[tr2])
                ll[te] = lr.predict_log_proba((Xtest[te] - mu) / sd)
            return ll
        report('fit both local copies, test public', oof2(XS['public 160']), 'fit public 160, test public 160')
        report('fit both local copies, test run 160', oof2(XS['run 160']), 'run 160')
        for C in CS:
            if C == STAGE[2]: continue
            report(f'fit run 160, test public, C {C:g}', oof(XS['run 160'], XS['public 160'], C)); report(f'fit public, test public, C {C:g}', oof(XS['public 160'], XS['public 160'], C))
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
