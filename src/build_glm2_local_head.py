"""Build src/latest_predict_seven_center_glm2_localhead.py: the Kaggle script of the 0.685 submission
(src/latest_predict_seven_center_glm2.py) with ONE change, the numbers of the GLM stage's fitted head.

The published head (ll_model.json of the public 0.716 notebook) is a standardisation + an 18-class logistic regression
(C 0.05) on 54 likelihood features, fitted by its authors on all 2,699 passages of train.csv with features computed
on Kaggle's two T4. On Kaggle the first passages of about one decode in ten come out with a degraded likelihood
(about 2% of those rows; do-it-next.md, 2026-11-30). Here the same recipe is fitted on the features of our own pass
(data/ext/glm_local/train_cut160: same tool, segments, prefix and 160-token cut, one RTX 3090, no such rows).
CV of that choice (src/glm_stage_local_cv.py, head refitted without the scored fold, applied to the public features):
0.7083 against 0.7046 for the head fitted on the public features.

What is replaced in ll_model.json: mean, scale, coef, intercept, and the note in 'source'; 'train_changed_in_sample'
(a figure of the published head on its authors' base, not used by the code) is dropped. Everything else is kept:
features and their order, classes, C, W, entropy_ref (the entropy of the base the weight was chosen against),
tok_per_char (time planner), prefix, user turn, max_text_tokens.
In the script: the ll_model.json text, and three paragraphs of the header (what this file is, what is not ours, the
Kaggle inputs). Checked below: every other top-level statement is identical to the original, the four stage files
are identical, and the embedded head, read back and run through the stage's own member_logp, gives sklearn's
log-probabilities on the training features.
First the recipe is checked on the public features: it must give the published head back. It does up to the solver's
stopping point: same standardisation, same objective and C (the published coefficients sit 0.0007 above the exact
minimum of sklearn's objective at C 0.05, ours with the default tolerance 0.0005 above; coefficients within 0.002 of
each other, against 0.025 for a C 10% off). The head is fitted with the settings of the CV (default tolerance).

    OMP_NUM_THREADS=2 python -I src/build_glm2_local_head.py > logs/build_glm2_local_head.out 2>&1
"""
import ast, hashlib, json, os, warnings
import numpy as np, pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression

SRC = 'src/latest_predict_seven_center_glm2.py'
DST = 'src/latest_predict_seven_center_glm2_localhead.py'
RUN = 'data/ext/glm_local/train_cut160'
PUB = 'data/ext/glm_prefix_features'

TITLE_OLD = '(src/latest_predict_seven_center_glm.py) took the public LB from 0.644 to 0.664. NO local CV number (see below).\n'
TITLE_NEW = '''(src/latest_predict_seven_center_glm.py) took the public LB from 0.644 to 0.664.

THIS FILE = src/latest_predict_seven_center_glm2.py (public LB 0.685 on 2026-11-30) with ONE change: the numbers of
the stage's fitted head (ll_model.json: mean, scale, coef, intercept) are refitted on features WE computed. Written
by src/build_glm2_local_head.py; nothing else differs (same blend and weights, same stage files, same settings).
  Why: the public train features the published head was fitted on come from Kaggle's two T4, where the first
  passages of about one decode in ten get a degraded likelihood (about 2% of the rows; do-it-next.md, 2026-11-30).
  Ours come from a pass on one RTX 3090 with the same tool, segments, prefix and 160-token cut
  (data/ext/glm_local/train_cut160), where this does not happen.
  CV (src/glm_stage_local_cv.py: 5 folds by prompt, head refitted without the scored fold, stage as submitted, blend
  without the pair-centred head, base 0.6672): head fitted on our features and applied to the PUBLIC ones, which is
  what it meets on Kaggle, 0.7083 (.704 .691 .720 .709 .718) against 0.7046 (.702 .683 .713 .709 .716) for the head
  fitted on the public ones. +0.0037, no fold lower, +0.001 to +0.004 across variants: inside the noise of these
  comparisons, favourable, not proven. The head below is fitted on all 2,699 rows, like the published one.
'''
NOT_OURS_FIRST = "Not ours: the stage's four Python files and the fitted head (ll_model.json) are copied unchanged from the public\n"
NOT_OURS_LAST = 'two public stacks. The measure here is the public LB against 0.664 (our blend with the first version of the stage).\n'
NOT_OURS_NEW = '''Not ours: the stage's four Python files are copied unchanged from the public notebook "0.716 | Robust GLM-5.3
Likelihood + User Prefix" (estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix, as downloaded on 2026-11-29; its
embedded archive, sha256 8e955eb2...d52b27), and the stage is called with that notebook's arguments. The head's
layout, its 54 features, its weight W, entropy_ref and its recipe (standardise, logistic regression, C 0.05) are that
notebook's too; only its numbers are refitted here. The stage, ntl-segrun and the published head are by Jose Padilla
(estopadilla), the user-turn prefix idea by prvsiyan, the segment GGUFs by jamesliebel, the open weights by Z.ai.

CV of the stage with the published recipe refitted per fold on the public features: 0.7046 (src/glm_stage_cv.py).
The measure for this file is the public LB against 0.685 (the same script with the published head).
'''
INPUTS_FIRST = 'Kaggle: GPU T4 x2, internet off. Inputs = those of the first GLM-stage notebook, with ONE change:\n'
INPUTS_LAST = '  - the output of estopadilla/ntl-glm-likelihood-train is no longer used; it can stay attached or be removed.\n'
INPUTS_NEW = '''Kaggle: GPU T4 x2, internet off. Inputs: those of the notebook that scored 0.685, unchanged (the blend's datasets,
the 25 segment files, the tool). The segments are found by file name and exact size anywhere under /kaggle/input and
the tool by its sha256 with its three CUDA libraries in lib/ next to it, so any complete copy works. Ours
(2026-11-30, account ogrellier):
  - "NTL GLM-5.3 IQ3_XXS segments A (copy)" and "NTL GLM-5.3 IQ3_XXS segments B (copy)" (public) and "NTL
    GLM-5.3-Flash IQ3_XXS segments (copy)" (private): the 19 + 6 segments;
  - "NTL ntl-segrun binary (copy)" (private): ntl-segrun and its libraries.
  The names in the input check's error messages (jamesliebel's mirrors, emptied on 2026-11-30, and the notebook
  estopadilla/ntl-glm-prefix-ab) are those of the original script and are left as they are.
'''


def top_level(src):
    tree = ast.parse(src)
    val = lambda name: next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == name)
    other = [ast.dump(n) for n in tree.body[1:] if not (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'STAGE_FILES')]
    return tree, val, other


def matrix(F, head, ids):
    X = pd.concat([F[tag].reindex(ids).add_prefix(f'{tag}:') for tag in ('flash', 'glm53')], axis=1)
    for c in head['diff_features']: X[f'd:{c}'] = X[f'flash:{c}'] - X[f'glm53:{c}']
    X = X[head['features']].to_numpy(np.float64); assert X.shape == (len(ids), 54) and np.isfinite(X).all()
    return X


def fit(X, y, C, K):
    mu, sd = X.mean(0), X.std(0); assert (sd > 0).all()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lr = LogisticRegression(C=C, max_iter=5000).fit((X - mu) / sd, y)
    assert list(lr.classes_) == list(range(K)) and lr.n_iter_[0] < 5000
    return mu, sd, lr


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    src = open(SRC, encoding='utf-8').read(); tree, val, other_src = top_level(src)
    files = val('STAGE_FILES'); raw = files['ll_model.json']; head = json.loads(raw)
    assert src.count(raw) == 1 and json.dumps(head) == raw, 'the head is not stored as plain json.dumps text'
    t = pd.read_csv('train.csv', dtype={'id': str}); labels = sorted(t.model.unique()); K = len(labels)
    assert head['classes'] == labels and head['train_rows'] == len(t) and head['C'] == 0.05
    y = t.model.map({l: i for i, l in enumerate(labels)}).values; ids = t.id.values
    print(f'{SRC}: sha256 {hashlib.sha256(src.encode()).hexdigest()[:16]}, {len(src):,d} characters; head: {len(head["features"])} features, {K} classes, C {head["C"]}, W {head["W"]}, entropy_ref {head["entropy_ref"]:.4f}')

    # 1. the recipe on the public features must give the published head back
    Fp = {tag: pd.concat([pd.read_csv(f'{PUB}/{d}/{tag}_features.csv', dtype={'id': str}) for d in ('v1_800', 'v2_1899')]).set_index('id') for tag in ('flash', 'glm53')}
    Xp = matrix(Fp, head, ids)
    published = lambda X: log_softmax(((X - np.array(head['mean'])) / np.array(head['scale'])) @ np.array(head['coef']).T + np.array(head['intercept']), 1)
    mu, sd, lr = fit(Xp, y, head['C'], K); mine = lr.predict_log_proba((Xp - mu) / sd); theirs = published(Xp)
    d_coef = np.abs(lr.coef_ - np.array(head['coef'])).max(); d_lp = np.abs(mine - theirs).max(); same = (mine.argmax(1) == theirs.argmax(1)).mean()
    Zp = (Xp - mu) / sd; obj = lambda W, b: float(-head['C'] * log_softmax(Zp @ W.T + b, 1)[np.arange(len(y)), y].sum() + 0.5 * (W ** 2).sum())
    off = max(np.abs(fit(Xp, y, c, K)[2].coef_ - np.array(head['coef'])).max() for c in (0.045, 0.055))
    print(f'recipe check on the public features: mean and scale equal to the published ones: {np.allclose(mu, head["mean"]) and np.allclose(sd, head["scale"])}; '
          f'largest difference in a coefficient {d_coef:.2e} (largest |coefficient| {np.abs(head["coef"]).max():.2f}; with C 10% off: {off:.2e}), in a log-probability {d_lp:.2e}; '
          f'same top class for {same:.4%} of the rows; objective at C {head["C"]}: published {obj(np.array(head["coef"]), np.array(head["intercept"])):.6f}, ours {obj(lr.coef_, lr.intercept_):.6f}')
    assert np.allclose(mu, head['mean']) and np.allclose(sd, head['scale']) and d_coef < 5e-3 and d_coef < off / 5 and same > 0.99, 'the recipe does not reproduce the published head'

    # 2. the same recipe on our features
    Fr = {}
    for tag in ('flash', 'glm53'):
        f = pd.read_csv(f'{RUN}/{tag}_features.csv', dtype={'id': str}).set_index('id'); tm = json.load(open(f'{RUN}/{tag}_timing.json'))
        assert f.index.is_unique and set(f.index) == set(ids) and tm['n_done'] == len(ids) and tm['state_dtype'] == 'f32' and tm['seq_batch'] == 8 and tm['prefix'] == head['prefix']
        assert (f.n_tok.reindex(ids).values == Fp[tag].n_tok.reindex(ids).values).all(), 'token counts differ from the public ones'
        Fr[tag] = f
    Xr = matrix(Fr, head, ids); mu, sd, lr = fit(Xr, y, head['C'], K); ll = lr.predict_log_proba((Xr - mu) / sd)
    new = dict(head); new.update(mean=mu.tolist(), scale=sd.tolist(), coef=lr.coef_.tolist(), intercept=lr.intercept_.tolist(),
                                 source=f'refit of the published recipe on {RUN} (our pass of 2026-11-30, RTX 3090; src/build_glm2_local_head.py)')
    del new['train_changed_in_sample']
    assert list(new) == [k for k in head if k != 'train_changed_in_sample']
    new_raw = json.dumps(new); assert "'''" not in new_raw and json.loads(new_raw) == new
    print(f'\nhead refitted on {RUN}: {len(ids)} rows, {lr.n_iter_[0]} iterations')
    print(f'  on its own training rows (NOT a CV number): head alone, top class right for {(ll.argmax(1) == y).mean():.4f} of the rows (published head on the public features: {(theirs.argmax(1) == y).mean():.4f})')
    print(f'  mean shift of the standardisation, in published scales: largest {np.abs((mu - np.array(head["mean"])) / np.array(head["scale"])).max():.3f}; scale ratio new / published: {np.min(sd / np.array(head["scale"])):.3f} to {np.max(sd / np.array(head["scale"])):.3f}')
    print(f'  coefficients: correlation with the published ones {np.corrcoef(lr.coef_.ravel(), np.array(head["coef"]).ravel())[0, 1]:.4f}; largest |coefficient| {np.abs(lr.coef_).max():.2f} (published {np.abs(head["coef"]).max():.2f})')
    on_pub_new = log_softmax(((Xp - mu) / sd) @ lr.coef_.T + lr.intercept_, 1)
    print(f'  on the public features, new head against published head: same top class for {(on_pub_new.argmax(1) == theirs.argmax(1)).mean():.4f} of the rows; mean |difference| in log-probability {np.abs(on_pub_new - theirs).mean():.3f}')

    # 3. the copy of the script
    out = src.replace(raw, new_raw)
    assert src.count(TITLE_OLD) == 1; out = out.replace(TITLE_OLD, TITLE_NEW)
    for first, last, text in ((NOT_OURS_FIRST, NOT_OURS_LAST, NOT_OURS_NEW), (INPUTS_FIRST, INPUTS_LAST, INPUTS_NEW)):
        assert out.count(first) == 1 and out.count(last) == 1
        a, b = out.index(first), out.index(last) + len(last); assert a < b < out.index('\nimport hashlib')
        out = out[:a] + text + out[b:]
    open(DST, 'w', encoding='utf-8').write(out)

    # 4. checks on the written file
    dst = open(DST, encoding='utf-8').read(); tree2, val2, other_dst = top_level(dst); files2 = val2('STAGE_FILES')
    assert other_dst == other_src, 'a top-level statement other than the header and STAGE_FILES changed'
    assert list(files2) == list(files) and all(files2[k] == files[k] for k in files if k != 'll_model.json'), 'a stage file changed'
    emb = json.loads(files2['ll_model.json']); assert emb == new
    # the script's own checks of the head
    assert emb['format'] == 'ntl-v1-ll-model-1' and sorted(emb['classes']) == labels and emb['max_text_tokens'] == 160
    assert emb['W'] == 1.5 and '{user}' in emb['prefix'] and '{n_words}' in emb['user_template'] and emb['prefix_rows'] == 30 and emb['entropy_ref'] == head['entropy_ref']
    # the stage's own member_logp on the embedded head against sklearn
    st = ast.parse(files2['v1_stage.py']); fn = next(n for n in st.body if isinstance(n, ast.FunctionDef) and n.name == 'member_logp')
    ns = {'np': np, 'pd': pd, 'log_softmax': log_softmax}; exec(compile(ast.Module([fn], []), 'v1_stage.member_logp', 'exec'), ns)
    got = ns['member_logp'](emb, Fr, list(ids)); d = np.abs(got - ll).max()
    print(f'\n{DST} written: sha256 {hashlib.sha256(dst.encode()).hexdigest()[:16]}, {len(dst):,d} characters')
    print(f'  every top-level statement outside the header and STAGE_FILES identical to the original: True ({len(other_dst)} statements); the four stage files identical: True')
    print(f'  embedded head read back and run through the stage\'s member_logp on the training features: largest difference with sklearn {d:.2e}; same top class for {(got.argmax(1) == ll.argmax(1)).mean():.4%}')
    assert d < 1e-9
    import difflib
    diff = [l for l in difflib.unified_diff(src.splitlines(), dst.splitlines(), lineterm='', n=0) if l[:1] in '+-' and l[:3] not in ('+++', '---')]
    print(f'  lines removed {sum(l[0] == "-" for l in diff)}, added {sum(l[0] == "+" for l in diff)}; outside the header (first ' + str(dst.index("\nimport hashlib") and dst[:dst.index("\nimport hashlib")].count("\n") + 1) + ' lines) the only changed line is the head: '
          + str([l[:40] for l in diff if l[1:].startswith("'ll_model.json'")]))

    # 5. the shipped head in the stage, on the protocol of src/glm_stage_cv.py with the PUBLIC features as the test
    #    features (Kaggle-like). NOT a CV number: this head has seen the label of every row, as the published one has.
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sklearn.metrics import balanced_accuracy_score as bacc
    from sklearn.model_selection import GroupKFold
    from blend_hill_climb import run_optimization
    from center_probe_retune import SETS
    from glm_stage_cv import stage, STAGE
    members = SETS['seven']; N = len(t); splits = list(GroupKFold(5).split(t, y, t.prompt_id.values))
    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in members]); B = np.zeros((N, K))
    for tr, te in splits: B[te] = np.tensordot(run_optimization(Xm[:, tr], y[tr], Xm[:, tr], y[tr], members, 200, lambda s: None), Xm, axes=1)[te]
    glm_cols = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]; fmt = lambda f: f'{np.mean(f):.4f} (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    def run_stage(ll):
        pred = np.full(N, -1)
        for _, te in splits: pred[te] = stage(B[te], ll[te], glm_cols, STAGE[0], emb['W'], emb['entropy_ref'])[0]
        return pred
    b0 = B.argmax(1); folds = lambda p: [bacc(y[te], p[te]) for _, te in splits]
    print(f'\nthe two finished heads in the stage, public features as the test features (in sample for both heads, NOT CV; base {fmt(folds(b0))}):')
    for name, ll_ in (('published head', theirs), ('refitted head (this file)', on_pub_new)):
        p_ = run_stage(ll_); ch = p_ != b0
        print(f'  {name:<26s} {fmt(folds(p_))}   labels changed {ch.sum()} of {N} ({ch.mean():.3f}; the stage\'s guard stops above 0.25): {(ch & (p_ == y)).sum()} now right, {(ch & (b0 == y)).sum()} now wrong')
    p_new, p_old = run_stage(on_pub_new), run_stage(theirs); d_ = p_new != p_old
    print(f'  the two differ on {d_.sum()} labels: {(d_ & (p_new == y)).sum()} right with the refitted head, {(d_ & (p_old == y)).sum()} with the published one')
    print('done')


if __name__ == '__main__':
    main()
