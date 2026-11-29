"""The GLM likelihood stage (second version) on top of the blend WITH the pair-centred head, and what is left after it.

src/glm_stage_cv.py scored the stage on the seven-member blend alone (0.6672 -> 0.7046). The Kaggle script
(src/latest_predict_seven_center_glm2.py) gives the stage the blend + 0.75 x head scores: the stage ranks the
passages and matches its temperature on those. Here both are put together on the simulated test sets of
src/center_probe_cluster.py (train.csv prompts split into small groups + pool distractors, pairs found by TF-IDF
mutual nearest neighbours as on Kaggle; set-up copied from src/postproc_probe.py).

1. For each scenario: blend, blend + head, blend + stage, blend + head + stage. The stage is applied to each simulated
   test set on its own (ranking and temperature inside the set, train.csv rows only), at its submitted settings
   (cover 0.30, W 1.5, C 0.05). Every row is scored with a blend, a head and a likelihood member fitted without its
   fold. Balanced accuracy, GroupKFold(5) by prompt, mean of the REPS splits.
2. What is left after the stage, on the blend + stage predictions (no head: one fixed set of predictions, the 0.7046):
   recall per class, where each class's errors go, and for each block of sibling models what balanced accuracy would
   be if the errors inside the block were all fixed (a ceiling, not a forecast).

Nothing is chosen here.

    OMP_NUM_THREADS=2 python src/glm_stage_head_cv.py > logs/glm_stage_head_cv.out 2>&1
"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score as bacc, recall_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import center_probe_cluster as c
from blend_hill_climb import run_optimization
from center_probe import centred, feats
from center_probe_extract import FOLDS, OUT
from center_probe_retune import SETS
from glm_stage_cv import FEAT_DIR, STAGE, member, stage

MEMBERS, HEAD_A, HEAD_L2 = SETS['seven'], 0.75, 1e-4
COVER, W_STAGE, C_STAGE = STAGE
FAMILY = lambda l: l.split('-')[0]  # claude, gemini, glm, gpt, kimi, qwen3.8


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv', dtype={'id': str}); labels = sorted(t.model.unique()); K = len(labels)
    y = t.model.map({l: i for i, l in enumerate(labels)}).values; prompts = t.prompt_id.values; N = len(t)
    splits = list(GroupKFold(5).split(t, y, prompts)); fold_of = np.zeros(N, int)
    for k, (_, te) in enumerate(splits): fold_of[te] = k
    fmt = lambda f: f'{np.mean(f):.4f} (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    folds = lambda pred: [bacc(y[te], pred[te]) for _, te in splits]
    glm_cols = [labels.index('glm-5.3'), labels.index('glm-5.3-flash')]

    head_json = json.load(open(f'{FEAT_DIR}/ll_model_716.json')); h_ref = head_json['entropy_ref']; F = {}
    for tag in ('flash', 'glm53'):
        f = pd.concat([pd.read_csv(f'{FEAT_DIR}/{d}/{tag}_features.csv', dtype={'id': str}) for d in ('v1_800', 'v2_1899')]).set_index('id')
        assert f.index.is_unique and set(f.index) == set(t.id); F[tag] = f.reindex(t.id).add_prefix(f'{tag}:')
    X = pd.concat([F['flash'], F['glm53']], axis=1)
    for col in head_json['diff_features']: X[f'd:{col}'] = X[f'flash:{col}'] - X[f'glm53:{col}']
    X = X[head_json['features']].to_numpy(np.float64); assert np.allclose(X.mean(0), head_json['mean'])
    LL = np.zeros((N, K))
    for tr, te in splits: LL[te] = member(X, y, tr, te, C_STAGE, K)

    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS]); assert Xm.shape[1] == N
    B = np.zeros((N, K))
    for k, (tr, te) in enumerate(splits):
        B[te] = np.tensordot(run_optimization(Xm[:, tr], y[tr], Xm[:, tr], y[tr], MEMBERS, 200, lambda s: None), Xm, axes=1)[te]
    base = folds(B.argmax(1)); print(f'seven-member blend: {fmt(base)}   [{time.time() - T:.0f} s]')

    def staged(S, sets):
        """labels after the stage, each test set on its own; also the rows kept and the temperatures."""
        pred = S.argmax(1).copy(); kept = np.zeros(N, bool); tps = []
        for rows in sets:
            p, sel, tp = stage(S[rows], LL[rows], glm_cols, COVER, W_STAGE, h_ref); pred[rows] = p; kept[rows[sel]] = True; tps.append(tp)
        return pred, kept, tps

    whole, kept0, _ = staged(B, [te for _, te in splits])
    print(f'blend + stage, each fold as one test set (src/glm_stage_cv.py): {fmt(folds(whole))}')

    # head and simulated test sets, as in src/postproc_probe.py
    D = pd.read_parquet(f'{OUT}/distractors.parquet'); M = len(D)
    Fk, Dk = [feats(n)[0] for n in FOLDS], []
    for n in FOLDS:
        d, ids = c.dfeats(n); assert np.array_equal(ids, D.id.values); Dk.append(d)
    Fh = np.zeros_like(Fk[0])
    for k in range(5): Fh[splits[k][1]] = Fk[k][splits[k][1]]
    texts = np.concatenate([t.text.values, D.text.values]); heads = {}
    for k, (tr, te) in enumerate(splits):
        Xtr = np.concatenate([centred(Fh, tr, prompts, 'pair', np.random.RandomState(100 * k + r)) for r in range(c.PAIRINGS)])
        heads[k] = c.fit_head(Xtr, np.tile(y[tr], c.PAIRINGS), HEAD_L2, K)
    print(f'heads fitted (weight {HEAD_A}, L2 {HEAD_L2})   [{time.time() - T:.0f} s]', flush=True)

    def head_scores(partner):
        out = np.zeros((N, K), np.float32)
        for k in range(5):
            rows = np.where((fold_of == k) & (partner >= 0))[0]
            if not len(rows): continue
            p = partner[rows]; Xp = np.where((p < N)[:, None], Fk[k][np.minimum(p, N - 1)], Dk[k][np.maximum(p - N, 0)])
            out[rows] = heads[k]((Fk[k][rows] - Xp) / 2)
        return out

    rec = lambda pred, l: recall_score(y, pred, average=None)[labels.index(l)]
    print(f'\n== 1. the stage with the head, on simulated test sets (stage: cover {COVER}, W {W_STAGE}, C {C_STAGE})')
    for name, (sizes_of, n_dpairs) in c.SCENARIOS.items():
        drows = np.concatenate([np.arange(2 * n_dpairs), np.arange(2 * n_dpairs, M, 2)]); n_sets = max(len(sizes_of(n)) for n in (17, 18))
        res, info = {}, {}
        for rep in range(c.REPS):
            rng = np.random.RandomState(7 + rep); slot = np.zeros(N, int)
            for p in np.unique(prompts):
                g = rng.permutation(np.where(prompts == p)[0]); sizes = sizes_of(len(g)); assert sum(sizes) == len(g)
                for s, n, o in zip(rng.permutation(n_sets)[:len(sizes)], sizes, np.cumsum([0] + sizes[:-1])): slot[g[o:o + n]] = s
            found = np.full(N, -1); sets = [np.where(slot == s)[0] for s in range(n_sets)]
            for tr_rows in sets:
                rows = np.concatenate([tr_rows, N + drows]); n = len(tr_rows)
                V = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2).fit_transform(texts[rows])
                pr = c.mutual_pairs((V @ V.T).toarray(), 0.0, 'tau')[:n]
                found[tr_rows] = np.where(pr >= 0, rows[np.maximum(pr, 0)], -1)
            S = B + HEAD_A * head_scores(found)
            p_b, k_b, t_b = staged(B, sets); p_h, k_h, t_h = staged(S, sets)
            for key, pred in (('blend', B.argmax(1)), ('blend + head', S.argmax(1)), ('blend + stage', p_b), ('blend + head + stage', p_h)):
                res.setdefault(key, []).append(folds(pred)); info.setdefault(key, []).append([rec(pred, l) for l in ('glm-5.3', 'glm-5.3-flash', 'claude-fable-5')])
            isglm = np.isin(y, glm_cols)
            info.setdefault('sets', []).append((np.mean([len(s) for s in sets]), (found >= 0).mean(), k_b[isglm].mean(), k_h[isglm].mean(), np.mean(t_b), np.mean(t_h),
                                                (p_b != p_h).mean(), (k_b != k_h).sum()))
        m = {k: np.mean(v, 0) for k, v in res.items()}; i = {k: np.mean(v, 0) for k, v in info.items()}
        print(f'\n-- {name}: {n_sets} test sets of about {i["sets"][0]:.0f} train.csv rows, {i["sets"][1]:.3f} of rows paired   [{time.time() - T:.0f} s]')
        for key in ('blend', 'blend + head', 'blend + stage', 'blend + head + stage'):
            print(f'    {key:<21} {fmt(m[key])}  {np.mean(m[key]) - np.mean(m["blend"]):+.4f}   recall glm-5.3 {i[key][0]:.2f}, glm-5.3-flash {i[key][1]:.2f}, claude-fable-5 {i[key][2]:.2f}')
        gh, gs = np.mean(m['blend + head']) - np.mean(m['blend']), np.mean(m['blend + stage']) - np.mean(m['blend'])
        print(f'    head alone {gh:+.4f} + stage alone {gs:+.4f} = {gh + gs:+.4f}; together {np.mean(m["blend + head + stage"]) - np.mean(m["blend"]):+.4f}')
        print(f'    share of the true GLM passages inside the kept 30%: {i["sets"][2]:.3f} without the head, {i["sets"][3]:.3f} with it; temperature {i["sets"][4]:.2f} / {i["sets"][5]:.2f}; '
              f'rows kept that differ {i["sets"][7]:.0f}; labels that differ between the two staged versions {i["sets"][6]:.3f}')

    print(f'\n== 2. what is left after the stage (blend + stage, each fold as one test set: {fmt(folds(whole))})')
    b0 = B.argmax(1); r0, r1 = recall_score(y, b0, average=None), recall_score(y, whole, average=None)
    fam = np.array([FAMILY(l) for l in labels]); cm = pd.crosstab(y, whole).reindex(index=range(K), columns=range(K), fill_value=0).values
    print('  class                    recall before -> after   errors   inside its lab   goes to')
    for j in np.argsort(r1):
        err = cm[j].copy(); err[j] = 0; n = err.sum(); top = np.argsort(-err)[:3]
        print(f'  {labels[j]:<24} {r0[j]:.2f} -> {r1[j]:.2f}   {n:>14}   {err[fam == fam[j]].sum() / max(n, 1):>12.0%}     ' + ', '.join(f'{labels[q]} {err[q]}' for q in top if err[q]))
    print(f'  errors in all: {(whole != y).sum()} of {N}; inside the true class\'s lab: {(fam[y] == fam[whole])[whole != y].mean():.0%}')
    print('  ceiling per block: balanced accuracy if every error inside the block were fixed (true and predicted class both in it)')
    blocks = {'Claude (5 classes)': [l for l in labels if l.startswith('claude')], 'Gemini (4)': [l for l in labels if l.startswith('gemini')], 'GPT (5)': [l for l in labels if l.startswith('gpt')],
              'Gemini Flash 3.6/3.7/3.8': ['gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'], 'GPT-5.6 luna/sol/terra': ['gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra'],
              'GLM (2)': ['glm-5.3', 'glm-5.3-flash'], 'claude-fable-5 + GLM (3)': ['claude-fable-5', 'glm-5.3', 'glm-5.3-flash'],
              'kimi-k3 against everything': None}
    ref = np.mean(folds(whole))
    for name, cls in blocks.items():
        fixed = whole.copy()
        if cls is None: m = (y == labels.index('kimi-k3')) | (whole == labels.index('kimi-k3'))
        else: idx = [labels.index(l) for l in cls]; m = np.isin(y, idx) & np.isin(whole, idx)
        fixed[m] = y[m]
        print(f'    {name:<28} {np.mean(folds(fixed)):.4f}  {np.mean(folds(fixed)) - ref:+.4f}   ({(m & (whole != y)).sum()} errors)')
    cross = (fam[y] != fam[whole]); pairs = pd.Series([f'{labels[a]} -> {labels[b]}' for a, b in zip(y[cross], whole[cross])]).value_counts().head(10)
    print(f'  errors that cross labs: {cross.sum()}; the ten most frequent (true -> predicted): ' + ', '.join(f'{k} {v}' for k, v in pairs.items()))
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
