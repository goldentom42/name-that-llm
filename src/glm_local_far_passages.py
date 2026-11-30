"""Where do the passages come from whose public GLM likelihood features are far below ours?

Finding of 2026-11-30 (logs/glm_local_full_glm53_groups.out): our full-length pass over train.csv, cut offline at 160
tokens, is close to the public train features (typical gap 0.1 sd of a feature) except on 51 passages for GLM-5.3 (17
for Flash, all among the 51) where the public run gives a much lower likelihood (lp_mean lower by 0.3 to 2.5); our
values are ordinary for the passage's class, the public ones are low. Same state precision (f32), same 8 passages per
decode, same tool and segments. What differed: (a) Kaggle's two T4 with the layers of a segment split over them
against one RTX 3090, (b) the passages sharing a decode (the public run scored 800 passages in another order),
(c) the cut at 160 tokens made inside the run against a full-length run cut afterwards.

Test: the 800 passages of the first public run scored here in the public order and cut at 160 inside the run
(NTL_CSV=data/ext/glm_local/pub800_texts.csv NTL_MAXTOK=160 NTL_OUT_NAME=pub800_cut160), so (b) and (c) are as in the
public run and only (a) is left. Three sets of features of the same passages at 160 tokens:
  public     data/ext/glm_prefix_features/v1_800 (Kaggle);
  redo       this run (public order, cut at 160 inside the run);
  full pass  data/ext/glm_local/train_full cut offline at 160 (train.csv order).
If "redo" gives the public's low values on the far passages, the cause is the batch or the cut (reproducible here);
if it gives the values of our full pass, the cause is Kaggle's GPU setup.
The .npz files come out of the sandbox: read without pickle, ids from the features CSV.

    python -I src/glm_local_far_passages.py glm53 > logs/glm_local_far_passages.out 2>&1
"""
import ast, os, sys
import numpy as np, pandas as pd

PUB, CAP, ROOT = 'data/ext/glm_prefix_features/v1_800', 160, 'data/ext/glm_local'


def main():
    tag = sys.argv[1]; os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tree = ast.parse(open('src/latest_predict_seven_center_glm2.py').read())
    files = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'STAGE_FILES')
    ns = {}; exec(files['features.py'], ns); one = ns['one']
    t = pd.read_csv('train.csv', dtype={'id': str}).set_index('id'); chars = t.text.astype(str).str.len()
    pub = pd.read_csv(f'{PUB}/{tag}_features.csv', dtype={'id': str}).set_index('id'); ids = pub.index.values

    def load(d):
        z = np.load(f'{ROOT}/{d}/{tag}_scores.npz', allow_pickle=False); sc, off = z['scores'], z['offsets']
        rid = pd.read_csv(f'{ROOT}/{d}/{tag}_features.csv', dtype={'id': str})['id'].values; assert len(rid) == len(off) - 1
        pos = {i: k for k, i in enumerate(rid)}
        per = {i: sc[off[pos[i]]:off[pos[i] + 1]][:CAP] for i in ids}; length = np.array([off[pos[i] + 1] - off[pos[i]] for i in ids])
        return pd.DataFrame([one(per[i], chars[i]) for i in ids], index=ids), per, rid, length

    redo, s_redo, order, _ = load('pub800_cut160'); full, s_full, _, n_full = load('train_full')
    assert (order == ids).all(), 'the redo is not in the public order'
    cols = [c for c in pub.columns if c not in ('n_tok', 'tok_per_char')]; sd = pub[cols].std(ddof=0)
    gap = lambda a, b: ((a[cols] - b[cols]) / sd).abs().mean(axis=1)
    g_fp, g_rp, g_rf = gap(full, pub), gap(redo, pub), gap(redo, full)
    n = np.array([len(s_full[i]) for i in ids]); assert (redo.n_tok.values == pub.n_tok.values).all() and (full.n_tok.values == pub.n_tok.values).all()
    far = (g_fp > 0.5).values
    print(f'{tag}: {len(ids)} passages of the first public run; token counts equal in the three sets; {int((n_full > CAP).sum())} passages are longer than {CAP} tokens')
    print(f'far passages (full pass more than 0.5 sd from the public features): {int(far.sum())}')
    print('\nmean |gap| per passage over the 22 features, in public standard deviations:')
    for name, g in (('full pass / public', g_fp), ('redo / public', g_rp), ('redo / full pass', g_rf)):
        print(f'  {name:<20s} all: median {g.median():.3f}, mean {g.mean():.3f}, above 0.5 sd: {int((g > .5).sum()):>3d}   the {int(far.sum())} far: median {g[far].median():.3f}, min {g[far].min():.3f}, max {g[far].max():.3f}   '
              f'the others: median {g[~far].median():.3f}, 99% {g[~far].quantile(.99):.3f}')
    d_rp, d_rf, d_fp = redo.lp_mean - pub.lp_mean, redo.lp_mean - full.lp_mean, full.lp_mean - pub.lp_mean
    print('\nlp_mean (mean log-prob per token) on the far passages:')
    print(f'  full pass - public: median {d_fp[far].median():+.3f}, range {d_fp[far].min():+.3f} to {d_fp[far].max():+.3f}')
    print(f'  redo - public:      median {d_rp[far].median():+.3f}, range {d_rp[far].min():+.3f} to {d_rp[far].max():+.3f}')
    print(f'  redo - full pass:   median {d_rf[far].median():+.3f}, range {d_rf[far].min():+.3f} to {d_rf[far].max():+.3f}')
    side = np.where(d_rp[far].abs() < d_rf[far].abs(), 'public', 'full pass')
    print(f'  the redo is nearer to the public value for {int((side == "public").sum())} of them, nearer to our full pass for {int((side == "full pass").sum())}')
    print(f'  passages where the redo is more than 0.5 sd from the public features: {int((g_rp > .5).sum())}, of which far ones: {int(((g_rp > .5).values & far).sum())}')
    print('\n  id            class                  tokens  place in the run  lp_mean public / redo / full pass   gap redo-public  redo-full (sd)')
    for i in pd.Series(g_fp[far]).sort_values(ascending=False).index:
        k = int(np.where(ids == i)[0][0])
        print(f'  {i}  {t.model[i]:<22s} {int(n_full[k]):>4d}   {k:>4d} (decode {k // 8:>3d})   {pub.lp_mean[i]:7.3f} / {redo.lp_mean[i]:7.3f} / {full.lp_mean[i]:7.3f}      {g_rp[i]:6.3f}       {g_rf[i]:6.3f}')

    # per token, redo against full pass: where the two local runs differ (the public run has no per-token scores)
    dl = {i: np.abs(s_redo[i][:, 0].astype(np.float64) - s_full[i][:, 0]) for i in ids}
    fits = n_full <= CAP
    for name, m in (('passages that fit in 160 tokens (same tokens seen in both local runs)', fits), ('passages longer than 160 tokens (the full pass saw the rest of them)', ~fits)):
        v = np.concatenate([dl[i] for i in ids[m]])
        print(f'\nper token, redo against full pass, {name}: {int(m.sum())} passages, {len(v):,d} tokens; log-prob exactly equal for {(v == 0).mean():.1%}, '
              f'|difference| median {np.median(v):.3f}, 99% {np.quantile(v, .99):.3f}, max {v.max():.2f}')
    dec = pd.Series(g_rf.values, index=np.arange(len(ids)) // 8).groupby(level=0).mean()
    print(f'\nper decode of 8 passages, mean gap redo / full pass: median {dec.median():.3f}, max {dec.max():.3f}; decodes holding a far passage: {sorted(set((np.where(far)[0] // 8).tolist()))}')


if __name__ == '__main__':
    main()
