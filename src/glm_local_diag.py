"""Compare the per-token scores of several local GLM scoring runs of the same passages (scripts/run_glm_local_scores.sh).

Question: the 160-token features of a local run are close to the public train features but not equal (typical gap
0.08 to 0.10 standard deviation of a feature per passage, smoke run of 2026-11-30). Is that the batching (which
passages share a decode, how long the decode is) or the GPU (an RTX 3090 here, two T4 on Kaggle)? If two local runs
that differ only in batching are as far from each other as a local run is from the public features, batching is
enough to explain the gap.

For each pair of runs, on the tokens both scored (the first min(n_a, n_b) tokens of each passage):
  - per token: share of tokens with exactly the same log-prob, median and 99th percentile of |difference in log-prob|,
    share of tokens whose rank differs;
  - per passage, on the first 160 tokens, the stage's 22 likelihood summaries (features.py from STAGE_FILES of
    src/latest_predict_seven_center_glm2.py): mean |gap| in units of the public feature's standard deviation, the
    same unit as src/glm_local_check.py.
Then each run against the public features, in that unit.
The .npz files come out of the sandbox: read without pickle, ids from the features CSV.

    python -I src/glm_local_diag.py flash data/ext/glm_local/smoke data/ext/glm_local/smoke_cut160 data/ext/glm_local/smoke_seqbatch4
"""
import ast, itertools, os, sys
import numpy as np, pandas as pd

PUB, CAP = 'data/ext/glm_prefix_features', 160


def load(d, tag):
    z = np.load(os.path.join(d, f'{tag}_scores.npz'), allow_pickle=False); sc, off = z['scores'], z['offsets']
    ids = pd.read_csv(os.path.join(d, f'{tag}_features.csv'))['id'].astype(str).values
    assert len(ids) == len(off) - 1
    return {i: sc[off[k]:off[k + 1]] for k, i in enumerate(ids)}, {i: z['tokens'][off[k]:off[k + 1]] for k, i in enumerate(ids)}


def main():
    tag, dirs = sys.argv[1], [os.path.abspath(d) for d in sys.argv[2:]]
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tree = ast.parse(open('src/latest_predict_seven_center_glm2.py').read())
    files = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'STAGE_FILES')
    ns = {}; exec(files['features.py'], ns); one = ns['one']
    chars = pd.read_csv('train.csv').set_index('id').text.astype(str).str.len()
    pub = pd.concat([pd.read_csv(f'{PUB}/{d}/{tag}_features.csv') for d in ('v1_800', 'v2_1899')]).set_index('id')
    cols = [c for c in pub.columns if c not in ('n_tok', 'tok_per_char')]; sd = pub[cols].std()
    runs = {os.path.basename(d): load(d, tag) for d in dirs}
    ids = sorted(set.intersection(*[set(r[0]) for r in runs.values()]))
    print(f'{tag}: {len(runs)} runs, {len(ids)} passages in common')
    for name, (sc, _) in runs.items():
        n = np.array([len(sc[i]) for i in ids]); print(f'  {name}: tokens per passage median {int(np.median(n))}, max {int(n.max())}, total {int(n.sum()):,d}')
    feats = {name: pd.DataFrame([one(sc[i][:CAP], chars[i]) for i in ids], index=ids)[cols] for name, (sc, _) in runs.items()}

    print('\nPairs of local runs:')
    for a, b in itertools.combinations(runs, 2):
        (sa, ta), (sb, tb) = runs[a], runs[b]
        d_lp, d_rank, same_tok = [], [], True
        for i in ids:
            m = min(len(sa[i]), len(sb[i])); same_tok &= bool((ta[i][:m] == tb[i][:m]).all())
            d_lp.append(np.abs(sa[i][:m, 0].astype(np.float64) - sb[i][:m, 0])); d_rank.append(sa[i][:m, 3] != sb[i][:m, 3])
        d_lp, d_rank = np.concatenate(d_lp), np.concatenate(d_rank)
        g = ((feats[a] - feats[b]) / sd).abs()
        print(f'  {a} / {b}: {len(d_lp):,d} tokens in common, same token ids: {same_tok}; log-prob exactly equal for {(d_lp == 0).mean():.1%}, '
              f'|difference| median {np.median(d_lp):.2e}, 99% {np.quantile(d_lp, 0.99):.2e}, max {d_lp.max():.2e}; rank differs for {d_rank.mean():.2%} of tokens; '
              f'features at {CAP} tokens: mean |gap| {g.values.mean():.4f} sd, largest {g.values.max():.3f} sd')

    print('\nEach local run against the public features (first 160 tokens):')
    for name in runs:
        g = ((feats[name] - pub.loc[ids, cols]) / sd).abs()
        print(f'  {name}: mean |gap| {g.values.mean():.4f} sd, largest {g.values.max():.3f} sd; per feature, the largest mean gaps: '
              + ', '.join(f'{c} {v:.3f}' for c, v in g.mean().sort_values(ascending=False).head(4).items()))


if __name__ == '__main__':
    main()
