"""Check of a local GLM scoring run (scripts/run_glm_local_scores.sh) against the public train features.

The run scores the train.csv passages at full length and keeps the per-token scores. Here, for each model:
  1. the 24 summaries are recomputed from the per-token scores of the whole passage and compared with the run's own
     <tag>_features.csv (shows that the .npz is read the right way);
  2. the scores are cut to the first 160 tokens, the cut of the public features (data/ext/glm_prefix_features, what
     the stage's head is fitted on), the 24 summaries are recomputed and compared with the public ones, passage by
     passage: number of tokens (must be equal: same tokenizer, same prefix), then for each feature the correlation
     and the gap in units of the public feature's standard deviation. The numbers are not expected to be equal.
     Measured on 16 passages on 2026-11-30 (logs/glm_local_diag.out): this machine against the public features, mean
     |gap| 0.09 sd whatever the local settings; two local runs with 8 or 4 passages per decode, 0.01 sd; and for a
     passage longer than 160 tokens the scores of its first 160 tokens change when the rest is there (0.1 sd on its
     features), so a window rebuilt here from a full-length pass is not what a pass cut at that length gives.
     Verdict: "as expected" when every passage has the same token count and the mean |gap| is at most 0.15 sd;
  3. lengths (how many passages go beyond 160 tokens, the longest) and the time per segment and per token row,
     against Kaggle's cost per row (the COST of src/latest_predict_seven_center_glm2.py).
The summaries are computed with the stage's own features.py (taken from STAGE_FILES of that script).
The .npz comes out of the sandbox: it is read without pickle, and the ids are taken from the features CSV (the ids
array of the .npz is a pickled object array, which is never loaded).

    python -I src/glm_local_check.py data/ext/glm_local/train_full
"""
import ast, json, os, sys
import numpy as np, pandas as pd

PUB, CAP, MAXTOK = 'data/ext/glm_prefix_features', 160, 512


def main():
    out = os.path.abspath(sys.argv[1]); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tree = ast.parse(open('src/latest_predict_seven_center_glm2.py').read())
    val = lambda name: next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == name)
    ns = {}; exec(val('STAGE_FILES')['features.py'], ns); one = ns['one']
    cost = next({k.arg: ast.literal_eval(k.value) for k in n.value.keywords} for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'COST')
    chars = pd.read_csv('train.csv').set_index('id').text.astype(str).str.len()
    verdicts = []
    for tag in ('flash', 'glm53'):
        p = os.path.join(out, f'{tag}_scores.npz')
        if not os.path.exists(p): print(f'\n== {tag}: no {p}'); continue
        z = np.load(p, allow_pickle=False); sc, off = z['scores'], z['offsets']
        own = pd.read_csv(os.path.join(out, f'{tag}_features.csv')); ids = own['id'].astype(str).values; own = own.set_index('id')
        assert len(ids) == len(off) - 1 and sc.shape == (off[-1], 4), (len(ids), off.shape, sc.shape)
        n = np.diff(off)
        print(f'\n== {tag}: {len(ids)} passages, {int(n.sum()):,d} scored tokens; tokens per passage: median {int(np.median(n))}, '
              f'max {int(n.max())}; beyond {CAP} tokens: {int((n > CAP).sum())} ({(n > CAP).mean():.1%})'
              + (f'; AT THE {MAXTOK} LIMIT: {int((n >= MAXTOK).sum())}' if (n >= MAXTOK).any() else ''))

        full = pd.DataFrame([one(sc[off[i]:off[i + 1]], chars[ids[i]]) for i in range(len(ids))], index=ids)
        gap = (full - own[full.columns]).abs().max().max()
        print(f'whole passage, summaries recomputed from the per-token scores against the run\'s own CSV: largest gap {gap:.2e}')

        pub = pd.concat([pd.read_csv(f'{PUB}/{d}/{tag}_features.csv') for d in ('v1_800', 'v2_1899')]).set_index('id')
        pub = pub.loc[ids, full.columns]
        cut = pd.DataFrame([one(sc[off[i]:off[i] + min(n[i], CAP)], chars[ids[i]]) for i in range(len(ids))], index=ids)
        same_n = (cut.n_tok.values == pub.n_tok.values)
        print(f'first {CAP} tokens against the public features: token count equal for {int(same_n.sum())} of {len(ids)} passages'
              + ('' if same_n.all() else f'; first differences (ours, public): {list(zip(cut.n_tok[~same_n][:5], pub.n_tok[~same_n][:5]))}'))
        rows = []
        for c in full.columns:
            if c in ('n_tok', 'tok_per_char'): continue
            a, b = cut[c].values, pub[c].values; sd = b.std() or 1.0
            rows.append((c, np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan, np.median(np.abs(a - b)) / sd, np.abs(a - b).max() / sd))
        r = pd.DataFrame(rows, columns=['feature', 'corr', 'median_gap_sd', 'max_gap_sd']).set_index('feature')
        print(r.round(5).to_string())
        mean_gap = float(np.mean([np.abs(cut[c].values - pub[c].values).mean() / (pub[c].values.std() or 1.0) for c in r.index]))
        ok = bool(same_n.all() and mean_gap <= 0.15)
        verdicts.append((tag, ok))
        print(f'{tag}: smallest correlation {r["corr"].min():.5f} ({r["corr"].idxmin()}), largest median gap {r.median_gap_sd.max():.4f} sd '
              f'({r.median_gap_sd.idxmax()}), largest gap on one passage {r.max_gap_sd.max():.3f} sd, mean |gap| {mean_gap:.4f} sd -> '
              + ('as expected for this machine (about 0.09 sd)' if ok else 'FARTHER from the public features than expected: look before using'))

        tp = os.path.join(out, f'{tag}_timing.json')
        if os.path.exists(tp):
            t = json.load(open(tp)); seg = [s for c in t['chunks'] for s in c['seg_seconds']]
            print(f'time: {t["total_s"] / 60:.1f} min for {t["n_rows"]:,d} token rows, {len(t["chunks"])} chunk(s), seq-batch {t.get("seq_batch_reduced_to", t["seq_batch"])}, '
                  f'state {t["state_dtype"]}; per segment {min(seg):.0f} to {max(seg):.0f} s (median {np.median(seg):.0f}); '
                  f'{t["total_s"] / t["n_rows"]:.5f} s per row all included, against {cost["row_s_" + tag]:.5f} s per row + {cost["fixed_s_" + tag]:.0f} s on Kaggle')
    print('\nRESULT: ' + (', '.join(f'{t} {"as expected" if ok else "FARTHER THAN EXPECTED"}' for t, ok in verdicts) or 'nothing to check'))


if __name__ == '__main__':
    main()
