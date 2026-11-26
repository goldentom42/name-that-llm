"""Public passages found on 2026-11-25 that we did not have: data/ext/new_rows.parquet, for the pool stage
(train_qwen_lora.py --new <groups>). Inventory in do-it-next.md.

Groups, in priority order (a row of a later group that repeats an earlier one is dropped):
    claude_panel  tadeuhayashida/ntl-gen003-claude-panel: claude-opus-4-6 / 4-8 / 5 and claude-sonnet-5, generated with
                  a system prompt; all the opus-4-8 rows fail the author's audit_hard_pass flag (kept; column `audit`).
    panel         coltondowning/ntl-panel-completion: gemini-3.7-flash and qwen3.8-max, OpenRouter with the provider pinned.
    blocks1       ankiteshtiwari/ntl-blocks-v1: claude-sonnet-5 and gemini-3.6-flash, Kaggle proxy.
    pool_latest   rows of the open pool downloaded on 2026-11-25 (238,750 rows) that are in none of the above.
Kept: label among the 18, 36-275 words, text (lower-cased, punctuation and spaces collapsed) not in the open pool
Version 15 or 18, not in data/ext/extra_rows.parquet, not in train.csv; duplicates dropped. Rows whose word-view TF-IDF
cosine to a train.csv passage is >= 0.3 (the threshold of src/svm_extra_folds.py) are dropped: the pool stage never
sees train.csv prompts. match_weight: the latest open pool's own when the passage is in it, 1.0 otherwise.
CPU only, about 2 minutes.

    python src/build_new_rows.py
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '2'
import sys
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ngram_svm_folds import CACHE, VIEWS, load_data
from svm_extra_folds import NEAR, norm

OUT = 'data/ext/new_rows.parquet'
GROUPS = ['claude_panel', 'panel', 'blocks1', 'pool_latest']


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    t, pool, labels, y_t, y_p = load_data()
    latest = pd.read_parquet('data/open_pool_latest/ntl_open_pool.parquet', columns=['text', 'model', 'match_weight'])
    cp = pd.read_parquet('data/ext/ntl-gen003-claude-panel/ntl_gen003_claude_panel.parquet')
    src = [(cp, 'claude_panel'), (pd.read_csv('data/ext/ntl-panel-completion/ntl_panel_completion.csv'), 'panel'),
           (pd.read_csv('data/ext/ntl-blocks-v1/ntl_blocks.csv'), 'blocks1'), (latest, 'pool_latest')]
    e = pd.concat([pd.DataFrame(dict(text=d.text.values, model=d.model.values, group=g)) for d, g in src], ignore_index=True)
    e['key'] = norm(e.text); n0 = e.group.value_counts(); nw = e.text.astype(str).str.split().str.len()
    have = set(norm(pool.text)) | set(norm(t.text)) | set(norm(pd.read_parquet('data/ext/extra_rows.parquet', columns=['text']).text)) \
        | set(norm(pd.read_parquet('data/open_pool_v18/ntl_open_pool.parquet', columns=['text']).text))
    e = e[e.model.isin(labels) & nw.between(36, 275) & ~e.key.isin(have)].drop_duplicates('key').reset_index(drop=True)
    # Nearness to train.csv, with the SVM's word view (fitted on the pool; rows are L2-normalised: the dot product is the cosine).
    make, _ = VIEWS['word']; v = make().fit(list(pool.text)); ref = sp.load_npz(f'{CACHE}/word_train.npz')
    assert abs(v.transform(list(t.text)) - ref).max() < 1e-6, 'the refitted word vectoriser does not reproduce the cached train.csv matrix'
    Xe = v.transform(list(e.text)).tocsr(); near = np.concatenate([(Xe[s:s + 4000] @ ref.T).toarray().max(1) for s in range(0, len(e), 4000)])
    e['cos_train'] = near; drop = near >= NEAR
    print(f'rows with cosine >= {NEAR} to a train.csv passage, dropped: ' + ', '.join(f'{g} {drop[(e.group == g).values].sum()}' for g in GROUPS), flush=True)
    e = e[~drop].reset_index(drop=True)
    mw = latest.assign(key=norm(latest.text)).drop_duplicates('key').set_index('key').match_weight
    e['match_weight'] = e.key.map(mw).fillna(1.0).astype(np.float32); e['in_latest_pool'] = e.key.isin(set(mw.index))
    e['audit'] = e.key.map(cp.assign(key=norm(cp.text)).drop_duplicates('key').set_index('key').audit_hard_pass)
    e['prompt'] = ''; e = e.drop(columns='key')
    print('rows read / kept: ' + ', '.join(f'{g} {n0[g]} / {(e.group == g).sum()}' for g in GROUPS) + f'; total {len(e)}', flush=True)
    print(f'in the latest open pool: {e.in_latest_pool.sum()}; match_weight mean by group: {e.groupby("group").match_weight.mean().round(2).to_dict()}', flush=True)
    print(pd.crosstab(e.model, e.group).reindex(labels, fill_value=0)[GROUPS].to_string(), flush=True)
    assert not e.text.isin(set(pool.text)).any() and not e.text.isin(set(t.text)).any()
    e.to_parquet(OUT); print(f'-> {OUT}', flush=True)


if __name__ == '__main__':
    main()
