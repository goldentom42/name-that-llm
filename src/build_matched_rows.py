"""Public passages generated in the host's request format, for the last training stage (mixing on train.csv).

The host's request is known (Open Pool `source_protocol.csv`, "host_exact"): one user message, no system prompt:
    {prompt}\\n\\nWrite a single paragraph of about {N} words, with no title or headings.      N log-uniform in 40-250
Two public Kaggle datasets follow it for the labels the open pool is thinnest on:
  markbarney/ntl-matched-passages-five-models-1k   4,964 passages, about 1,000 each for gemini-3.7-flash (Vertex),
        glm-5.3 (reasoning low), glm-5.3-flash (temperature 0.3), kimi-k3 (reasoning high), qwen3.8-max; prompts
        from the open pool, none a train.csv prompt                           -> data/ext/matched_five/passages.csv
  c0nn1e/ntl-gemini-37-38-flash-matched-pairs      8,748 Vertex passages, gemini-3.7-flash and gemini-3.8-flash on
        the same prompts at the same length                                  -> data/ext/gemini_pairs/generations.csv
What is kept (about 6,000 rows):
  - the five-model set, minus the Gemini passages that contain an em dash (1 of the 300 Gemini 3.7/3.8 passages of
    train.csv has one, against 15% here: the host's passages were filtered, as the Gemini set's author notes);
  - 1,000 gemini-3.8-flash passages of the Gemini set's "clean pairs" (both passages format-valid, no em dash), so
    that the Gemini pair stays even, and as many gemini-3.7-flash passages of the same pairs as were dropped above.
Checks: one paragraph, no markdown, 30-320 words; no passage equal to, or sharing two or more word 8-grams with, a
train.csv passage; no passage already in the pool stage's data (open pool Version 15 + data/ext/extra_rows.parquet);
no duplicate. Printed: counts per label and source, and how close the prompts are to the train.csv prompts
according to the open pool (max_sim_train_prompt of the same prompt_canon).

Output: data/ext/matched_rows_v1.parquet (text, model, source, prompt_id), read by src/qwen_mix_folds.py --matched.

    python src/build_matched_rows.py
"""
import os, re
import numpy as np, pandas as pd

OUT, SEED, N_38 = 'data/ext/matched_rows_v1.parquet', 0, 1000


def grams(text, n=8):
    w = re.findall(r"\w+", text.lower()); return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    t = pd.read_csv('train.csv'); labels = sorted(t.model.unique())
    five = pd.read_csv('data/ext/matched_five/passages.csv')[['prompt_id', 'model', 'text']].assign(source='five_models_1k')
    g = pd.read_csv('data/ext/gemini_pairs/generations.csv'); assert set(g.model) == {'gemini-3.7-flash', 'gemini-3.8-flash'}
    print(f'five-model set {len(five)} rows {five.model.value_counts().to_dict()}; Gemini set {len(g)} rows, clean pairs {int(g.clean_pair.sum())} rows')

    gem = five.model.str.startswith('gemini') & five.text.str.contains('—')
    print(f'five-model set: {int(gem.sum())} Gemini passages with an em dash dropped'); five = five[~gem]
    rng = np.random.RandomState(SEED); clean = g[g.clean_pair]
    prompts = rng.permutation(sorted(clean.prompt_id.unique()))[:N_38]
    g38 = clean[clean.prompt_id.isin(prompts) & (clean.model == 'gemini-3.8-flash')]
    g37 = clean[clean.prompt_id.isin(prompts[:int(gem.sum())]) & (clean.model == 'gemini-3.7-flash')]  # same prompts as part of the 3.8 rows
    pairs = pd.concat([g38, g37])[['prompt_id', 'model', 'text']].assign(source='gemini_pairs')
    m = pd.concat([five, pairs], ignore_index=True); m['text'] = m.text.astype(str).str.strip()
    assert m.model.isin(labels).all()

    n0 = len(m); words = m.text.str.split().str.len()
    bad = m.text.str.contains('\n') | m.text.str.contains(r'\*\*|^#|^[-*] ', regex=True) | (words < 30) | (words > 320)
    print(f'format check: {int(bad.sum())} rows dropped (line break, markdown, or outside 30-320 words)'); m = m[~bad]
    dup = m.text.duplicated(); print(f'duplicates: {int(dup.sum())} dropped'); m = m[~dup]
    same = m.text.isin(set(t.text)); print(f'equal to a train.csv passage: {int(same.sum())} dropped'); m = m[~same]
    tg = {}
    for x in t.text:
        for q in grams(x): tg[q] = tg.get(q, 0) + 1
    share = np.array([sum(q in tg for q in grams(x)) for x in m.text])
    print(f'sharing two or more word 8-grams with a train.csv passage: {int((share >= 2).sum())} dropped (one 8-gram: {int((share == 1).sum())} kept)'); m = m[share < 2]
    seen = set(pd.read_parquet('data/open_pool/ntl_open_pool.parquet', columns=['text']).text)
    if os.path.exists('data/ext/extra_rows.parquet'): seen |= set(pd.read_parquet('data/ext/extra_rows.parquet', columns=['text']).text)
    old = m.text.isin(seen); print(f'already in the pool stage\'s data: {int(old.sum())} dropped'); m = m[~old]

    pool = pd.read_parquet('data/open_pool/ntl_open_pool.parquet', columns=['prompt_canon', 'max_sim_train_prompt', 'max_cos_train'])
    sim = pool.groupby('prompt_canon')[['max_sim_train_prompt', 'max_cos_train']].max()
    s = m.prompt_id.map(sim.max_sim_train_prompt)
    print(f'prompts: {m.prompt_id.nunique()} distinct, {s.notna().mean():.3f} of rows have their prompt in our open pool copy; '
          f'similarity to the closest train.csv prompt there: median {s.median():.3f}, 99% {s.quantile(0.99):.3f}, max {s.max():.3f}')
    m = m.reset_index(drop=True)[['text', 'model', 'source', 'prompt_id']]; m.to_parquet(OUT, index=False)
    w = m.text.str.split().str.len()
    print(f'\n{OUT}: {len(m)} rows (from {n0}), words median {w.median():.0f} (train.csv {t.text.str.split().str.len().median():.0f})')
    print(pd.crosstab(m.model, m.source, margins=True).to_string())
    print('em dash share per label, here / train.csv: ' + ', '.join(
        f'{l} {m[m.model == l].text.str.contains("—").mean():.2f} / {t[t.model == l].text.str.contains("—").mean():.2f}' for l in sorted(m.model.unique())))


if __name__ == '__main__':
    main()
