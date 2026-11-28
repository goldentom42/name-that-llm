"""Two post-processing ideas read in a public notebook, tested on our seven-member blend with the pair-centred head.

1. Typographic rules (soft veto). When a passage contains a marker, the classes that never use it get log(penalty)
   added to their score (penalty 0.05 in the notebook; 1 = off, 0 = hard veto):
       ' — ' (spaced em dash)   only claude-opus-4-6, claude-opus-5, glm-5.3, glm-5.3-flash allowed
       '’'   (curly apostrophe) no claude-* and no glm-* class
       '—'   (em dash)          no gemini-* class
   The rules are the notebook's, read off train.csv; the open pool (never used to choose them) is printed as a check.
2. Two passages of the same prompt cannot have the same author (in train.csv a model answers a prompt once). For a
   row with a partner, the pair's labels are decided together:
       joint     the two labels that maximise score_i[a] + score_j[b] with a != b (no parameter): when both rows
                 have the same top class, the row with the smaller margin takes its second choice;
       notebook  the notebook's version: only when both rows have the same top class, their two probabilities of it
                 sum to more than 1 and one is below 0.70; that class is rescaled to sum to 1 in the pair, the rows
                 renormalised (24 rounds), and the result mixed with the original at `strength` (0.35 there).

Set-up = src/center_probe_cluster.py: same simulated test sets (train.csv prompts split into groups + pool
distractors), same head (Qwen3-8B features, fitted without the scored fold), head weight and L2 fixed at the Kaggle
script's values (0.75, 1e-4). Pairings: the true group-mate, and what the Kaggle script finds (TF-IDF mutual nearest
neighbours, no threshold). A found partner can be a distractor, for which we have no blend prediction: it is given
the scores of a random train.csv row (an unrelated passage with an unrelated author).
Base = seven-member blend, weights fitted without the scored fold. Balanced accuracy, GroupKFold(5) by prompt, mean
of the REPS splits. Nothing is fitted here except the head: the penalty and strength grids are shown whole.

    python src/postproc_probe.py
"""
import os, sys, time
import numpy as np, pandas as pd
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import center_probe_cluster as c
from blend_hill_climb import run_optimization
from center_probe import centred, feats
from center_probe_extract import FOLDS, OUT
from center_probe_retune import SETS

MEMBERS, HEAD_A, HEAD_L2 = SETS['seven'], 0.75, 1e-4
PENALTIES = [1.0, 0.5, 0.2, 0.05, 0.0]
ALLOWED_SPACED = {'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}
RULES = [(' — ', lambda l: l not in ALLOWED_SPACED), ('’', lambda l: l.startswith(('claude-', 'glm-'))), ('—', lambda l: l.startswith('gemini-'))]


def forbidden_mask(texts, labels):
    """rows x classes, True where a rule forbids the class for that passage."""
    F = np.zeros((len(texts), len(labels)), bool)
    for marker, bad in RULES:
        has = np.array([marker in s for s in texts]); F |= has[:, None] & np.array([bad(l) for l in labels])[None]
    return F


def joint(S, P):
    """S: own scores, P: partner's scores (rows x classes) -> own label when the pair must have two different labels."""
    a, b = S.argmax(1), P.argmax(1); i = np.arange(len(S)); out = a.copy()
    same = a == b
    S2 = S.copy(); S2[i, a] = -np.inf; P2 = P.copy(); P2[i, b] = -np.inf
    switch = same & ((S[i, a] - S2.max(1)) < (P[i, b] - P2.max(1)))  # own margin smaller than the partner's
    out[switch] = S2.argmax(1)[switch]
    return out


def notebook(S, P, strength):
    p, q = softmax(S, 1), softmax(P, 1); a = p.argmax(1); i = np.arange(len(S)); out = a.copy()
    act = (a == q.argmax(1)) & (p[i, a] + q[i, a] > 1) & (np.minimum(p[i, a], q[i, a]) < 0.70)
    for r in np.where(act)[0]:
        k = a[r]; adj = np.stack([p[r], q[r]])
        for _ in range(24):
            m = adj[:, k].sum()
            if m <= 1.000001: break
            adj[:, k] /= m; adj /= adj.sum(1, keepdims=True)
        out[r] = ((1 - strength) * p[r] + strength * adj[0]).argmax()
    return out


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); T = time.time()
    t = pd.read_csv('train.csv'); labels = sorted(t.model.unique()); y = t.model.map({l: i for i, l in enumerate(labels)}).values
    prompts = t.prompt_id.values; N = len(t); splits = list(GroupKFold(5).split(t, y, prompts))
    fold_of = np.zeros(N, int)
    for k, (_, te) in enumerate(splits): fold_of[te] = k
    fmt = lambda f: f'{np.mean(f):.4f} (' + ' '.join(f'{x:.3f}'[1:] for x in f) + ')'
    folds = lambda pred: [bacc(y[te], pred[te]) for _, te in splits]
    print(f'train.csv: {N} rows, most passages of one model for one prompt: {t.groupby(["prompt_id", "model"]).size().max()}')

    # the rules on data that was not used to write them
    pool = pd.read_parquet('data/open_pool/ntl_open_pool.parquet', columns=['text', 'model']); pool = pool[pool.model.isin(labels)]
    Fp = forbidden_mask(pool.text.values, labels); yp = pool.model.map({l: i for i, l in enumerate(labels)}).values
    Ft = forbidden_mask(t.text.values, labels)
    print(f'true class forbidden by a rule: train.csv {Ft[np.arange(N), y].sum()} of {N} rows; open pool {Fp[np.arange(len(pool)), yp].sum()} of {len(pool)} rows '
          f'({Fp[np.arange(len(pool)), yp].mean():.4f}); rows with at least one rule active: train.csv {Ft.any(1).mean():.3f}, pool {Fp.any(1).mean():.3f}')
    for (marker, bad), name in zip(RULES, ['spaced em dash', 'curly apostrophe', 'em dash']):
        has = np.array([marker in s for s in pool.text.values]); b = np.array([bad(l) for l in labels])[yp]
        print(f'  pool, {name}: in {has.mean():.3f} of passages; among passages of the classes it forbids: {has[b].mean():.4f}; worst class '
              + max(((has[yp == j].mean(), labels[j]) for j in range(len(labels)) if bad(labels[j])), key=lambda q: q[0])[1]
              + f' {max(has[yp == j].mean() for j in range(len(labels)) if bad(labels[j])):.4f}')
    del pool, Fp

    Xm = np.stack([np.log(np.clip(np.load(f), 1e-9, 1)) for f in MEMBERS]); assert Xm.shape[1] == N
    W = [run_optimization(Xm[:, tr], y[tr], Xm[:, te], y[te], MEMBERS, 200, lambda s: None) for tr, te in splits]
    B = np.zeros((N, len(labels)))
    for k, (_, te) in enumerate(splits): B[te] = np.tensordot(W[k], Xm, axes=1)[te]
    base = folds(B.argmax(1)); print(f'\nseven-member blend, no head: {fmt(base)}   [{time.time() - T:.0f} s]')

    print('\n== 1. typographic rules on the blend without the head (no pairs needed)')
    for pen in PENALTIES:
        S = B + np.where(Ft, np.log(max(pen, 1e-300)), 0.0); pr = S.argmax(1); ch = pr != B.argmax(1)
        print(f'  penalty {pen:<4g}: {fmt(folds(pr))}  {np.mean(folds(pr)) - np.mean(base):+.4f}   rows changed {ch.sum()}: '
              f'{(ch & (pr == y)).sum()} now right, {(ch & (B.argmax(1) == y)).sum()} now wrong')

    # head and simulated test sets, as in center_probe_cluster.main
    D = pd.read_parquet(f'{OUT}/distractors.parquet'); M = len(D)
    Fk, Dk = [feats(n)[0] for n in FOLDS], []
    for n in FOLDS:
        d, ids = c.dfeats(n); assert np.array_equal(ids, D.id.values); Dk.append(d)
    Fh = np.zeros_like(Fk[0])
    for k in range(5): Fh[splits[k][1]] = Fk[k][splits[k][1]]
    texts = np.concatenate([t.text.values, D.text.values])
    heads = {}
    for k, (tr, te) in enumerate(splits):
        Xtr = np.concatenate([centred(Fh, tr, prompts, 'pair', np.random.RandomState(100 * k + r)) for r in range(c.PAIRINGS)])
        heads[k] = c.fit_head(Xtr, np.tile(y[tr], c.PAIRINGS), HEAD_L2, len(labels))
    print(f'\nheads fitted (weight {HEAD_A}, L2 {HEAD_L2})   [{time.time() - T:.0f} s]', flush=True)

    def head_scores(partner):
        out = np.zeros((N, len(labels)), np.float32)
        for k in range(5):
            rows = np.where((fold_of == k) & (partner >= 0))[0]
            if not len(rows): continue
            p = partner[rows]; Xp = np.where((p < N)[:, None], Fk[k][np.minimum(p, N - 1)], Dk[k][np.maximum(p - N, 0)])
            out[rows] = heads[k]((Fk[k][rows] - Xp) / 2)
        return out

    surrogate = np.random.RandomState(3).randint(0, N, M)  # distractor -> the train.csv row whose scores stand in for it
    METHODS = ['head only', 'joint', 'notebook 0.35', 'notebook 1.0']
    print('\n== 2. same prompt, different authors (and with the rules on top, penalty 0.05)')
    for name, (sizes_of, n_dpairs) in c.SCENARIOS.items():
        drows = np.concatenate([np.arange(2 * n_dpairs), np.arange(2 * n_dpairs, M, 2)]); n_sets = max(len(sizes_of(n)) for n in (17, 18))
        res = {}; info = {}
        for rep in range(c.REPS):
            rng = np.random.RandomState(7 + rep); group = np.full(N, -1); slot = np.zeros(N, int); mate = np.full(N, -1); gid = 0
            for p in np.unique(prompts):
                g = rng.permutation(np.where(prompts == p)[0]); sizes = sizes_of(len(g)); assert sum(sizes) == len(g)
                for s, n, o in zip(rng.permutation(n_sets)[:len(sizes)], sizes, np.cumsum([0] + sizes[:-1])):
                    q = g[o:o + n]; group[q] = gid; slot[q] = s; gid += 1
                    if n > 1: mate[q] = np.roll(q, 1)
            found = np.full(N, -1)
            for s in range(n_sets):
                tr_rows = np.where(slot == s)[0]; rows = np.concatenate([tr_rows, N + drows]); n = len(tr_rows)
                V = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2).fit_transform(texts[rows])
                pr = c.mutual_pairs((V @ V.T).toarray(), 0.0, 'tau')[:n]
                found[tr_rows] = np.where(pr >= 0, rows[np.maximum(pr, 0)], -1)
            for pairing, partner in (('true mate', mate), ('TF-IDF pairs', found)):
                H = head_scores(partner)
                # a partner's own head term: its partner is this row when the pair is mutual; for a true mate in a group
                # of three or a distractor it is another row, so the partner's blend score is used with its own head term
                for rules in (False, True):
                    S = log_softmax(B + HEAD_A * H + (np.where(Ft, np.log(0.05), 0.0) if rules else 0.0), 1)
                    pidx = np.where(partner < N, partner, surrogate[np.maximum(partner - N, 0)]); has = partner >= 0
                    P = S[np.maximum(pidx, 0)]
                    for m in METHODS:
                        pred = S.argmax(1)
                        if m == 'joint': pred[has] = joint(S[has], P[has])
                        elif m.startswith('notebook'): pred[has] = notebook(S[has], P[has], float(m.split()[1]))
                        res.setdefault((pairing, rules, m), []).append(folds(pred))
                        ch = pred != S.argmax(1)
                        info.setdefault((pairing, rules, m), []).append((ch.sum(), (ch & (pred == y)).sum(), (ch & (S.argmax(1) == y)).sum()))
                same = has & (partner < N) & (y[np.clip(partner, 0, N - 1)] == y) & (group[np.clip(partner, 0, N - 1)] != group)
                info.setdefault((pairing, 'paired'), []).append((has.mean(), ((partner >= N)).mean(), same.sum()))
        print(f'\n-- {name}   [{time.time() - T:.0f} s]')
        for pairing in ('true mate', 'TF-IDF pairs'):
            h, d, s = np.mean(info[pairing, 'paired'], 0)
            print(f'  {pairing}: {h:.3f} of rows paired, {d:.3f} with a distractor')
            ref = np.mean(res[pairing, False, 'head only'])
            for rules in (False, True):
                for m in METHODS:
                    f = np.mean(res[pairing, rules, m], 0); n, good, bad = np.mean(info[pairing, rules, m], 0)
                    print(f'    {"rules + " if rules else "":<8}{m:<14} {fmt(f)}  {np.mean(f) - ref:+.4f}' + (f'   rows changed {n:.0f}: {good:.0f} now right, {bad:.0f} now wrong' if m != 'head only' else ''))
    print(f'done, {time.time() - T:.0f} s', flush=True)


if __name__ == '__main__':
    main()
