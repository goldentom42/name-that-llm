"""Nested-CV grid blend of OOF predictions in log-probability space (blend = sum of w * log(clip(p, 1e-9))).

For each fold k (GroupKFold(5) by prompt_id, the splits of every OOF file), the weights are the grid point with the best
balanced accuracy on the 4 other folds pooled; fold k is scored with them. Reported: the 5 nested fold scores, their
mean, the chosen weights per fold and their mean (what a submission would use). The first member's weight is fixed at
1 (argmax is scale-invariant), the others take 0, 0.5, ..., 3.

    python src/blend_nested_grid.py oof_mix_Qwen3-8B-Base-5fold_full.npy oof_mix_glm-4-9b-hf-L20-lr5e-5-5fold_full.npy oof_ngram_svm-C0.1.npy
"""
import itertools, sys
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba
from sklearn.model_selection import GroupKFold

GRID = np.arange(0, float(__import__("os").environ.get("GRID_MAX", 3)) + 0.01, 0.5)


def main(files):
    df = pd.read_csv('train.csv'); labels = sorted(df.model.unique())
    y = df.model.map({l: i for i, l in enumerate(labels)}).values
    fold = np.zeros(len(df), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(df, y, df.prompt_id)): fold[te] = k
    L = [np.log(np.clip(np.load(f), 1e-9, 1)) for f in files]
    assert all(l.shape == (len(df), len(labels)) for l in L), [l.shape for l in L]
    for f, l in zip(files, L):
        print(f'{f}: alone {ba(y, l.argmax(1)):.4f}  folds ' + ' '.join(f'{ba(y[fold == k], l[fold == k].argmax(1)):.4f}' for k in range(5)))
    combos = [(1.0,) + c for c in itertools.product(GRID, repeat=len(L) - 1)]
    pred = {c: sum(w * l for w, l in zip(c, L)).argmax(1) for c in combos}
    scores, chosen = [], []
    for k in range(5):
        tr, te = fold != k, fold == k
        best = max(combos, key=lambda c: ba(y[tr], pred[c][tr]))
        scores.append(ba(y[te], pred[best][te])); chosen.append(best)
        print(f'fold {k}: weights {":".join(f"{w:g}" for w in best)}  nested {scores[-1]:.4f}')
    print(f'nested mean {np.mean(scores):.4f} (std {np.std(scores):.4f}), folds ' + ' '.join(f'{s:.3f}' for s in scores))
    print('mean weights ' + ' / '.join(f'{w:.2f}' for w in np.mean(chosen, 0)))


if __name__ == '__main__':
    main(sys.argv[1:])
