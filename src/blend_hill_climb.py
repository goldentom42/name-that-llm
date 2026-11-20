"""Nested-CV hill climbing of blend weights on OOF predictions (port of Olivier's Home Credit stacker_std.py).

Algorithm (as stacker_std.run_optimization), per fold of the stacker:
  - weights start equal (1/M), step starts at 1/M;
  - each iteration tries every member's weight +step and -step and keeps the best candidate on the stacker's training
    rows; it is accepted if it beats the current score by more than 1e-5, otherwise the step is divided by 10;
    after the 3rd rejection (steps 1/M, 1/(10M), 1/(100M) exhausted) or --max_iter iterations, the fold stops;
  - weights are returned divided by their sum.
Changes for this competition:
  - metric: balanced accuracy of argmax over the 18 classes (instead of AUC);
  - blend: S = sum_j w_j * log(clip(p_j, 1e-9)) per class (--space prob: sum_j w_j * p_j);
  - weights may be negative and are kept in [-1, 1] during the search (a candidate outside is skipped);
  - stacker folds: GroupKFold(5) by prompt_id, the same splits that produced the OOF files (StratifiedKFold would put
    rows of one prompt on both sides);
  - no multiprocessing: with a handful of members and 2,699 rows a candidate takes milliseconds.
Reported, as in stacker_std: train / validation score per fold, the stacked OOF score (all 5 validation folds
predicted with their own fold's weights), train and validation mean +/- std, and the weights; the submission uses the
mean of the 5 fold weights.

    python src/blend_hill_climb.py val_Qwen3-8B-Base-lora-full-ep2.npy oof_mix_glm-4-9b-hf-L20-lr5e-5-5fold_full.npy oof_ngram_svm-C0.1.npy
"""
import argparse, os, time
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold


def score(y, X, w):
    """X: (members, rows, classes); balanced accuracy of the argmax of the weighted sum."""
    return balanced_accuracy_score(y, np.tensordot(w, X, axes=1).argmax(1))


def best_candidate(y, X, w, step, lo=-1.0, hi=1.0):
    """stacker_std.get_best_candidate_multi_proc: every weight +/- step, best score on (X, y)."""
    best = None
    for i in range(len(w)):
        for sign in (1, -1):
            c = w.copy(); c[i] += sign * step
            if not lo - 1e-12 <= c[i] <= hi + 1e-12: continue
            s = score(y, X, c)
            if best is None or s > best[0]: best = (s, i, sign)
    return best


def run_optimization(trn_x, trn_y, val_x, val_y, names, max_iter, log):
    m = trn_x.shape[0]; weights = np.ones(m) / m; the_step = 1 / m
    bench = score(trn_y, trn_x, weights); reject, loop, start = 0, 0, time.time()
    log(f'  benchmark {bench:.6f}, step {the_step:.6f}')
    while True:
        res = best_candidate(trn_y, trn_x, weights, the_step)
        if res is not None:
            _, i, sign = res; cand = weights.copy(); cand[i] += sign * the_step
            trn_score = score(trn_y, trn_x, cand)
        if res is not None and trn_score - bench > 1e-5:
            bench, weights = trn_score, cand
            log(f'  [{loop + 1:3d}] TRN {trn_score:.6f} VAL {score(val_y, val_x, weights):.6f} '
                f'{time.time() - start:6.1f}s {sign:+d} {names[i]}')
        else:
            if reject >= 2: break
            the_step /= 10; reject += 1
            log(f'  step reduced to {the_step:.6f}')
        loop += 1
        if loop >= max_iter: break
    total = weights.sum()
    assert total > 0, f'weights sum to {total:.4f}: normalising by it would flip the blend'
    return weights / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--max_iter', type=int, default=200, help='iterations per fold, rejections included')
    ap.add_argument('--space', choices=['log', 'prob'], default='log')
    ap.add_argument('--quiet', action='store_true', help='only the per-fold and final lines')
    a = ap.parse_args()
    log = (lambda s: None) if a.quiet else (lambda s: print(s, flush=True))

    df = pd.read_csv('train.csv'); labels = sorted(df.model.unique()); n = len(labels)
    y = df.model.map({l: i for i, l in enumerate(labels)}).values
    P = [np.load(f) for f in a.files]
    assert all(p.shape == (len(df), n) for p in P), [p.shape for p in P]
    X = np.stack([np.log(np.clip(p, 1e-9, 1)) if a.space == 'log' else p for p in P])
    names = [os.path.basename(f).removesuffix('.npy') for f in a.files]
    for nm, x in zip(names, X): print(f'{nm:50s} alone {balanced_accuracy_score(y, x.argmax(1)):.4f}')

    all_w, trn_scores, val_scores = [], [], []
    stk_oof = np.zeros(len(df), int)
    for k, (trn, val) in enumerate(GroupKFold(5).split(df, y, df.prompt_id)):
        log(f'fold {k}')
        w = run_optimization(X[:, trn], y[trn], X[:, val], y[val], names, a.max_iter, log)
        all_w.append(w); stk_oof[val] = np.tensordot(w, X[:, val], axes=1).argmax(1)
        trn_scores.append(score(y[trn], X[:, trn], w)); val_scores.append(score(y[val], X[:, val], w))
        print(f'fold {k}: TRN {trn_scores[-1]:.4f} VAL {val_scores[-1]:.4f}  weights ' + ' '.join(f'{x:+.3f}' for x in w), flush=True)
    print(f'stack: TRN {np.mean(trn_scores):.4f} +/- {np.std(trn_scores):.4f}  VAL OOF {balanced_accuracy_score(y, stk_oof):.4f}'
          f'  VAL {np.mean(val_scores):.4f} +/- {np.std(val_scores):.4f}  folds ' + ' '.join(f'{s:.3f}' for s in val_scores))
    print('mean weights (submission): ' + ', '.join(f'{nm} {x:+.3f}' for nm, x in zip(names, np.mean(all_w, 0))))


if __name__ == '__main__':
    main()
