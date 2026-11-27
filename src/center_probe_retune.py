"""Re-tuning of the pair-centred head's weight for the six- and seven-member blends.

The head's weight in the Kaggle scripts (a = 0.5, L2 1e-4) was chosen on the three-member blend (8B + GLM + SVM) by
src/center_probe_cluster.py and never revisited. This runs the same simulation (same head, same saved Qwen3-8B
features, same simulated test sets and pairings) on top of another blend: the base members are replaced, the pairing
is limited to what the Kaggle script does (TF-IDF mutual nearest neighbours, no threshold) plus the true partner and
the 0.02 margin variant, and the grid of head weights is finer. For each scenario it prints the nested result (a and
L2 chosen for fold k on the 4 other folds) and, not nested, the blend at every fixed a.

    python src/center_probe_retune.py seven   # or six, three
"""
import sys
import center_probe_cluster as c

SIX = ['oof_mix_Qwen3-8B-Base-ep2-nopool_full.npy', 'oof_mix_glm-4-9b-hf-L20-lr5e-5-5fold_full.npy', 'oof_ngram_svm-C0.1.npy',
       'oof_mix_Llama-3.1-8B-L24-x-nopool_full.npy', 'oof_mix_h2o-danube3-4b-base-x-nopool_full.npy', 'oof_mix_gemma-2-9b-L24-x-nopool_full.npy']
SETS = {'three': SIX[:3], 'six': SIX, 'seven': SIX + ['oof_mix_Mistral-7B-v0.3-L24-sfmix-nopool_full.npy']}

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'seven'
    c.MEMBERS = SETS[which]; c.A = [0, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5]; c.FIXED_TABLE = True
    c.CRIT = {'tfidf': {'tau': [0], 'margin': [0.02]}, 'feat16': {'tau': [], 'margin': []}}
    print(f'base blend: {which} members {c.MEMBERS}', flush=True)
    c.main()
