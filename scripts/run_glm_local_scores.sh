#!/usr/bin/env bash
# Score the train.csv passages under GLM-5.3-Flash and GLM-5.3 on this machine, at full length, keeping the
# per-token scores (item 1 of the local GLM work, do-it-next.md "Scoring with the GLM models on this machine").
#
# Why: the public train features (data/ext/glm_prefix_features, the ones the stage's head is fitted on) are 24
# summaries per model of the first 160 tokens, and 38% of the train passages are longer. With the per-token scores
# (log-prob, entropy, E[logp^2], rank of every token) of the whole passage, any window length can be rebuilt offline
# (a causal model: the scores of the first L tokens do not depend on what follows), new features can be tried, and the
# 160-token features can be compared with the public ones to check that our copies of the segments and of the tool
# give the same numbers.
#
# What runs: the pipeline of the Kaggle stage, unchanged. segio.py, features.py and run_pipeline.py are written out
# from STAGE_FILES of src/latest_predict_seven_center_glm2.py, the prefix and the user turn are read from its
# ll_model.json, so the only differences with Kaggle are --max-text-tokens 512 (no train passage is that long;
# Kaggle: 160), all the passages instead of a selection, --threads 2 (Kaggle: 4), --state-dtype f32 given outright
# (Kaggle: auto, which is f32 when the state fits on the disk, as here) and one RTX 3090 instead of two T4.
# ntl-segrun is another competitor's binary: it only ever runs through scripts/sandbox_run.sh (no network, no home
# directory, no repo; see that script and scripts/sandbox_check.sh). Inside it sees: the tool, the three pipeline
# files, a CSV with the id and text columns of train.csv (no labels), the segment files, one output folder and one
# work folder.
# The tool was built on Kaggle and asks for glibc 2.38; this machine has 2.35 (first smoke run, 2026-11-30: refused by
# the loader). So the sandbox runs on another system's file tree, data/ext/glm_local/rootfs-noble: the Ubuntu 24.04.5
# base tree of Canonical (glibc 2.39; ubuntu-base-24.04.5-base-amd64.tar.gz from
# cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/, signature of SHA256SUMS checked with gpgv and the keyring
# of this machine, then the checksum), unpacked without sudo with tar --no-same-owner --exclude='./dev/*'. This
# machine's own glibc is not touched; the NVIDIA driver libraries of this machine are mounted in (sandbox_run.sh).
#
# Modes:
#   prep    steps 1 and 2 only (pipeline files, input CSV, segments checked, tool copied and hashed): nothing is run.
#   smoke   the first 16 passages, to data/ext/glm_local/smoke/: a few minutes per model, mostly reading the
#           segments. Shows that CUDA works inside the sandbox, the time per segment, and the comparison with the
#           public features on 16 passages.
#   full    the 2,699 passages, to data/ext/glm_local/train_full/.
# Models: flash, glm53 or both (default both, Flash first as on Kaggle). glm53 needs the 19 segments of parts A and B
# in upload/; flash needs only the 6 Flash segments.
#
# Size of the full run: 2,699 passages, about 479,000 token rows (30 prefix rows each + about 398,000 text tokens,
# against 328,000 at 160 tokens). State between segments, f32: Flash 16,384 values per row = about 29 GiB, GLM-5.3
# 6,144 = about 11 GiB, in data/ext/glm_local/work/ (removed at the end); rewritten once per segment, so about
# 385 GiB written to the disk in all. Time: on Kaggle's T4s the two models cost 0.0113 + 0.0199 s per row, i.e.
# 4.1 h for these rows without the loading; expected here 1.5 to 2.5 h, to be read off the first segments.
#
# For diagnostics, three environment variables change one setting each: NTL_MAXTOK (default 512), NTL_SEQ_BATCH
# (passages per decode, default 8, as on Kaggle) and NTL_OUT_NAME (output folder under data/ext/glm_local/).
# src/glm_local_diag.py compares the per-token scores of several such runs.
# NTL_CSV: another input CSV (columns id, text) in place of the 2,699 passages of train.csv, scored in its row order
# (mode full). Used to redo a public run's passages in its order: the passages of one decode are 8 consecutive rows.
# NTL_BUDGET_S: the pipeline's own hard time limit per model, in seconds (default 0 = none). After each segment it
# projects the time of the rest; if the model cannot finish within the limit it stops with exit code 3 and writes no
# scores, and this script stops there.
#
# Outputs, per model <tag> in the output folder: <tag>_scores.npz (ids, scores [rows, 4], offsets, n_prefix, tokens),
# <tag>_features.csv (the 24 summaries, here over the whole passage), <tag>_timing.json, <tag>_run.log (the tool's
# own output). At the end src/glm_local_check.py compares the 160-token features with the public ones.
# Safe to rerun: a model whose _scores.npz is already there is skipped.
#
#   nohup setsid scripts/run_glm_local_scores.sh smoke flash > logs/glm_local_smoke.out 2>&1 < /dev/null &
#   nohup setsid scripts/run_glm_local_scores.sh full        > logs/glm_local_full.out  2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-}; WHICH=${2:-both}
case "$MODE" in
  prep)  LIMIT=0 ;;
  smoke) LIMIT=16 ;;
  full)  LIMIT=-1 ;;
  *) echo "usage: $0 prep|smoke|full [flash|glm53|both]"; exit 2 ;;
esac
case "$WHICH" in flash) TAGS="flash" ;; glm53) TAGS="glm53" ;; both) TAGS="flash glm53" ;; *) echo "models: flash, glm53 or both"; exit 2 ;; esac
PY=.venv/bin/python
ROOT=data/ext/glm_local; PIPE=$ROOT/pipeline; TOOL=$ROOT/tool; WORK=$ROOT/work; SYSROOT=$ROOT/rootfs-noble
OUT=$ROOT/${NTL_OUT_NAME:-$([ $MODE = full ] && echo train_full || echo smoke)}
MAXTOK=${NTL_MAXTOK:-512}; SEQB=${NTL_SEQ_BATCH:-8}; BUDGET=${NTL_BUDGET_S:-0}; THREADS=2
CSV=${NTL_CSV:-$ROOT/train_texts.csv}
say() { echo "[$(date '+%F %T')] $*"; }

command -v bwrap > /dev/null || { echo "bubblewrap (bwrap) is not installed"; exit 1; }
[ -e $SYSROOT/usr/lib/x86_64-linux-gnu/libc.so.6 ] || { echo "missing $SYSROOT: the Ubuntu 24.04 base tree (see the header)"; exit 1; }
mkdir -p $PIPE $TOOL/lib $WORK $OUT

# 1. Pipeline files, prefix and input CSV from our own script and train.csv; local segments checked against its list.
$PY -I - "$PIPE" "$ROOT" "$TAGS" <<'E'
import ast, json, os, sys
import pandas as pd
pipe, root, tags = sys.argv[1], sys.argv[2], sys.argv[3].split()
tree = ast.parse(open('src/latest_predict_seven_center_glm2.py').read())
val = lambda name: next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == name)
files, seg = val('STAGE_FILES'), val('SEGMENTS')
for f in ('segio.py', 'features.py', 'run_pipeline.py'): open(os.path.join(pipe, f), 'w').write(files[f])
m = json.loads(files['ll_model.json'])
assert '{user}' in m['prefix'] and '{n_words}' in m['user_template'] and m['max_text_tokens'] == 160
open(os.path.join(pipe, 'prefix.txt'), 'w').write(m['prefix']); open(os.path.join(pipe, 'user_template.txt'), 'w').write(m['user_template'])
t = pd.read_csv('train.csv'); assert t.id.is_unique and len(t) == m['train_rows']
t[['id', 'text']].to_csv(os.path.join(root, 'train_texts.csv'), index=False)
print(f'pipeline files in {pipe}; prefix {m["prefix"]!r}; user turn {m["user_template"]!r}; {len(t)} passages in {root}/train_texts.csv')
dirs = {'flash': ['upload/ntl-glm53-flash-iq3xxs-segs'], 'glm53': ['upload/ntl-glm53-iq3xxs-segs-a', 'upload/ntl-glm53-iq3xxs-segs-b']}
ok = True
for tag in tags:
    want = {n: s for n, s in seg.items() if n.startswith(tag + '_')}; found = []
    for n, s in sorted(want.items()):
        p = next((os.path.join(d, n) for d in dirs[tag] if os.path.isfile(os.path.join(d, n))), None)
        if p is None: print(f'  MISSING {n}'); ok = False
        elif os.path.getsize(p) != s: print(f'  WRONG SIZE {p}: {os.path.getsize(p)} instead of {s}'); ok = False
        else: found.append(p)
    print(f'{tag}: {len(found)} of {len(want)} segments on disk with the exact sizes of our list, {sum(os.path.getsize(p) for p in found) / 1e9:.1f} GB')
    open(os.path.join(pipe, f'segments_{tag}.txt'), 'w').write('\n'.join(found) + '\n')
sys.exit(0 if ok else 1)
E
PREFIX=$(cat $PIPE/prefix.txt); USER_T=$(cat $PIPE/user_template.txt)

# 2. The tool: our copy of the binary (upload/ntl-segrun-bin, the files of our private dataset) with the execute bit,
#    checked against the sha256 the Kaggle script pins. Copied and hashed, never run outside the sandbox.
SHA=$($PY -I -c "import ast; t = ast.parse(open('src/latest_predict_seven_center_glm2.py').read()); print(next(n.value.args[1].value for n in t.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'SEGRUN_SHA'))")
cp -u upload/ntl-segrun-bin/ntl-bin/ntl-segrun $TOOL/ntl-segrun; cp -u upload/ntl-segrun-bin/ntl-bin/lib/*.so.13 $TOOL/lib/; chmod 755 $TOOL/ntl-segrun
[ "$(sha256sum $TOOL/ntl-segrun | cut -d' ' -f1)" = "$SHA" ] || { echo "ntl-segrun: sha256 is not $SHA"; exit 1; }
say "tool: sha256 as pinned by the Kaggle script; libraries: $(ls $TOOL/lib | tr '\n' ' ')"

[ $MODE = prep ] && { say "prep only: nothing was run"; exit 0; }
[ -s "$CSV" ] || { echo "no input CSV $CSV"; exit 1; }

say "mode $MODE, models: $TAGS, input $CSV, output $OUT, at most $MAXTOK text tokens, $SEQB passages per decode, time budget per model ${BUDGET} s (0 = none); free disk $(df -h . | tail -1 | awk '{print $4}'); GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
$PY src/sensor_log.py logs/sensors_glm_local_$MODE.csv 5 &
SENSORS=$!
trap 'kill $SENSORS 2>/dev/null || true' EXIT

# 3. One model at a time, inside the sandbox.
for tag in $TAGS; do
  if [ -s $OUT/${tag}_scores.npz ]; then say "$tag: $OUT/${tag}_scores.npz is already there, skipped"; continue; fi
  BINDS=(); while read -r f; do [ -n "$f" ] && BINDS+=(--ro "$f" "/segs/$tag/$(basename "$f")"); done < $PIPE/segments_$tag.txt
  rm -rf "$WORK/$tag"; mkdir -p "$WORK/$tag"
  say "$tag: start ($(( ${#BINDS[@]} / 3 )) segments)"
  scripts/sandbox_run.sh --sysroot $SYSROOT --gpu --ro $TOOL /tool --ro $PIPE /pipe --ro $CSV /in/train_texts.csv \
    "${BINDS[@]}" --rw $OUT /out --rw "$WORK/$tag" /work \
    --ld /tool/lib --env OMP_NUM_THREADS $THREADS --env CUDA_VISIBLE_DEVICES 0 \
    -- python3 /pipe/run_pipeline.py --bin /tool --segs "/segs/$tag/*.gguf" --csv /in/train_texts.csv --out /out --tag $tag \
       --work /work --prefix "$PREFIX" --user-template "$USER_T" --max-text-tokens $MAXTOK --seq-batch $SEQB --state-dtype f32 \
       --threads $THREADS --limit $LIMIT --prefetch --budget-s $BUDGET
  [ -s $OUT/${tag}_scores.npz ] || { say "$tag: no $OUT/${tag}_scores.npz"; exit 1; }
  rm -rf "$WORK/$tag"
  say "$tag: done"
done

# 4. The 160-token features rebuilt from the per-token scores against the public ones, and the timing.
$PY -I src/glm_local_check.py $OUT
say "finished; free disk $(df -h . | tail -1 | awk '{print $4}')"
