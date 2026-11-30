#!/usr/bin/env bash
# Our own copies of the 19 GLM-5.3 IQ3_XXS layer segments, as two PUBLIC Kaggle datasets (the Flash copy and the
# tool, private, were done by hand on 2026-11-30, see do-it-next.md). Public because the private quota (about
# 200 GiB, 28 GiB left after the Flash copy) cannot hold them: a first run on 2026-11-30 uploaded part a as private
# and Kaggle refused to create it. Public datasets do not count against the quota; the user asked for public.
# For part a (segments 00-09, 145 GB), then part b (segments 10-18, 133 GB):
#   1. download the files of jinghengwu/ntl-glm53-iq3xxs-segs-<part> into upload/ntl-glm53-iq3xxs-segs-<part>/
#      (src/fetch_glm_segments.py: three files at a time, sizes checked against the list of
#      src/latest_predict_seven_center_glm2.py, sha256 of every file written to logs/);
#   2. upload the folder as the PUBLIC dataset ogrellier/ntl-glm53-iq3xxs-segs-<part> (kaggle datasets create -u;
#      its progress goes to logs/upload_glm53_segments_<part>.out);
#   3. wait until Kaggle reports the dataset ready, then compare its file listing with our list (names and sizes).
# The script stops at the first failure, including Kaggle not confirming the creation of the dataset.
# A part whose dataset is already ready on Kaggle is only re-checked. The local files are kept.
# The LICENSE file (GLM-5.3 License, Z.AI) must already be in each folder (taken from the tbn12321 mirrors).
# From the Flash copy: download about 110 MB/s, upload 18 to 40 MB/s, so about 2 h per part.
#
#   nohup setsid scripts/copy_glm53_segments.sh > logs/copy_glm53_segments.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; KG=.venv/bin/kaggle
say() { echo "[$(date '+%F %T')] $*"; }

check_listing() {  # $1 dataset id, $2 expected number of segments
  $KG datasets files "$1" -v --page-size 100 > "logs/.listing_$(basename "$1").csv"
  $PY -I - "logs/.listing_$(basename "$1").csv" "$2" <<'E'
import ast, csv, sys
src = open('src/latest_predict_seven_center_glm2.py').read()
SEG = next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'SEGMENTS')
rows = [(r['name'], int(r['size'])) for r in csv.DictReader(open(sys.argv[1])) if r.get('name') and (r.get('size') or '').isdigit()]
ok = [n for n, s in rows if SEG.get(n) == s]; bad = [(n, s) for n, s in rows if n in SEG and SEG[n] != s]
print(f'  on Kaggle: {len(rows)} files, {len(ok)} segments with the exact sizes of our list, {len(bad)} with another size; others: {[n for n, _ in rows if n not in SEG]}')
sys.exit(0 if len(ok) == int(sys.argv[2]) and not bad else 1)
E
}

for part in a b; do
  SRC=jinghengwu/ntl-glm53-iq3xxs-segs-$part; DIR=upload/ntl-glm53-iq3xxs-segs-$part; ID=ogrellier/ntl-glm53-iq3xxs-segs-$part
  N=$([ $part = a ] && echo 10 || echo 9); UP=$([ $part = a ] && echo A || echo B)
  if $KG datasets status $ID 2>/dev/null | grep -qi '^ready'; then
    say "part $part: $ID is already ready on Kaggle, checking its listing"; check_listing $ID $N; continue
  fi
  [ -s $DIR/LICENSE ] || { say "part $part: missing $DIR/LICENSE"; exit 1; }
  say "part $part: download from $SRC"
  $PY src/fetch_glm_segments.py $SRC $DIR --jobs 3
  [ "$(ls $DIR/*.gguf | wc -l)" = "$N" ] || { say "part $part: expected $N segment files in $DIR"; exit 1; }
  [ -z "$(ls $DIR | grep -v '\.gguf$' | grep -v '^LICENSE$' | grep -v '^dataset-metadata.json$')" ] || { say "part $part: unexpected files in $DIR"; ls $DIR; exit 1; }
  cat > $DIR/dataset-metadata.json <<JSON
{
  "title": "NTL GLM-5.3 IQ3_XXS segments $UP (copy)",
  "id": "$ID",
  "licenses": [{"name": "other"}],
  "description": "Copy of the $N GLM-5.3 IQ3_XXS layer-segment GGUF files of the public dataset $SRC (same file names, same bytes), for the Name That LLM competition. The segments are cut from unsloth's UD-IQ3_XXS GGUF of zai-org/GLM-5.3 for layer-by-layer likelihood scoring with ntl-segrun (José Padilla's patch on llama.cpp). Weights: Z.AI, GLM-5.3 License (LICENSE included). Nothing was changed."
}
JSON
  say "part $part: upload as the public dataset $ID (progress in logs/upload_glm53_segments_$part.out)"
  $KG datasets create -u -p $DIR > logs/upload_glm53_segments_$part.out 2>&1 || { say "part $part: upload command failed"; tr '\r' '\n' < logs/upload_glm53_segments_$part.out | grep -v '%|' | tail -5; exit 1; }
  tr '\r' '\n' < logs/upload_glm53_segments_$part.out | grep -v '%|' | grep -v '^$' | tail -3
  grep -q "public Dataset is being created" logs/upload_glm53_segments_$part.out || { say "part $part: Kaggle did not confirm the creation of the public dataset: stopping"; exit 1; }
  say "part $part: upload finished, waiting for Kaggle to process it"
  S=$(date +%s)
  until $KG datasets status $ID 2>/dev/null | grep -qi '^ready'; do
    [ $(( $(date +%s) - S )) -lt 7200 ] || { say "part $part: not ready after 2 h: stopping"; exit 1; }
    sleep 30
  done
  say "part $part: ready on Kaggle"; check_listing $ID $N
  say "part $part: done; free disk $(df -h . | tail -1 | awk '{print $4}')"
done
say "both parts copied and checked"
