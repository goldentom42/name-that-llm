#!/usr/bin/env bash
# Move the large folders from the root disk (Intel 660p, 88% full) to the second NVMe mounted on /data (2026-12-03):
#   models/                          -> /data/name-that-llm/models            (symlink models)
#   upload/<name>/ (23 of the 25)    -> /data/name-that-llm/upload/<name>     (one symlink per folder; upload/ stays)
#   ~/.cache/huggingface/            -> /data/huggingface                     (symlink ~/.cache/huggingface)
# models/ and upload/ go in ONE rsync with -H: 172 files of upload/ are hard links to models/ (dataset staging).
# Left where they are: upload/ntl-pool-checkpoints and upload/ntl-qwen-lora (2.0 GiB), because each holds a
# git-tracked dataset-metadata.json and git does not follow a symlinked folder; their hard links to models/ become
# plain files once models/ is gone from this disk.
#
#   scripts/move_to_data.sh copy     copy only; nothing is deleted
#   scripts/move_to_data.sh verify   every file compared, source against copy, by checksum (rsync -c, dry run), and
#                                    the 25 GLM segments' sha256 on /data against logs/segments_sha256_*.txt
#   scripts/move_to_data.sh swap     originals deleted and replaced by the symlinks; refuses unless
#                                    logs/move_to_data.verified is there (written by verify) and nothing changed since
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd); DST=/data/name-that-llm; HF=$HOME/.cache/huggingface; HFDST=/data/huggingface
KEEP=(ntl-pool-checkpoints ntl-qwen-lora); EXC=(); for k in "${KEEP[@]}"; do EXC+=(--exclude="/upload/$k"); done
OK=logs/move_to_data.verified
say() { echo "[$(date '+%F %T')] $*"; }
mountpoint -q /data || { echo "/data is not a mount point"; exit 1; }
busy() { ps -eo cmd | grep -E "[.]venv/bin/python|[k]aggle (datasets|kernels|competitions)" | head -3; }

case "${1:-}" in
copy)
  [ -z "$(busy)" ] || { echo "a job is running:"; busy; exit 1; }
  [ ! -L models ] && [ ! -L "$HF" ] || { echo "already moved"; exit 1; }
  rm -f $OK; mkdir -p $DST $HFDST
  say "free: root $(df -h --output=avail / | tail -1), /data $(df -h --output=avail /data | tail -1)"
  say "models + upload: start"
  rsync -aH --info=stats1 "${EXC[@]}" models upload $DST/
  say "models + upload: done; /data/name-that-llm $(du -sh $DST | cut -f1)"
  say "HF cache: start"
  rsync -aH --info=stats1 "$HF/" $HFDST/
  say "HF cache: done; /data/huggingface $(du -sh $HFDST | cut -f1)"
  say "free: root $(df -h --output=avail / | tail -1), /data $(df -h --output=avail /data | tail -1)"
  ;;
verify)
  rm -f $OK; bad=0
  say "checksum comparison, source against copy: models + upload"
  d1=$(rsync -aHc --dry-run --itemize-changes "${EXC[@]}" models upload $DST/ | grep -v '^\.d\.\.t' || true)
  say "  lines of difference: $(printf '%s' "$d1" | grep -c . || true)"; [ -z "$d1" ] || { printf '%s\n' "$d1" | head -20; bad=1; }
  say "checksum comparison, source against copy: HF cache"
  d2=$(rsync -aHc --dry-run --itemize-changes "$HF/" $HFDST/ | grep -v '^\.d\.\.t' || true)
  say "  lines of difference: $(printf '%s' "$d2" | grep -c . || true)"; [ -z "$d2" ] || { printf '%s\n' "$d2" | head -20; bad=1; }
  say "sha256 of the segments on /data against the lists written at download"
  for ds in ntl-glm53-flash-iq3xxs-segs ntl-glm53-iq3xxs-segs-a ntl-glm53-iq3xxs-segs-b; do
    list=logs/segments_sha256_${ds}.txt; [ $ds = ntl-glm53-flash-iq3xxs-segs ] && list=logs/segments_sha256_ntl-flash-iq3xxs-segs.txt
    n=$(grep -vc '^#' $list); have=$(ls $DST/upload/$ds/*.gguf | wc -l)
    res=$(grep -v '^#' $list | awk -v d=$DST/upload/$ds '{print $3 "  " d "/" $1}' | xargs -P 4 -L 1 -d '\n' sh -c 'echo "$0" | sha256sum -c --quiet - 2>&1 || true')
    say "  $ds: $n in the list, $have .gguf on /data, mismatches: $(printf '%s' "$res" | grep -c . || true)"
    [ -z "$res" ] && [ "$n" = "$have" ] || { printf '%s\n' "$res" | head; bad=1; }
  done
  for p in models upload; do
    say "  $p: files here $(find $p -type f | grep -vcE "^upload/(${KEEP[0]}|${KEEP[1]})/"), on /data $(find $DST/$p -type f | wc -l)"
  done
  say "  HF cache: files here $(find "$HF" -type f | wc -l), links $(find "$HF" -type l | wc -l); on /data $(find $HFDST -type f | wc -l), links $(find $HFDST -type l | wc -l)"
  say "  hard-linked files on /data: $(find $DST -type f -links +1 | wc -l) (here, outside the two kept folders: $(find models upload -type f -links +1 -not -path "upload/${KEEP[0]}/*" -not -path "upload/${KEEP[1]}/*" | wc -l))"
  if [ $bad = 0 ]; then date '+%F %T' > $OK; say "VERDICT: the copy is identical"; else say "VERDICT: DIFFERENCES, nothing may be deleted"; exit 1; fi
  ;;
swap)
  [ -f $OK ] || { echo "not verified"; exit 1; }
  [ -z "$(busy)" ] || { echo "a job is running:"; busy; exit 1; }
  [ -z "$(find models upload "$HF" -newer $OK -type f | head -1)" ] || { echo "a file changed since the verification"; exit 1; }
  say "free before: root $(df -h --output=avail / | tail -1)"
  rm -rf models; ln -s $DST/models models; say "models -> $(readlink models)"
  for d in upload/*/; do n=$(basename "$d")
    case " ${KEEP[*]} " in *" $n "*) say "upload/$n: kept here"; continue ;; esac
    [ -d "$DST/upload/$n" ] || { echo "$DST/upload/$n is missing"; exit 1; }
    rm -rf "upload/$n"; ln -s "$DST/upload/$n" "upload/$n"
  done
  say "upload: $(find upload -maxdepth 1 -type l | wc -l) folders are now symlinks"
  rm -rf "$HF"; ln -s $HFDST "$HF"; say "$HF -> $(readlink "$HF")"
  say "free after: root $(df -h --output=avail / | tail -1), /data $(df -h --output=avail /data | tail -1)"
  ;;
*) sed -n '2,16p' "$0"; exit 1 ;;
esac
