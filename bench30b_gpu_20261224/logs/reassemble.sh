#!/bin/bash
# Reassemble all gzip+split full logs in this directory.
# Usage: ./reassemble.sh   (writes *.log next to the parts)
set -e
cd "$(dirname "$0")"
shopt -s nullglob
found=0
for p in *.log.gz.part001; do
  base=${p%.part001}
  out=${base%.gz}
  cat "$base".part* | gunzip > "$out"
  echo "wrote $out ($(wc -c < "$out") bytes)"
  found=1
done
[ "$found" -eq 1 ] || { echo "no *.log.gz.part001 found"; exit 1; }