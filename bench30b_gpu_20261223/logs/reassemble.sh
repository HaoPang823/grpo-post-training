#!/bin/bash
# Reassemble a split+gzip full log.
# Usage: ./reassemble.sh baseline   (or: dspark)
set -e
case "$1" in
  baseline) base=bench30b_gpu_baseline.log.gz; out=bench30b_gpu_baseline.log ;;
  dspark)   base=bench30b_gpu_dspark.log.gz;   out=bench30b_gpu_dspark.log ;;
  *) echo "usage: $0 baseline|dspark"; exit 1 ;;
esac
cd "$(dirname "$0")"
cat ${base}.part* | gunzip > "$out"
echo "wrote $out ($(wc -c < "$out") bytes)"
