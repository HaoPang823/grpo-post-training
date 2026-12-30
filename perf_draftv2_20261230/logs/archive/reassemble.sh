#!/bin/bash
# Reassemble split gzip logs. Run from this directory.
set -e
for f in 4b_dspark_2r 4b_eagle3_2r 30b_dspark_2r 30b_eagle3_2r; do
  cat "${f}.log.gz".part* > "${f}.log.gz"
  gunzip -f "${f}.log.gz"
  echo "restored ${f}.log"
done
