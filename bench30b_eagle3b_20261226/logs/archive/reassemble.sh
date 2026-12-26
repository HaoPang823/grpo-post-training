#!/bin/bash
# Reassemble the gzipped benchmark log from its 64KB parts.
set -e
cd "$(dirname "$0")"
cat bench30b_gpu_eagle3_e3b_2048.log.gz.part* > bench30b_gpu_eagle3_e3b_2048.log.gz
gzip -t bench30b_gpu_eagle3_e3b_2048.log.gz
echo "OK: bench30b_gpu_eagle3_e3b_2048.log.gz"
