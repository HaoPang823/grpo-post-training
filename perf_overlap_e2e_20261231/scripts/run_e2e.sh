#!/bin/bash
# 30B DSpark draft-overlap e2e, branch speculative/draft-overlap-e2e db615a33.
set -uo pipefail
VIME_DIR=/workspace/work/vime.draft_e2e
ROOT=/workspace/work/e2e_focus
RES=$ROOT/perf_overlap_e2e_20261231
ROUNDS=${ROUNDS:-3}
mkdir -p "$RES"
LOG=$RES/run_e2e.log
: > "$LOG"
echo "=== e2e start $(date) branch=speculative/draft-overlap-e2e db615a33 rounds=$ROUNDS ===" | tee -a "$LOG"

ray stop --force >/dev/null 2>&1 || true
sleep 3
for p in $(ps -eo pid,cmd | grep -E "train.py|VLLM::EngineCore|VLLM::Worker" | grep -v grep | grep -v defunct | awk '{print $1}'); do kill -9 "$p" 2>/dev/null || true; done
sleep 2
RAY_TMP=/tmp/ray_vime_e2e
rm -rf "$RAY_TMP"
ray start --head --port=6379 --num-gpus=8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265 --temp-dir="$RAY_TMP" >> "$LOG" 2>&1
sleep 3
if ! ray status >/dev/null 2>&1; then echo "FATAL: ray head failed" | tee -a "$LOG"; exit 1; fi

cd "$VIME_DIR"
export ROOT ROUNDS
bash scripts/run-qwen3-30B-dspark-e2e.sh 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "=== e2e job rc=$rc $(date) ===" | tee -a "$LOG"

OUT_DIR=$(ls -dt "$ROOT"/dspark-ov1.* 2>/dev/null | head -1)
echo "OUT_DIR=$OUT_DIR" | tee -a "$LOG"
if [ -n "$OUT_DIR" ] && [ -f "$OUT_DIR/job.log" ]; then cp -a "$OUT_DIR/job.log" "$RES/job.log"; fi
echo "$OUT_DIR" > "$RES/out_dir.txt"
ray stop --force >/dev/null 2>&1 || true
echo "=== e2e done $(date) ===" | tee -a "$LOG"