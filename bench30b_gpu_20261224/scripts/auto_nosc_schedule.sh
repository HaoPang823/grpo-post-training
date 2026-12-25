#!/bin/bash
set -uo pipefail
ROOT=/workspace/work/e2e_focus
DRIVER=$ROOT/auto_nosc_schedule.log
TARGET_EPOCH=1798130208
log(){ echo "[$(date '+%F %T %Z')] $*" | tee -a "$DRIVER"; }

log "scheduler armed; target $(date -d @$TARGET_EPOCH '+%F %T %Z')"

while [ "$(date +%s)" -lt "$TARGET_EPOCH" ]; do sleep 30; done
log "target reached"

wait_free(){
  local n=0 apps mem
  while [ "$n" -lt 3 ]; do
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d' | wc -l)
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>3000{c++} END{print c+0}')
    if [ "$apps" -eq 0 ] && [ "$mem" -eq 0 ]; then n=$((n+1)); else n=0; fi
    log "gpu check apps=$apps over3g=$mem streak=$n/3"
    [ "$n" -lt 3 ] && sleep 60
  done
  log "gpus free for 3 consecutive checks"
}

mean_step(){
  python3 - "$1" <<'PY'
import re,sys
v=[float(m.group(1)) for m in re.finditer(r"perf/step_time': ([0-9.]+)", open(sys.argv[1],errors="ignore").read())]
print(sum(v)/len(v) if v else "nan")
PY
}

count_step(){ grep -ac "perf/step_time" "$1" 2>/dev/null || echo 0; }
case_rc(){ grep -a "=== CASE=.* finished rc=" "$1" 2>/dev/null | tail -1; }

wait_free

log "SMOKE start: 4096 x 3 rounds x (baseline, dspark)"
ROUNDS=3 CASES="baseline dspark" TAG=smoke4096 bash "$ROOT/bench30b_gpu_nosc_4096.sh"
log "SMOKE script returned rc=$?"

B=$ROOT/bench30b_gpu_baseline_smoke4096.log
D=$ROOT/bench30b_gpu_dspark_smoke4096.log
nb=$(count_step "$B"); nd=$(count_step "$D")
rb=$(case_rc "$B"); rd=$(case_rc "$D")
log "smoke logs: baseline steps=$nb last='$rb' | dspark steps=$nd last='$rd'"

smoke_ok=1
[ "$nb" -ge 3 ] || smoke_ok=0
[ "$nd" -ge 3 ] || smoke_ok=0
case "$rb" in *"finished rc=0"*) ;; *) smoke_ok=0;; esac
case "$rd" in *"finished rc=0"*) ;; *) smoke_ok=0;; esac

mb="nan"; md="nan"; sp="0"
if [ "$smoke_ok" -eq 1 ]; then
  mb=$(mean_step "$B"); md=$(mean_step "$D")
  sp=$(awk -v b="$mb" -v d="$md" 'BEGIN{ if (d>0) printf "%.4f", b/d; else print "0" }')
fi
log "smoke_ok=$smoke_ok baseline_mean=$mb dspark_mean=$md step_speedup(baseline/dspark)=$sp"

if [ "$smoke_ok" -eq 1 ] && awk -v s="$sp" 'BEGIN{exit !(s>=1.15)}'; then
  LEN=4096
  SCRIPT="$ROOT/bench30b_gpu_nosc_4096.sh"
  TAG=final4096
  reason="4096 smoke passed and DSpark step_time speedup ${sp}x >= 1.15"
else
  LEN=2048
  SCRIPT="$ROOT/bench30b_gpu_nosc.sh"
  TAG=final2048
  reason="fallback to 2048 (smoke_ok=$smoke_ok, speedup=$sp)"
fi
log "DECISION: run 30+30 at ${LEN}. reason: $reason"
{
  echo "decided_at=$(date '+%F %T %Z')"
  echo "smoke_ok=$smoke_ok"
  echo "baseline_mean_step=$mb"
  echo "dspark_mean_step=$md"
  echo "step_speedup=$sp"
  echo "LEN=$LEN"
  echo "reason=$reason"
} > "$ROOT/auto_nosc_decision.txt"

wait_free
log "FINAL start: $LEN 30+30 tag=$TAG"
ROUNDS=30 CASES="baseline dspark" TAG="$TAG" bash "$SCRIPT"
log "FINAL finished rc=$?"
log "ALL DONE"
