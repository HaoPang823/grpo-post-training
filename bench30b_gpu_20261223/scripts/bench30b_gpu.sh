#!/bin/bash
# Qwen3-30B-A3B GPU benchmark: 8xH20, actor 4 + rollout 4, non-thinking, 2048.
# Table: max-num-seqs 32, max-num-batched-tokens 16384, spec tokens 3,
# draft anchors 512, draft batch 1, draft train steps 10, intervals 1/1/1,
# save interval 100, 30 rollouts. baseline then dspark (same args except draft).
# Env overrides: ROUNDS, CASES, SAVE_INTERVAL.
set -uo pipefail

VIME_DIR=/workspace/work/vime.focus3
ROOT=/workspace/work/e2e_focus
ROUNDS=${ROUNDS:-30}
CASES=${CASES:-"baseline dspark"}
SAVE_INTERVAL=${SAVE_INTERVAL:-100}
ACTOR_GPUS=4
ROLLOUT_GPUS=4
ENGINE_TP=4
NGPU=$((ACTOR_GPUS + ROLLOUT_GPUS))

TARGET=/data/weights/Qwen3-30B-A3B
DSPARK=/data/weights/CMB-Qwen3-30B-A3B-DSpark-preview
DATA=/workspace/work/e2e_focus/datasets/dapo-math-17k/dapo-math-17k.jsonl

export VIME_ACCELERATOR=cuda
export PYTHONPATH="${VIME_DIR}:/root/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export MASTER_ADDR=127.0.0.1
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

MODEL_ARGS_ROTARY_BASE=1000000
source "${VIME_DIR}/scripts/models/qwen3-30B-A3B.sh"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi

run_case () {
  local CASE=$1
  local OUT=$ROOT/bench30b_gpu_${CASE}
  local LOG=$ROOT/bench30b_gpu_${CASE}.log
  local DRAFT_CKPT=$OUT/draft
  mkdir -p "$OUT"
  rm -rf "$DRAFT_CKPT"
  mkdir -p "$DRAFT_CKPT"
  : > "$LOG"
  echo "=== CASE=$CASE gpus=$NGPU (actor=$ACTOR_GPUS rollout=$ROLLOUT_GPUS eng_tp=$ENGINE_TP) rounds=$ROUNDS 2048 nonthinking $(date) ===" | tee -a "$LOG"

  local args=(
    --actor-num-nodes 1 --actor-num-gpus-per-node "$ACTOR_GPUS" --rollout-num-gpus "$ROLLOUT_GPUS"
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "$TARGET" --load "$TARGET" --ref-load "$TARGET" --no-load-optim
    --save "$OUT/actor" --save-interval "$SAVE_INTERVAL"
    --prompt-data "$DATA" --input-key prompt --label-key label
    --apply-chat-template --apply-chat-template-kwargs '{"enable_thinking":false}'
    --rollout-shuffle --rm-type deepscaler
    --num-rollout "$ROUNDS" --rollout-batch-size 32 --n-samples-per-prompt 8
    --rollout-max-response-len 2048 --rollout-temperature 1 --global-batch-size 256 --balance-data
    --tensor-model-parallel-size 4 --sequence-parallel --pipeline-model-parallel-size 1
    --context-parallel-size 1 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --use-dynamic-batch-size --log-probs-chunk-size 1024 --max-tokens-per-gpu 16384 --micro-batch-size 1
    --advantage-estimator grpo --use-score-centering --score-centering-top-k 128
    --pg-loss-type reinforce --use-tis --tis-clip-low 0 --tis-clip 2
    --disable-grpo-std-normalization --calculate-per-token-loss
    --use-kl-loss --kl-loss-coef 0 --kl-loss-type low_var_kl --kl-coef 0 --entropy-coef 0
    --eps-clip 0.2 --eps-clip-high 0.28
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98
    --optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
    --no-gradient-accumulation-fusion
    --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32 --attention-backend flash
    --rollout-num-gpus-per-engine "$ENGINE_TP" --vllm-gpu-memory-utilization 0.7
    --vllm-max-num-seqs 32 --vllm-max-num-batched-tokens 16384 --vllm-max-model-len 8192
  )

  if [ "$CASE" = "dspark" ]; then
    local spec
    spec=$(printf '{"method":"dspark","model":"%s","num_speculative_tokens":3}' "$DSPARK")
    args+=(
      --vllm-speculative-config "$spec"
      --enable-external-draft-training --draft-algorithm dspark --draft-model-path "$DSPARK"
      --draft-dspark-max-anchors 512 --draft-dspark-loss-fn '{"ce":0.1,"tv":0.9}'
      --draft-max-samples-per-rollout-per-dp 16 --draft-max-tokens-per-rollout-per-dp 16384
      --draft-hidden-window-tokens 512 --draft-train-steps-per-trigger 10
      --draft-batch-size-per-gpu 1 --draft-checkpoint-path "$DRAFT_CKPT"
      --draft-save-interval "$SAVE_INTERVAL"
      --draft-collect-interval 1 --draft-train-interval 1 --draft-publish-interval 1
      --update-weight-mode full --update-weight-transport nccl
    )
  elif [ "$CASE" = "baseline" ]; then
    echo "case=baseline: speculation disabled" | tee -a "$LOG"
  else
    echo "unknown case $CASE" >&2; return 2
  fi

  ray stop --force >/dev/null 2>&1 || true
  sleep 3
  for p in $(ps -eo pid,cmd | grep -E "train.py|VLLM::EngineCore|VLLM::Worker" | grep -v grep | grep -v defunct | awk '{print $1}'); do kill -9 "$p" 2>/dev/null || true; done
  sleep 2
  ray start --head --port=6379 --num-gpus="$NGPU" --disable-usage-stats \
    --dashboard-host=0.0.0.0 --dashboard-port=8265 --temp-dir=/tmp/ray_vime_30b >> "$LOG" 2>&1
  sleep 3
  if ! ray status >/dev/null 2>&1; then echo "FATAL: ray head failed ($CASE)" | tee -a "$LOG"; return 1; fi

  local RT="{\"env_vars\":{\"PYTHONPATH\":\"${VIME_DIR}:/root/Megatron-LM/:/workspace/work/gpu_handoff\",\"CUDA_DEVICE_MAX_CONNECTIONS\":\"1\",\"NCCL_NVLS_ENABLE\":\"${HAS_NVLINK}\"}}"

  ray job submit --address="http://127.0.0.1:8265" \
    --runtime-env-json="$RT" --working-dir "$VIME_DIR" \
    -- python3 train.py "${args[@]}" >> "$LOG" 2>&1
  local rc=$?
  echo "=== CASE=$CASE finished rc=$rc $(date) ===" | tee -a "$LOG"

  ray stop --force >/dev/null 2>&1 || true
  sleep 2
  for p in $(ps -eo pid,cmd | grep -E "train.py|VLLM::EngineCore|VLLM::Worker" | grep -v grep | grep -v defunct | awk '{print $1}'); do kill -9 "$p" 2>/dev/null || true; done
  sleep 3
  return $rc
}

echo "=== 30B GPU RUN start $(date) cases=[$CASES] rounds=$ROUNDS ===" | tee "$ROOT/bench30b_gpu_driver.log"
for CASE in $CASES; do
  run_case "$CASE"
  echo "=== after $CASE rc=$? $(date) ===" | tee -a "$ROOT/bench30b_gpu_driver.log"
done
echo "=== ALL DONE $(date) ===" | tee -a "$ROOT/bench30b_gpu_driver.log"