#!/bin/bash
# Draft-v2 perf check: 4 experiments x 2 rounds, saving enabled.
#   4B (4 GPU):  dspark, eagle3
#   30B (8 GPU): dspark, eagle3
# Feature under test: draft features captured in the Actor train forward
# (no extra log-prob pass) + hard-linked draft checkpoints.
set -uo pipefail
ROOT=/workspace/work/e2e_focus
RES=$ROOT/perf_draftv2
VIME_DIR=/workspace/work/vime.focus3
ROUNDS=2
mkdir -p "$RES"

export VIME_ACCELERATOR=cuda
export PYTHONPATH="${VIME_DIR}:/root/Megatron-LM/:/workspace/work/gpu_handoff${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn MASTER_ADDR=127.0.0.1
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi

cleanup_ray () {
  ray stop --force >/dev/null 2>&1 || true
  sleep 3
  for p in $(ps -eo pid,cmd | grep -E "train.py|VLLM::EngineCore|VLLM::Worker" | grep -v grep | grep -v defunct | awk '{print $1}'); do kill -9 "$p" 2>/dev/null || true; done
  sleep 2
}

submit () {  # $1=NGPU $2=LOG $3..=train args
  local ngpu=$1; local log=$2; shift 2
  cleanup_ray
  ray start --head --port=6379 --num-gpus="$ngpu" --disable-usage-stats \
    --dashboard-host=0.0.0.0 --dashboard-port=8265 --temp-dir=/tmp/ray_vime_perf >> "$log" 2>&1
  sleep 3
  if ! ray status >/dev/null 2>&1; then echo "FATAL: ray head failed" | tee -a "$log"; return 1; fi
  local RT="{\"env_vars\":{\"PYTHONPATH\":\"${VIME_DIR}:/root/Megatron-LM/:/workspace/work/gpu_handoff\",\"CUDA_DEVICE_MAX_CONNECTIONS\":\"1\",\"NCCL_NVLS_ENABLE\":\"${HAS_NVLINK}\"}}"
  ray job submit --address="http://127.0.0.1:8265" \
    --runtime-env-json="$RT" --working-dir "$VIME_DIR" \
    -- python3 train.py "$@" >> "$log" 2>&1
  local rc=$?
  echo "=== finished rc=$rc $(date) ===" | tee -a "$log"
  cleanup_ray
  return $rc
}

COMMON_SAVE=()  # filled per case with --save paths

run_4b () {
  local CASE=$1
  local TAG="4b_${CASE}_2r"
  local OUT=$RES/$TAG
  local LOG=$RES/$TAG.log
  mkdir -p "$OUT"
  : > "$LOG"
  echo "=== CASE=$TAG gpus=4 (actor=2 rollout=2 tp=2) 4096 nonthinking $(date) ===" | tee -a "$LOG"

  MODEL_DIR=/workspace/work/e2e_focus/models/Qwen3-4B
  REF_LOAD=/workspace/work/models/Qwen3-4B_torch_dist
  DATA_PATH=/workspace/work/e2e_focus/datasets/dapo-math-17k/dapo-math-17k.jsonl
  EAGLE3_MODEL=/workspace/work/e2e_focus/models/Qwen3-4B-eagle3-angelslim
  DSPARK_MODEL=/workspace/work/e2e_focus/models/dspark_qwen3_4b_block7
  source "${VIME_DIR}/scripts/models/qwen3-4B.sh"

  local args=(
    --train-backend megatron
    --actor-num-nodes 1 --actor-num-gpus-per-node 2 --rollout-num-gpus 2
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "${MODEL_DIR}/" --ref-load "${REF_LOAD}" --no-load-optim
    --prompt-data "${DATA_PATH}" --input-key prompt --label-key label
    --apply-chat-template --apply-chat-template-kwargs '{"enable_thinking": false}'
    --rollout-shuffle --rm-type math
    --num-rollout "${ROUNDS}" --rollout-batch-size 32 --n-samples-per-prompt 8
    --rollout-max-response-len 4096 --rollout-temperature 1 --global-batch-size 256 --balance-data
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
    --expert-model-parallel-size 1 --expert-tensor-parallel-size 1
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --use-dynamic-batch-size --max-tokens-per-gpu 8192
    --no-gradient-accumulation-fusion --no-rope-fusion --use-precision-aware-optimizer --no-save-optim
    --advantage-estimator grpo
    --kl-loss-coef 0.0 --kl-loss-type low_var_kl --kl-coef 0.00 --entropy-coef 0.0
    --eps-clip 0.2 --eps-clip-high 0.28
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98
    --attention-dropout 0.0 --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend auto
    --micro-batch-size 1
    --rollout-num-gpus-per-engine 2 --vllm-gpu-memory-utilization 0.7 --vllm-max-num-seqs 32
    --use-tensorboard --tb-project-name perf_draftv2 --tb-experiment-name "$TAG"
    --save "$OUT/actor" --save-interval 1
  )

  local extra=()
  if [ "$CASE" = "eagle3" ]; then
    extra=(
      --vllm-speculative-config '{"method":"eagle3","model":"'"${EAGLE3_MODEL}"'","num_speculative_tokens":3}'
      --enable-external-draft-training --draft-algorithm eagle3 --draft-model-path "${EAGLE3_MODEL}"
      --draft-feature-layer-ids 1,17,32
      --draft-hidden-window-tokens 512 --draft-max-samples-per-rollout-per-dp 16
      --draft-max-tokens-per-rollout-per-dp 16384
      --draft-collect-interval 1 --draft-train-interval 1 --draft-train-steps-per-trigger 1
      --draft-publish-interval 1
      --draft-checkpoint-path "$OUT/draft" --draft-save-interval 1
      --update-weight-mode full --update-weight-transport nccl
    )
  elif [ "$CASE" = "dspark" ]; then
    extra=(
      --vllm-speculative-config '{"method":"dspark","model":"'"${DSPARK_MODEL}"'","num_speculative_tokens":7}'
      --enable-external-draft-training --draft-algorithm dspark --draft-model-path "${DSPARK_MODEL}"
      --draft-dspark-loss-fn '{"ce":0.1,"tv":0.9}' --draft-dspark-max-anchors 512
      --draft-hidden-window-tokens 512 --draft-max-samples-per-rollout-per-dp 16
      --draft-max-tokens-per-rollout-per-dp 16384
      --draft-collect-interval 1 --draft-train-interval 1 --draft-train-steps-per-trigger 1
      --draft-publish-interval 1
      --draft-checkpoint-path "$OUT/draft" --draft-save-interval 1
      --update-weight-mode full --update-weight-transport nccl
    )
  else echo "unknown 4b case $CASE" >&2; return 2; fi

  submit 4 "$LOG" "${args[@]}" "${extra[@]}"
}

run_30b () {
  local CASE=$1
  local TAG="30b_${CASE}_2r"
  local OUT=$RES/$TAG
  local LOG=$RES/$TAG.log
  mkdir -p "$OUT"
  : > "$LOG"
  echo "=== CASE=$TAG gpus=8 (actor=4 rollout=4 tp=4) 2048 nonthinking $(date) ===" | tee -a "$LOG"

  TARGET=/data/weights/Qwen3-30B-A3B
  DATA=/workspace/work/e2e_focus/datasets/dapo-math-17k/dapo-math-17k.jsonl
  EAGLE3=/workspace/work/e2e_focus/models/Qwen3-a3B_eagle3-vllm
  DSPARK=/data/weights/CMB-Qwen3-30B-A3B-DSpark-preview
  MODEL_ARGS_ROTARY_BASE=1000000
  source "${VIME_DIR}/scripts/models/qwen3-30B-A3B.sh"

  local args=(
    --actor-num-nodes 1 --actor-num-gpus-per-node 4 --rollout-num-gpus 4
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "$TARGET" --load "$TARGET" --ref-load "$TARGET" --no-load-optim
    --prompt-data "$DATA" --input-key prompt --label-key label
    --apply-chat-template --apply-chat-template-kwargs '{"enable_thinking":false}'
    --rollout-shuffle --rm-type deepscaler
    --num-rollout "$ROUNDS" --rollout-batch-size 32 --n-samples-per-prompt 8
    --rollout-max-response-len 2048 --rollout-temperature 1 --global-batch-size 256 --balance-data
    --tensor-model-parallel-size 4 --sequence-parallel --pipeline-model-parallel-size 1
    --context-parallel-size 1 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --use-dynamic-batch-size --log-probs-chunk-size 1024 --max-tokens-per-gpu 16384 --micro-batch-size 1
    --advantage-estimator grpo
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
    --rollout-num-gpus-per-engine 4 --vllm-gpu-memory-utilization 0.7
    --vllm-max-num-seqs 32 --vllm-max-num-batched-tokens 16384 --vllm-max-model-len 8192
    --save "$OUT/actor" --save-interval 1
  )

  local extra=()
  if [ "$CASE" = "dspark" ]; then
    local spec
    spec=$(printf '{"method":"dspark","model":"%s","num_speculative_tokens":3}' "$DSPARK")
    extra=(
      --vllm-speculative-config "$spec"
      --enable-external-draft-training --draft-algorithm dspark --draft-model-path "$DSPARK"
      --draft-dspark-max-anchors 512 --draft-dspark-loss-fn '{"ce":0.1,"tv":0.9}'
      --draft-max-samples-per-rollout-per-dp 16 --draft-max-tokens-per-rollout-per-dp 16384
      --draft-hidden-window-tokens 512 --draft-train-steps-per-trigger 10 --draft-batch-size-per-gpu 1
      --draft-collect-interval 1 --draft-train-interval 1 --draft-publish-interval 1
      --draft-checkpoint-path "$OUT/draft" --draft-save-interval 1
      --update-weight-mode full --update-weight-transport nccl
    )
  elif [ "$CASE" = "eagle3" ]; then
    local spec
    spec=$(printf '{"method":"eagle3","model":"%s","num_speculative_tokens":3}' "$EAGLE3")
    extra=(
      --vllm-speculative-config "$spec"
      --enable-external-draft-training --draft-algorithm eagle3 --draft-model-path "$EAGLE3"
      --draft-feature-layer-ids 2,24,45
      --draft-max-samples-per-rollout-per-dp 16 --draft-max-tokens-per-rollout-per-dp 16384
      --draft-hidden-window-tokens 512 --draft-train-steps-per-trigger 10 --draft-batch-size-per-gpu 1
      --draft-collect-interval 1 --draft-train-interval 1 --draft-publish-interval 1
      --draft-checkpoint-path "$OUT/draft" --draft-save-interval 1
      --update-weight-mode full --update-weight-transport nccl
    )
  else echo "unknown 30b case $CASE" >&2; return 2; fi

  submit 8 "$LOG" "${args[@]}" "${extra[@]}"
}

DRIVER=$RES/run_all.log
: > "$DRIVER"
for spec in 4b:dspark 4b:eagle3 30b:dspark 30b:eagle3; do
  size=${spec%%:*}; case_=${spec##*:}
  echo "=== START $size $case_ $(date) ===" | tee -a "$DRIVER"
  if [ "$size" = "4b" ]; then run_4b "$case_"; else run_30b "$case_"; fi
  echo "=== DONE $size $case_ rc=$? $(date) ===" | tee -a "$DRIVER"
done
echo "=== ALL DONE $(date) ===" | tee -a "$DRIVER"
