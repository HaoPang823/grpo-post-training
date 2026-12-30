#!/bin/bash
# 30B DSpark feature-collection ablation.
# Same config as bench30b_gpu_nosc.sh dspark, except:
#   - VIME_DRAFT_ABLATION selects collection behaviour: none|hook|hook_gather|full
#   - no actor/draft checkpoint saving
#   - draft train/publish disabled (collect still runs every round)
set -uo pipefail
VIME_DIR=/workspace/work/vime.focus3
ROOT=/workspace/work/e2e_focus
RES=$ROOT/perf_ablation/r2
ROUNDS=${ROUNDS:-1}
MODES=${MODES:-"none hook hook_gather full"}
ACTOR_GPUS=4
ROLLOUT_GPUS=4
ENGINE_TP=4
NGPU=$((ACTOR_GPUS + ROLLOUT_GPUS))
mkdir -p "$RES"

TARGET=/data/weights/Qwen3-30B-A3B
DSPARK=/data/weights/CMB-Qwen3-30B-A3B-DSpark-preview
DATA=$ROOT/datasets/dapo-math-17k/dapo-math-17k.jsonl

export VIME_ACCELERATOR=cuda
export PYTHONPATH="${VIME_DIR}:/root/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn MASTER_ADDR=127.0.0.1
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

MODEL_ARGS_ROTARY_BASE=1000000
source "${VIME_DIR}/scripts/models/qwen3-30B-A3B.sh"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi

cleanup_ray () {
  ray stop --force >/dev/null 2>&1 || true
  sleep 3
  for p in $(ps -eo pid,cmd | grep -E "train.py|VLLM::EngineCore|VLLM::Worker" | grep -v grep | grep -v defunct | awk '{print $1}'); do kill -9 "$p" 2>/dev/null || true; done
  sleep 2
}

run_mode () {
  local MODE=$1
  local LOG=$RES/${MODE}.log
  : > "$LOG"
  echo "=== MODE=$MODE rounds=$ROUNDS gpus=$NGPU (actor=$ACTOR_GPUS rollout=$ROLLOUT_GPUS tp=$ENGINE_TP) 2048 nonthinking $(date) ===" | tee -a "$LOG"
  cleanup_ray
  ray start --head --port=6379 --num-gpus="$NGPU" --disable-usage-stats \
    --dashboard-host=0.0.0.0 --dashboard-port=8265 --temp-dir=/tmp/ray_vime_abl >> "$LOG" 2>&1
  sleep 3
  if ! ray status >/dev/null 2>&1; then echo "FATAL: ray head failed ($MODE)" | tee -a "$LOG"; return 1; fi

  local spec
  spec=$(printf '{"method":"dspark","model":"%s","num_speculative_tokens":3}' "$DSPARK")
  local args=(
    --actor-num-nodes 1 --actor-num-gpus-per-node "$ACTOR_GPUS" --rollout-num-gpus "$ROLLOUT_GPUS"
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
    --rollout-num-gpus-per-engine "$ENGINE_TP" --vllm-gpu-memory-utilization 0.7
    --vllm-max-num-seqs 32 --vllm-max-num-batched-tokens 16384 --vllm-max-model-len 8192
    --vllm-speculative-config "$spec"
    --enable-external-draft-training --draft-algorithm dspark --draft-model-path "$DSPARK"
    --draft-dspark-max-anchors 512 --draft-dspark-loss-fn '{"ce":0.1,"tv":0.9}'
    --draft-max-samples-per-rollout-per-dp 16 --draft-max-tokens-per-rollout-per-dp 16384
    --draft-hidden-window-tokens 512 --draft-train-steps-per-trigger 10
    --draft-batch-size-per-gpu 1
    --draft-collect-interval 1 --draft-train-interval 100000 --draft-publish-interval 100000
    --update-weight-mode full --update-weight-transport nccl
  )

  local RT="{\"env_vars\":{\"PYTHONPATH\":\"${VIME_DIR}:/root/Megatron-LM/:/workspace/work/gpu_handoff\",\"CUDA_DEVICE_MAX_CONNECTIONS\":\"1\",\"NCCL_NVLS_ENABLE\":\"${HAS_NVLINK}\",\"VIME_DRAFT_ABLATION\":\"${MODE}\"}}"

  ray job submit --address="http://127.0.0.1:8265" \
    --runtime-env-json="$RT" --working-dir "$VIME_DIR" \
    -- python3 train.py "${args[@]}" >> "$LOG" 2>&1
  local rc=$?
  echo "=== MODE=$MODE finished rc=$rc $(date) ===" | tee -a "$LOG"
  cleanup_ray
  return $rc
}

DRIVER=$RES/run_ablation.log
: > "$DRIVER"
echo "=== ablation start $(date) modes=[$MODES] rounds=$ROUNDS ===" | tee "$DRIVER"
for MODE in $MODES; do
  echo "=== START $MODE $(date) ===" | tee -a "$DRIVER"
  run_mode "$MODE"
  echo "=== DONE $MODE rc=$? $(date) ===" | tee -a "$DRIVER"
done
echo "=== ALL DONE $(date) ===" | tee -a "$DRIVER"