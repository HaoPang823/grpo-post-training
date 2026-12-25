# bench30b_gpu_20261224 — Qwen3-30B-A3B 8xH20, baseline vs DSpark, no score-centering

Second run of the 30B 8-GPU benchmark. Unlike `bench30b_gpu_20261223`, score-centering is disabled
and no checkpoints are written.

## Setup
- 8x H20, actor 4 GPUs + rollout 4 GPUs, TP4 / EP4 / ETP1
- `--rollout-batch-size 32 --n-samples-per-prompt 8 --global-batch-size 256`
- non-thinking, `--rm-type deepscaler`, `--max-tokens-per-gpu 16384`, `--micro-batch-size 1`
- vLLM: `--vllm-max-num-seqs 32 --vllm-max-num-batched-tokens 16384 --vllm-max-model-len 8192`, util 0.7
- DSpark: k=3, anchors 512, ce/tv=0.1/0.9, 16 samples, 16384 tokens, hidden window 512, 10 train steps
- `--save` / `--save-interval` / `--draft-checkpoint-path` / `--draft-save-interval` all removed

## Runs
1. 4096 smoke: baseline 3 rounds + dspark 3 rounds (`*_smoke4096`)
2. Decision: step speedup 1.128x < 1.15x threshold -> fall back to 2048
3. 2048 formal: baseline 30 rounds + dspark 30 rounds (`*_final2048`)

## Key results
- 2048, 30 rounds: step **179.37s -> 147.90s = 1.213x**, rollout 93.27s -> 46.03s = 2.03x
- With score-centering on 2026-12-23: 196.7s -> 217.4s = 0.905x (DSpark slower)
- 4096 smoke: 222.22s -> 197.04s = 1.128x (3 rounds, training overhead grows with length)

See `metrics/summary.md` for full tables.
