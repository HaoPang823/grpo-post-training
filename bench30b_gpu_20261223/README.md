# Qwen3-30B-A3B GPU 8xH20: baseline vs DSpark (k=3), 30 rollouts

This folder holds the full data for the 30B-A3B 8-GPU benchmark comparing a plain
GRPO training baseline against online DSpark speculative-draft training.

## Layout
- `logs/bench30b_gpu_baseline.log` - full run log (baseline, 30 rounds)
- `logs/bench30b_gpu_dspark.log`   - full run log (DSpark, 30 rounds)
- `logs/bench30b_gpu_driver.log`   - orchestrator log (baseline then DSpark, rc codes)
- `scripts/bench30b_gpu.sh`        - exact run script (baseline -> dspark queue)
- `metrics/metrics_baseline.csv`   - per-round metrics (baseline)
- `metrics/metrics_dspark.csv`     - per-round metrics (DSpark)
- `metrics/metrics_compare.csv`    - mean baseline vs dspark + delta
- `metrics/summary.md`             - summary tables and per-round step_time

## Config (per spec table)
- 8x NVIDIA H20, actor 4 + rollout 4 (non-colocated)
- thinking off; max response len 2048; non-thinking chat template
- vllm max-num-seqs 32; max-num-batched-tokens 16384; k (spec tokens) 3
- DSpark: max anchors 512; draft batch size/GPU 1; draft train steps 10
- collect/train/publish interval 1/1/1; save interval 100; 30 rollouts
- target /data/weights/Qwen3-30B-A3B; DSpark /data/weights/CMB-Qwen3-30B-A3B-DSpark-preview

## Note
`--use-rollout-routing-replay` is intentionally NOT used in either case: the external
Draft MVP raises ValueError (does not yet support MoE routing replay during feature capture).
Baseline and DSpark are otherwise identical, so the only difference is the draft/spec component.

Model checkpoints (30B actor / draft) are NOT included (multi-GB).
