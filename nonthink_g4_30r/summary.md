# Non-thinking 30-round statistics — Qwen3-4B, 4 GPUs/run

All runs: GRPO, `dapo-math-17k`, 32 prompts × 8 samples = global batch 256,
max response 4096, temperature 1, lr 1e-6 constant, no KL, `enable_thinking: false`.
Layout per run: actor 2 GPUs + rollout 2 GPUs, vLLM TP=2, `--vllm-gpu-memory-utilization 0.7`.
DSpARK/EAGLE3: online external draft training enabled, draft window 512 tokens,
capture 16 samples / 16384 tokens per rollout per DP, collect/train/publish every rollout,
1 draft step per trigger, full NCCL weight updates.

## Configuration differences

| | Baseline | EAGLE3 | DSpark |
|---|---|---|---|
| Speculative config | none | `method=eagle3, num_speculative_tokens=3` | `method=dspark, num_speculative_tokens=7` |
| Draft model | — | `Qwen3-4B-eagle3-angelslim` (layers 1,17,32) | `dspark_qwen3_4b_block7` (md5 `75c88dd23a26a1338baccbc2b4863205`) |
| Draft loss | — | default | `ce=0.1, tv=0.9`, max anchors 512 |
| Draft checkpointing | — | every rollout | every rollout |

## Aggregate results (mean over 30 rounds)

| Metric | Baseline | EAGLE3 | DSpark |
|---|---:|---:|---:|
| raw_reward | 0.4445 | 0.4518 | **0.4569** |
| response_len (mean) | 1715.6 | 1739.0 | 1776.6 |
| total_lengths | 1871.8 | 1895.3 | 1932.9 |
| truncated | 4.96% | 5.68% | 6.34% |
| spec_accept_length | — | 2.249 | **4.670** |
| spec_accept_rate | — | 41.62% | **52.48%** |
| draft loss | — | 1.232 | 0.336 |
| draft top1 accuracy | — | 0.635 | **0.723** |
| tokens/GPU/s | 2567.7 | 3369.5 | **3937.0** |
| step_time (s) | 175.6 | 177.4 | 197.7 |
| rollout_time (s) | 85.7 | 66.1 | 57.8 |
| train_time (s) | 88.1 | 92.5 | 94.1 |

## First vs last round

| Metric | Baseline r0 → r29 | EAGLE3 r0 → r29 | DSpark r0 → r29 |
|---|---|---|---|
| raw_reward | 0.410 → 0.438 | 0.406 → 0.449 | 0.422 → 0.465 |
| response_len | 1422.6 → 2097.9 | 1476.9 → 2091.2 | 1446.4 → 2256.2 |
| truncated | 2.73% → 11.72% | 3.13% → 14.84% | 2.34% → 19.14% |
| spec_accept_length | — | 2.019 → 2.366 | 4.493 → 4.774 |

## Final draft training step (v30)

| | EAGLE3 | DSpark |
|---|---:|---:|
| loss | 0.9330 | 0.2981 |
| top1_accuracy | 0.7403 | 0.7963 |
| accept_rate | — | 0.7908 |
| expected_accept_length | — | 5.290 |
| valid_tokens | 1810 | 3554 |
| grad_norm | 4.088 | 0.738 |

## Observations

- DSpark has by far the highest accepted length (~4.7 vs ~2.25) and the highest
  tokens/GPU/s, but its per-step wall time is the largest because it also carries
  the draft-training work in the same 4-GPU budget.
- Reward differences are small (0.4445 / 0.4518 / 0.4569) and are confounded with
  output length: the draft runs generate longer responses and truncate more often.
- `spec_accept_length` here is the vLLM rollout metric reported per training round;
  it is not the draft trainer's `expected_accept_length`.
- Reward/length metrics come from `train_metric_utils.py` rollout lines; draft metrics
  come from `draft_group.py` `External Draft training` lines; timings from `perf N` lines.

## Provenance

- Image: `vllm/vime:focus-b6d7d046` (contains the vLLM DSpark draft-reload patch,
  `_rebind_derived_buffer` marker ×4), plus `speculators==0.9.0` and `hs-connectors==0.9.0`
  wheels installed from `/workspace/work/wheels`.
- Host: 8 × NVIDIA H20 (95 GB each); runs used GPU 0-3 (DSpark, then baseline) and 4-7 (EAGLE3).
- Code: `/workspace/work/vime.focus3` (no git metadata in the container copy).
- Base model: `Qwen3-4B`; ref load: `Qwen3-4B_torch_dist`; dataset: `dapo-math-17k.jsonl`.
- Launcher scripts: `scripts/run_g4_30r_nonthink.sh` (main),
  `scripts/run_g4_parallel_nonthink.sh` (parallel DSpark+EAGLE3),
  `scripts/run_g4_baseline_after.sh` (queued baseline).
