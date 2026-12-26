# 30B-A3B 8-GPU benchmark: AngelSlim EAGLE3 (a3B), 30 rounds

8xH20, actor 4 + rollout 4, non-thinking, 2048, 32 prompts x 8, 30 rounds, no checkpoints.
Harness identical to the baseline / DSpark / RedHat-EAGLE3 runs.

- Target: `Qwen3-30B-A3B`
- Draft: `AngelSlim/Qwen3-a3B_eagle3` (converted to vLLM layout as `models/Qwen3-a3B_eagle3-vllm`),
  k=3, draft_vocab 32000, 521.9M params, own lm_head.
- aux feature layers: config `eagle_aux_hidden_state_layer_ids=[2,24,45]` (1-based; = 0-based layers
  `[1,23,44]`), `--draft-feature-layer-ids 2,24,45`.

## 30-round means

| metric | baseline | dspark | eagle3-redhat | eagle3-angelslim |
|---|---|---|---|---|
| step_time | 179.37 | 147.90 | 166.02 | 159.60 |
| rollout_time | 93.27 | 46.03 | 53.44 | 51.18 |
| train_wait_time | 99.52 | 58.86 | 66.96 | 61.37 |
| train_time | 79.85 | 89.05 | 99.06 | 98.23 |
| actor_train_time | 66.22 | 64.11 | 71.75 | 71.33 |
| tokens/gpu/s | 986 | 2048 | 1745 | 1825 |
| accept_rate / len | - | 0.666 / 3.00 | 0.511 / 2.53 | 0.531 / 2.59 |

Speedups vs baseline:
- step_time: DSpark 1.213x, RedHat EAGLE3 1.080x, **AngelSlim EAGLE3 1.124x**
- rollout_time: DSpark 2.026x, RedHat EAGLE3 1.745x, **AngelSlim EAGLE3 1.822x**

Notes:
- AngelSlim head beats the RedHat public speculator but still trails DSpark.
- Online draft training overhead is small for this head: `draft_train_time` ~0.17s/round
  (RedHat ~2.7s); still 10 training steps/round, top1_acc ~0.70-0.75.
- Accept length climbs from ~2.4 (R0) to ~2.6 as the online draft trains.

## Files
- `summary.md` - full summary
- `metrics/metrics_eagle3b_2048_30r.csv` - per-round metrics (30 rows)
- `scripts/bench30b_eagle3b_2048.sh` - launcher
- `logs/bench30b_gpu_driver_e3b_2048.log`, `logs/bench30b_eagle3b_2048.nohup` - driver/nohup
- `logs/archive/bench30b_gpu_eagle3_e3b_2048.log.gz.part001..006` - full run log, gzipped and
  split into 64KB parts (corporate-proxy PUT limit). Reassemble with:
  - bash: `bash logs/archive/reassemble.sh`
  - PowerShell: `pwsh logs/archive/reassemble.ps1`
  - manual: `cat ...part* > bench30b_gpu_eagle3_e3b_2048.log.gz && gzip -d ...`
