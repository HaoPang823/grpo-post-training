# 30B-A3B 8-GPU benchmark: AngelSlim EAGLE3 (a3B) 30 rounds

Harness identical to baseline/DSpark/RedHat-EAGLE3: 8xH20, actor 4 + rollout 4,
non-thinking, 2048, 32 prompts x 8, 30 rounds, no checkpoints.

Draft: AngelSlim/Qwen3-a3B_eagle3 -> models/Qwen3-a3B_eagle3-vllm,
config flattened with eagle_aux_hidden_state_layer_ids [2,24,45] (= 0-based feature layers [1,23,44]),
k=3, draft_vocab 32000, 521.9M params, has own lm_head.

## 30-round means

| metric | baseline | dspark | eagle3-redhat | **eagle3-angelslim** |
|---|---|---|---|---|
| step_time | 179.37 | 147.90 | 166.02 | **159.60** |
| rollout_time | 93.27 | 46.03 | 53.44 | **51.18** |
| train_wait_time | 99.52 | 58.86 | 66.96 | **61.37** |
| train_time | 79.85 | 89.05 | 99.06 | **98.23** |
| actor_train_time | 66.22 | 64.11 | 71.75 | **71.33** |
| ref_log_probs_time | 12.95 | 12.02 | 13.10 | **12.59** |
| log_probs_time | 0.00 | 10.07 | 11.21 | **11.21** |
| tokens_per_gpu_per_s | 986 | 2048 | 1745 | **1825** |
| spec_accept_rate | 0.000 | 0.666 | 0.511 | **0.531** |
| spec_accept_length | 0.00 | 3.00 | 2.53 | **2.59** |
| response_len_mean | 1436.9 | 1472.5 | 1454.6 | **1457.7** |

## Speedups vs baseline

- step_time: DSpark 1.213x, RedHat EAGLE3 1.080x, **AngelSlim EAGLE3 1.124x**
- rollout_time: DSpark 2.026x, RedHat EAGLE3 1.745x, **AngelSlim EAGLE3 1.822x**

## Notes

- AngelSlim head beats RedHat public speculator (accept_len 2.59 vs 2.53, step 159.6 vs 166.0) but still trails DSpark (accept_len 2.59 vs 3.00, step 159.6 vs 147.9).
- Draft online training overhead is small for this head: draft_train_time ~0.17s/round (RedHat ~2.7s) due to draft_vocab 32000 and ~5k train tokens; draft still runs 10 steps/round, top1_acc ~0.70-0.75.
- Accept length climbs from ~2.4 (R0) to ~2.6 as the online draft trains.
