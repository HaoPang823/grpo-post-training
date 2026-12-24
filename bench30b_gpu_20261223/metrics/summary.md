# Qwen3-30B-A3B GPU baseline vs DSpark (8xH20, 4+4)

Config: 8xH20; actor 4 + rollout 4 (non-colocated); thinking off; max response 2048; vllm-max-num-seqs 32; vllm-max-num-batched-tokens 16384; spec tokens k=3; draft anchors 512; draft batch 1; draft train steps 10; collect/train/publish 1/1/1; save interval 100; 30 rollouts.

Run: 2026-12-23, baseline then DSpark (unattended). Both rc=0, 30/30 rounds.

Note: `--use-rollout-routing-replay` is NOT used in either case (external Draft MVP rejects it for MoE). Baseline and DSpark are identical except the draft/spec component.

## baseline

| metric | n | mean | median | min | max |
|---|---|---|---|---|---|
| step_time | 30 | 196.678 | 196.341 | 176.471 | 232.955 |
| rollout_time | 30 | 111.364 | 111.243 | 97.852 | 123.615 |
| actor_train_time | 30 | 63.922 | 63.142 | 58.870 | 91.250 |
| train_wait_time | 30 | 119.655 | 119.441 | 105.898 | 132.267 |
| train_time | 30 | 77.023 | 75.958 | 70.572 | 116.913 |
| tokens_per_gpu_per_sec | 30 | 833.386 | 828.760 | 761.323 | 923.918 |
| decode_tput_mean | 30 | 131.729 | 131.928 | 128.630 | 133.600 |
| queue_time_mean | 30 | 38.638 | 38.093 | 34.085 | 43.687 |

## dspark

| metric | n | mean | median | min | max |
|---|---|---|---|---|---|
| step_time | 30 | 217.442 | 216.844 | 195.619 | 256.056 |
| rollout_time | 30 | 114.059 | 114.162 | 100.089 | 124.607 |
| actor_train_time | 30 | 63.313 | 62.646 | 58.692 | 86.808 |
| log_probs_time | 30 | 10.098 | 10.075 | 9.177 | 11.095 |
| train_wait_time | 30 | 129.303 | 128.684 | 113.807 | 167.931 |
| train_time | 30 | 88.139 | 87.190 | 81.811 | 118.619 |
| tokens_per_gpu_per_sec | 30 | 821.547 | 819.623 | 777.209 | 867.854 |
| decode_tput_mean | 30 | 283.438 | 283.329 | 271.370 | 295.283 |
| queue_time_mean | 30 | 18.383 | 18.159 | 16.224 | 21.303 |
| spec_accept_length | 30 | 3.000 | 2.997 | 2.888 | 3.095 |
| spec_accept_rate | 30 | 0.667 | 0.666 | 0.630 | 0.699 |
| draft_collect_time | 30 | 1.647 | 1.611 | 1.541 | 2.333 |
| draft_train_time | 30 | 2.937 | 1.539 | 1.514 | 38.052 |
| draft_prepare_time | 30 | 1.822 | 1.799 | 1.720 | 2.217 |
| draft_save_time | 30 | 0.669 | 0.000 | 0.000 | 20.085 |

Draft train events: 30
- draft accept_rate: mean=0.697 first=0.704 last=0.696
- draft expected_accept_length: mean=5.004 first=5.067 last=4.918
- draft loss: mean=0.360 first=0.355 last=0.361

_Per-round step_time:_

- baseline: [233.0, 198.4, 193.2, 196.5, 202.3, 203.6, 195.3, 201.8, 176.5, 210.4, 187.0, 189.3, 179.3, 203.2, 200.6, 190.6, 196.4, 186.8, 191.3, 207.9, 193.3, 186.5, 192.3, 200.6, 184.8, 191.2, 196.3, 209.6, 200.0, 202.5]
- dspark: [236.6, 217.5, 222.7, 211.2, 256.1, 225.8, 217.7, 216.9, 195.6, 227.4, 222.0, 207.5, 204.0, 219.6, 219.8, 211.3, 211.7, 213.0, 214.0, 221.6, 210.4, 210.2, 209.0, 216.7, 203.2, 214.4, 218.5, 228.6, 216.5, 223.6]
