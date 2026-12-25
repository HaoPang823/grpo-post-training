# Qwen3-30B-A3B 8xH20 baseline vs DSpark (no score-centering)

Run date: 2026-12-24 (UTC). Container `vime-30b-8gpu`, image `vllm/vime:focus-b6d7d046`.
Actor 4 GPUs + rollout 4 GPUs, TP4/EP4, non-thinking, no checkpoints saved.

## 1. Main result: 2048 response length, 30 rounds

| metric | baseline | dspark | delta |
|---|---|---|---|
| step_time | 179.37 s | 147.90 s | **1.213x** |
| rollout_time | 93.27 s | 46.03 s | 2.026x |
| train_wait_time | 99.52 s | 58.86 s | -40.9% |
| train_time | 79.85 s | 89.05 s | +9.20 s |
| ref_log_probs_time | 12.95 s | 12.02 s | -0.93 s |
| log_probs_time | n/a s | 10.07 s | - |
| actor_train_time | 66.22 s | 64.11 s | -2.11 s |
| tokens_per_gpu_per_s | 986.1 | 2048.4 | 2.077x |
| spec_accept_rate | - | 0.666 | - |
| spec_accept_length | - | 3.00 | - |
| response_len_mean | 1437 | 1472 | - |

Step speedup = 1.213x (DSpark 17.5% faster per round).

## 2. 4096 smoke: 3 rounds (decision run)

| metric | baseline | dspark | delta |
|---|---|---|---|
| step_time | 222.22 s | 197.04 s | **1.128x** |
| rollout_time | 120.53 s | 58.47 s | 2.061x |
| train_wait_time | 126.71 s | 79.70 s | -37.1% |
| train_time | 95.51 s | 117.34 s | +21.83 s |
| ref_log_probs_time | 16.37 s | 15.93 s | -0.43 s |
| log_probs_time | n/a s | 11.93 s | - |
| actor_train_time | 78.45 s | 86.27 s | +7.82 s |
| tokens_per_gpu_per_s | 922.7 | 1922.2 | 2.083x |
| spec_accept_rate | - | 0.657 | - |
| spec_accept_length | - | 2.97 | - |
| response_len_mean | 1738 | 1756 | - |

Rollout speedup is still ~2.06x, but DSpark training-side overhead grows with sequence length, so the step-level gain drops to 1.128x. The scheduler's 1.15x threshold therefore fell back to 2048.

## 3. Before/after removing score-centering (30 rounds, 2048)

| | baseline step | dspark step | step speedup | baseline rollout | dspark rollout |
|---|---|---|---|---|---|
| with score-centering (2026-12-23) | 196.68 s | 217.44 s | 0.9045x | 111.36 s | 114.06 s |
| without score-centering (2026-12-24) | 179.37 s | 147.90 s | 1.2128x | 93.27 s | 46.03 s |

DSpark flips from ~10.5% slower to ~21.3% faster. Removing score-centering removes the GIL-bound client-side top-k logprob decode tail (~9 MB/response) that hid the spec-decoding gain.

## 4. Why 4096 speedup is lower than 2048

Rollout-only speedup is the same (~2.0x at both lengths), but training-side overhead grows faster:

| | 2048 | 4096 |
|---|---|---|
| baseline->dspark train_time overhead | +9.2 s | +21.8 s |
| non-rollout wait overhead (draft collect/train) | +6.6 s | +15.1 s |
| rollout time saved | 47.2 s | 62.1 s |
| net step advantage | 31.5 s | 25.2 s |

Longer responses mean more actor/target forward tokens, an extra `log_probs` pass, and more draft collection/training per round. At 4096 the extra 22s + 15s overhead largely cancels the extra rollout savings. The 4096 smoke is only 3 rounds, so treat it as low-confidence.

## 5. Wall clock

| phase | wall |
|---|---|
| 4096 smoke (baseline 3 + dspark 3) | 16:38:51 -> 17:14:55 UTC (36m04s) |
| 2048 30+30 | 17:16:59 -> 20:14:43 UTC (2h57m44s) |

## Files
- `metrics/metrics_baseline_2048_30r.csv`, `metrics/metrics_dspark_2048_30r.csv` — per-round metrics
- `metrics/metrics_baseline_4096_3r.csv`, `metrics/metrics_dspark_4096_3r.csv` — 4096 smoke per-round
- `metrics/metrics_compare.csv` — side-by-side summary
- `metrics/metrics_*_2048_30r_sc.csv` — 2026-12-23 score-centering per-round data, for the before/after table
- `logs/*.log.gz.partNNN` — gzipped + 64 KB split full logs; use `logs/reassemble.sh` / `reassemble.ps1`
- `logs/auto_nosc_decision.txt`, `logs/auto_nosc_schedule.log` — scheduler decision trace
- `scripts/` — exact run scripts
