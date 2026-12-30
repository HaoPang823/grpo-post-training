# 30B DSpark cross experiment: separate log-prob forward vs in-train collection (2026-12-30)

Qwen3-30B-A3B + DSpark k=3, 8xH20 (actor 4 / rollout 4), 2048 non-thinking, 32x8, global batch 256.
Identical to the collection ablation config, except:

- `legacy`: `VIME_DRAFT_COLLECT_IN_TRAIN=0` - features come from a separate `compute_log_prob` forward pass (`perf/log_probs_time`)
- `current`: `VIME_DRAFT_COLLECT_IN_TRAIN=1` - features are collected inside the training forward, no separate pass
- 2 rollouts per case, feature collection `full` every rollout, no draft train/publish, no checkpoint saving
- section timers enabled (`VIME_ACTOR_SECTION_TIMERS=1`); torch profiler disabled (an earlier run's full-step traces were ~2 GB/rank)

## Section timings (seconds)

| case | step | actor_fb | actor_optim | log_probs | ref_log_probs | actor_train | train_time | step_time |
|---|---|---|---|---|---|---|---|---|
| legacy | 0 | 45.23 | 36.99 | 9.48 | 17.96 | 82.24 | 113.26 | 164.21 |
| legacy | 1 | 41.98 | 18.74 | 10.56 | 11.50 | 60.74 | 85.52 | 139.25 |
| current | 0 | 46.42 | 33.25 | - | 18.83 | 79.69 | 102.08 | 155.00 |
| current | 1 | 42.67 | 18.56 | - | 11.53 | 61.25 | 75.53 | 129.53 |

## Conclusions

1. At steady state (step 1): `actor_fb` 41.98 vs 42.67 s, `actor_optim` 18.74 vs 18.56 s, `actor_train` 60.74 vs 61.25 s. In-train collection costs < 1 s; there is no regression from folding collection into the training forward.
2. Legacy additionally pays a separate `log_probs` pass of 10.56 s. Total `train_time` is 85.52 s (legacy) vs 75.53 s (current), i.e. current is ~10 s (~12%) faster end to end.
3. The earlier 80-86 s `actor_train` figures were first-rollout numbers. On step 0 `actor_optim` is 33-37 s versus 18.6 s at steady state, because the CPU-offloaded optimizer allocates/initializes state on the first step. The 1-rollout-per-run ablation therefore measured the warm-up step in every mode, which is why all four collection modes looked equally slow.
4. Rollout is unchanged across cases (45.0-46.1 s, 1923-2052 tok/GPU/s, accept rate 0.643-0.655), so the difference is entirely in the training step.

## Profiler note

The earlier profiled legacy run wrote full-step chrome traces (~2 GB per rank, 8 GB total; not uploaded) plus `key_averages` tables, included under `prof_txt/`. On rank 0 step 0 the top self-CUDA entries were: `record_param_comms` 11.88 s (26.4%), `nccl:all_to_all` 8.33 s (18.5%), `_GroupedLinearBackward` 7.49 s (16.6%), `CheckpointFunction` 5.43 s (12.1%), `_GroupedLinear` 4.36 s (9.7%). These are indicative only: the profiled run was a step-0 legacy run and profiling itself adds overhead.

## Files

- `logs/legacy.log.gz.part*`, `logs/current.log.gz.part*` - raw training logs (gzip, 40000-byte parts; concatenate then gunzip)
- `logs/run_cross.log` - driver log
- `metrics.csv` - numbers above
- `scripts/run_cross.sh` - exact launcher
- `prof_txt/legacy_r1_s0_rank{0..3}.txt` - profiler key_averages tables from the earlier profiled run
