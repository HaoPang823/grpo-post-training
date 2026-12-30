# 30B DSpark V3 draft-overlap GPU run (2026-12-30)

Branch `HaoPang823/vime` `speculative/draft-overlap-gpu` @ `7520fa8` (on top of V2 `af03257c`).
Qwen3-30B-A3B + DSpark k=3, 8xH20 (actor 4 / rollout 4, TP4), 2048 non-thinking, 32x8, global batch 256.
Draft collect/train/publish every round (1/1/1), `--draft-save-interval 100 --save-interval 100`.
Only 2 rollouts per case (user constraint). vLLM V2 runner `83c078d95` instrumented with
`scripts/instrument_draft_gpu.py`, then restored with `--undo` after the run.

Cases: `serial` = overlap 0 / prefetch 0 / events 0; `overlap` = overlap 1 / prefetch 1 / events 32.

## Per-round metrics (seconds)

| case | round | step_time | rollout | actor_train | update_w | collect | train | prepare | target_send | join_wait | draft_send |
|---|---|---|---|---|---|---|---|---|---|---|---|
| serial | 0 | 153.96 | 45.89 | 80.72 | 5.05 | 2.35 | 6.95 | 2.26 | 3.92 | - | 0.31 |
| serial | 1 | 138.16 | 44.90 | 60.61 | 4.34 | 1.55 | 1.51 | 1.67 | 3.98 | - | 0.22 |
| overlap | 0 | 159.03 | 45.55 | 85.38 | 4.64 | 2.99 | 6.58 | 1.16 | 10.45 | 0.28 | 0.45 |
| overlap | 1 | 133.32 | 44.73 | 61.27 | 11.32 | 1.59 | 1.52 | 2.28 | 3.93 | - | 0.16 |

Rollout 1 is the forced last-round save, so it uses the serial path in both cases (overlap is not
active). Only rollout 0 of the overlap case exercises the new code.

## Draft-overlap finding

- Draft lane on rollout 0: collect 2.99 + train 6.58 + prepare 1.16 = **10.73 s**.
- `join_wait` after target publish = **0.278 s**, i.e. 97.4% of the draft lane is scheduled under target send.
- However target send itself stretched from ~3.9 s (serial round 0 / both round 1s / overlap startup) to
  **10.45 s**, a +6.5 s (+167%) regression under overlap. This is the contention the patch doc warns about.
- Net publication cost: serial 3.92 + lane 11.56 + draft_send 0.31 = **15.79 s**;
  overlap 10.45 + join 0.28 + draft_send 0.45 = **11.18 s**. Real saving ~4.6 s, not ~11 s.
- `step_time` cannot settle the end-to-end win from this run: the overlap sample is rollout 0, where
  actor_train was 85.4 s vs 80.7 s for serial (first-step optimizer warm-up noise), so step_time is +5 s
  despite the publication saving.

Likely causes to check next: rank-0 Python/GIL pressure during `collect` (Ray object resolution) or CUDA
stream contention slowing NCCL send. Options: overlap train/prepare only (keep collect serial), move collect
off the send thread, or pin/relax the draft thread during target send.

## Draft training health

Rollout-0 overlap draft train: 10 optimizer steps, loss 0.3695, top1 0.716, grad_norm 0.804,
valid_tokens 40320, draft-internal accept_rate 0.690, expected accept length 4.94, ce 0.467, tv 0.120.
Online rollout accept rate 0.642 (overlap) vs 0.648 (serial); accept length 2.92 vs 2.94. No degradation.

## vLLM VIME_EVENT (overlap case, DSpark only)

267 unique sampled engine steps (every 32), deduplicated across 4 TP ranks.

| kind | n | target_ms | gap_ms | propose_ms | total_ms | propose share |
|---|---|---|---|---|---|---|
| verify | 257 | 8.159 | 0.838 | 1.055 | 10.052 | 10.5% |
| prefill_or_mixed | 10 | 8.767 | 0.878 | 1.103 | 10.748 | 10.3% |

- No `decode` samples: every sampled step had drafts (verify).
- In verify, propose + gap overhead is 1.89 ms, **23.2%** of target execution. Per accepted token
  (accept length 2.93): 10.05 / 2.93 = **3.43 ms**.
- A non-speculative baseline with the same event probes was NOT run (2-round limit), so the true
  speedup ratio and where it falls short cannot be computed from this run. That needs one more
  2-round baseline job with `VIME_DRAFT_EVENTS=32`.

## Caveats

- 2 rollouts only: one overlap sample, one save round. Treat overlap numbers as directional.
- Serial control had events disabled as the doc requests; event sampling overhead is asynchronous and small.
- `--draft-save-interval 100` with no `--draft-checkpoint-path` makes Draft save a no-op; the Actor still
  forced a save on the last round (hence the long round-1 tail).
- vLLM instrumentation was undone after the run; no probe remains in the installed runner.

## Files

- `logs/serial.log.gz.part*`, `logs/overlap.log.gz.part*` (40000-byte gzip parts; concatenate then gunzip)
- `logs/run_overlap.log`
- `metrics.csv`, `vllm_events.csv`
- `scripts/run_overlap.sh`
