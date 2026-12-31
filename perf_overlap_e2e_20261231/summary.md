# 30B DSpark draft-overlap e2e (2026-12-31)

Branch `HaoPang823/vime` `speculative/draft-overlap-e2e` @ `db615a33`
("[Speculative] Add local draft early collect and e2e overlap path"), parent
`5bd14c92` (nsys diagnostics) / `7520fa87` (V3 overlap).
Qwen3-30B-A3B + DSpark k=3, 8xH20 (actor 4 / rollout 4, TP4/EP4), 2048 non-thinking,
32x8, global batch 256, CPU optimizer offload, `--update-weight-mode full --update-weight-transport nccl`.
Runner: `scripts/run_e2e.sh` -> upstream `scripts/run-qwen3-30B-dspark-e2e.sh` with `ROUNDS=3`.
Run window: 2026-12-31 07:26:31 UTC – 07:42:44 UTC, job rc=0.
Note: `5bd14c92` nsys capture/NVTX/VIME_SEND_TIMERS instrumentation is removed in `db615a33`,
so overlap stage `target_send`/`join_wait`/`draft_send` are not logged; the publish cost is
measured by `Timer update_weights` and `perf/update_weights_time`.

## Per-round metrics (seconds)

| round | step_time | rollout | actor_train | update_weights | draft collect | draft train | draft prepare | accept_rate | accept_len |
|---|---|---|---|---|---|---|---|---|---|
| 0 (overlap) | 156.709 | 46.318 | 84.659 | 5.215 (initial sync) | 0.00004 | 8.425 | 0.00124 | 0.6456 | 2.9356 |
| 1 (overlap) | 134.549 | 45.338 | 62.089 | 9.528 (round 0 publish) | 0.00004 | 1.775 | 0.00143 | 0.6590 | 2.9760 |
| 2 (save/serial) | 131.452 | 46.317 | 62.097 | 4.230 (round 1 publish) | 2.518 | 1.523 | 3.398 | 0.6619 | 2.9850 |

Round 2 (last rollout, save round) uses the serial path: after actor train it runs
collect 2.518 + train 1.523 + prepare 3.398, then `save_model` 174.2 s, then serial
`update_weights` 4.7 s. Round 2's own publish is not part of its `step_time`.

## Comparison vs V3 overlap baseline (5bd14c92 nsys run, same config)

| round | metric | V3 5bd14c92 | new db615a33 | delta |
|---|---|---|---|---|
| 0 | step_time | 158.475 | 156.709 | -1.77 s |
| 0 | actor_train | 84.083 | 84.659 | +0.58 s |
| 0 | publish (`update_weights`) | 12.68 (target_send 11.71 + draft 0.27) | 9.53 | -3.15 s |
| 0 | draft collect / train / prepare | 3.930 / 6.760 / 1.577 | 0.00004 / 8.425 / 0.001 | collect & prepare hidden |
| 1 | step_time | 142.891 | 134.549 | -8.34 s (-5.8%) |
| 1 | rollout | 45.703 | 45.338 | -0.37 s |
| 1 | actor_train | 65.054 | 62.089 | -2.97 s |
| 1 | publish (`update_weights`) | 16.66 timer (target_send 7.54 + draft_send 0.17; timer includes nsys capture overhead) | 4.23 | -3.3 s vs target_send+draft_send |
| 1 | draft collect / train / prepare | 2.802 / 1.973 / 1.912 | 0.00004 / 1.775 / 0.001 | collect & prepare hidden |
| 2 | step_time | 145.156 | 131.452 | -13.70 s |
| 2 | actor_train | 64.336 | 62.097 | -2.24 s |
| 2 | draft collect / train / prepare | 2.370 / 1.520 / 3.265 | 2.518 / 1.523 / 3.398 | same (serial path) |
| 2 | save_model | 168.9 | 174.2 | +5.3 s |

Against the earlier non-nsys V3 overlap run (`7520fa87`, 2026-12-30, round 0 overlap):
step_time 159.03 -> 156.71 (-2.3 s), publish 11.18 (target 10.45 + join 0.28 + draft 0.45)
-> 9.53 (-1.65 s), actor_train 85.38 -> 84.66.

## What changed in db615a33 and what the numbers show

- Target head/embedding staging and rank-0 draft samples now happen locally during Actor
  training (`local_draft=True`): overlap rounds report draft collect ~0 and draft train is
  charged inside the publish window (round 1: 1.78 s inside 4.23 s `update_weights`).
- Draft publish snapshot is device-resident (`prepare_publish_snapshot(device=cuda)`):
  prepare drops from 1.91 s to 0.001 s on overlap rounds (serial round still 3.40 s).
- Rank-0 job path now syncs only the current stream per bucket (`sync_bucket_stream_only`)
  after one initial `torch.cuda.synchronize()`, instead of device-wide sync per bucket.
- Result: steady-state overlap publish (round 1) 4.23 s vs 7.71 s target+draft publish
  before (-45%), and step_time 134.55 s vs 142.89 s (-5.8%).
- Rollout and acceptance quality unchanged: accept_len 2.936/2.976/2.985 vs
  2.941/2.969/2.999; response_len_mean 1388/1465/1472 vs 1389/1459/1480.
- Draft training health (round 2 serial, only round logging the full result because
  `Draft overlap rollout=...` logger line was removed in db615a33): loss 0.4693, top1 0.6169,
  accept_rate 0.6006, expected_accept_length 3.957, grad_norm 0.865, optimizer_steps 30
  (vs prior 0.4629 / 0.6226 / 0.6014 / 4.043 / 1.208 / 30) - comparable.

## Caveats

- Only 3 rollouts; round 0 includes first-step warm-up (draft train 8.43 s), round 2 is the
  forced save round (serial path, 174 s save).
- No nsys capture in this run; overlap breakdown is inferred from `update_weights` timer and
  draft stage timings.
- `perf/update_weights_time` in perf line N is the publish before rollout N (initial sync for
  round 0, round N-1 publish for rounds 1/2).
