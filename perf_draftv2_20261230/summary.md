# Draft-v2 perf check (speculative/draft-v2-perf)

Branch commit `af03257c` (parent `46fc6323`, PR651), ported onto server `vime.focus3`:
- actor.py / model.py / feature_collector.py: replaced with branch tip.
- draft_trainer.py: focus version + 2 hunks (`_atomic_torch_save(..., link_from=...)`, hard-link latest checkpoint).

4 experiments, 2 rounds each, actor+draft saving enabled, run 2026-12-30 04:16-05:14 UTC.
"prior" = same config on the pre-patch code (historical logs on the host).

## Findings

1. **Extra Actor log-prob forward eliminated everywhere.** `perf/log_probs_time` is now
   absent in all 4 runs (prior: 21.5/16.6 s at 4B, 9.6 s at 30B per step). Draft features
   are captured inside the Actor training forward instead.
2. **Draft checkpoint save ~halved** (hard-link dedup). 4B DSpark 24.5/31.8 s -> 11.8/14.7 s;
   4B EAGLE3 9.1/10.3 s -> 4.5/5.5 s. `draft_latest.pt` shares the inode of the newest
   `draft_round_*.pt` (link count 2) - verified with `ls -li`. 30B had no prior draft save,
   so no before/after; new values 9.4/9.9 s (DSpark), 3.2/4.2 s (EAGLE3).
3. **step_time** (round 0 is clean; round 1 includes the newly-enabled Actor save):
   - 4B DSpark 143.9 -> 129.3 s (-10%), train 91.7 -> 74.2 s.
   - 4B EAGLE3 158.4 -> 133.9 s (-15%), train 93.7 -> 70.1 s.
   - 30B EAGLE3 185.8 -> 164.1 s (-12%), train 124.2 -> 106.6 s.
   - 30B DSpark 164.7 -> 171.4 s (+4%): the in-train capture raised actor_train_time
     (79.7 -> 94.3 s) by more than the removed forward (9.6 s), so no net win here.

## Caveats
- Round-1 step_time is inflated by `perf/save_model_time` (Actor checkpoint, enabled for this
  test): ~6 s at 4B, 169-187 s at 30B. Compare round 0, or train_time, for step cost.
- The 4B runs dropped `--get-mismatch-metrics` / custom-TIS (required so
  `can_reuse_log_probs_in_loss` holds and the feature engages); other params match the
  previous 4-GPU 4B runs. 30B config is identical to the previous 8-GPU runs.
- Checkpoints were deleted after timing; logs/CSV/scripts kept.
