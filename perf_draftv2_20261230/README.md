# VIME draft-v2 perf check (2026-12-30)

Source branch: `HaoPang823/vime` @ `speculative/draft-v2-perf` (commit `af03257c`,
parent `46fc6323` = PR651). Two features:

1. **No extra Actor log-prob forward** — external Draft features are captured inside the
   Actor training forward (`DraftFeatureCollector.forward`), so the separate
   `perf/log_probs_time` pass is removed.
2. **No duplicate draft checkpoint write** — `draft_latest.pt` is hard-linked to the newest
   `draft_round_*.pt` via `os.link`, so only one full copy is written per round.

Ported onto the server `vime.focus3` build: `actor.py` / `model.py` / `feature_collector.py`
replaced with the branch tip; `draft_trainer.py` got only the two save/collect hunks (kept the
focus build's lm_head ownership fail-fast).

## Experiments

| tag | GPUs | target | draft | rollout len | rounds |
|-----|------|--------|-------|-------------|--------|
| `4b_dspark_2r` | 4 (actor 2 + rollout 2, TP2) | Qwen3-4B | dspark (k=7) | 4096 | 2 |
| `4b_eagle3_2r` | 4 | Qwen3-4B | eagle3 (k=3) | 4096 | 2 |
| `30b_dspark_2r` | 8 (actor 4 + rollout 4, TP4) | Qwen3-30B-A3B | DSpark preview (k=3) | 2048 | 2 |
| `30b_eagle3_2r` | 8 | Qwen3-30B-A3B | AngelSlim a3B eagle3 (k=3) | 2048 | 2 |

Actor **and** draft checkpoint saving enabled for this test. The 4B runs dropped
`--get-mismatch-metrics` / custom-TIS so `can_reuse_log_probs_in_loss` holds (the feature gate);
30B config is identical to the prior 8-GPU runs.

## Results (`metrics/comparison.csv`)

`prior` = same config on the pre-patch code (historical host logs).

| exp | step | log_probs (prior) | step_time prior→new | train prior→new | draft_save prior→new |
|-----|------|-------------------|---------------------|-----------------|----------------------|
| 4B DSpark | 0 | 21.5s (gone) | 143.9 → 129.3s | 91.7 → 74.2s | 24.5 → 11.8s |
| 4B EAGLE3 | 0 | 22.0s (gone) | 158.4 → 133.9s | 93.7 → 70.1s | 9.1 → 4.5s |
| 30B EAGLE3 | 0 | 9.6s (gone) | 185.8 → 164.1s | 124.2 → 106.6s | n/a → 3.2s |
| 30B DSpark | 0 | 9.6s (gone) | 164.7 → 171.4s | 111.6 → 120.3s | n/a → 9.4s |

- `perf/log_probs_time` disappears in all 4 runs — feature engaged.
- Draft save ~halved on 4B; `draft_latest.pt` shares the newest round's inode (link count 2).
- 4B DSpark/EAGLE3 and 30B EAGLE3 step_time drop 10–15%; **30B DSpark regresses ~4%** — the
  in-train capture raises `actor_train_time` by more than the removed 9.6s forward.
- Round-1 step_time is inflated by the newly-enabled Actor save (`perf/save_model_time`
  ~6s at 4B, 169–187s at 30B). Compare round 0 or `train_time` for step cost.

## Layout
- `metrics/comparison.csv` — prior vs new per step.
- `summary.md` — findings + caveats.
- `scripts/run_all.sh` — the 4-experiment driver; `scripts/parse.py` — perf parser.
- `logs/driver.log` — stage log; `logs/archive/*.part*` — gzipped per-experiment logs, split
  into 40 KB parts (proxy PUT body limit). Reassemble with `logs/archive/reassemble.ps1`
  (Windows) or `reassemble.sh` (bash): `cat *.part???` per experiment, then `gunzip`.
