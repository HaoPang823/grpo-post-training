# non-thinking 4-GPU 30-round comparison (DSpark / EAGLE3 / baseline)

Qwen3-4B GRPO post-training with online external draft training, **non-thinking mode**
(`enable_thinking: false`), on 4 GPUs per run (actor 2 + rollout 2, vLLM TP=2).

| Experiment | GPUs | Wall time (UTC) | Rounds | Draft steps |
|---|---|---|---|---|
| DSpark | 0-3 | 2026-12-22 02:31:36 → 04:17:45 | 30 | 30 |
| EAGLE3 | 4-7 | 2026-12-22 02:31:56 → 04:07:13 | 30 | 30 |
| Baseline (no spec decoding) | 0-3 | 2026-12-22 04:18:09 → 05:51:10 | 30 | — |

DSpark and EAGLE3 ran in parallel on the 8-GPU host; baseline started after both finished.

## Files

- `summary.md` — configuration and aggregate results.
- `nonthink_g4_30r_metrics.csv` — per-round metrics for all three runs (61 columns × 90 rows).
- `logs/*.full.log` — complete stdout/stderr of each run (Ray job logs included).
- `tb/<run>/events.out.tfevents.*` — TensorBoard event files for each run.
- `scripts/` — exact launcher scripts used.

Notes:
- `dspark` / `eagle3` logs end with Ray `Job ... succeeded`, but the shell wrapper's final
  `finished rc=` line is absent and `rc=2` was reported: the launcher script was edited
  while the containers were still running (bind mount), which made bash mis-parse the tail
  of the file (`unexpected EOF`). All 30 rounds and all 30 draft training steps completed;
  the non-zero exit code is an artifact of that live edit, not a training failure.
- `baseline` finished normally with `rc=0`.
- Draft checkpoints (~100–300 GB) are not included in this repository.
