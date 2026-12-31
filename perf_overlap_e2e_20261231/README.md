# VIME 30B DSpark draft-overlap e2e (2026-12-31)

Branch `HaoPang823/vime` `speculative/draft-overlap-e2e` @ `db615a33`
("[Speculative] Add local draft early collect and e2e overlap path"), parent
`5bd14c92` (nsys diagnostics) / `7520fa87` (V3 overlap).

Config: Qwen3-30B-A3B + DSpark k=3, 8xH20 (actor 4 / rollout 4, TP4/EP4),
2048 non-thinking, 32x8, global batch 256, CPU optimizer offload,
`--update-weight-mode full --update-weight-transport nccl`.
Run: 3 rollouts, 2026-12-31 07:26:31–07:42:44 UTC, job rc=0.

## Files

| Path | Description |
| --- | --- |
| `summary.md` | Results, comparison vs V3 baseline, caveats |
| `metrics.csv` | Per-round metrics |
| `logs/run_e2e.log` | Full runner + job log (gzip + 40 KB parts) |
| `logs/job.log` | Ray job log (gzip + 40 KB parts) |
| `scripts/run_e2e.sh` | Wrapper used to start Ray head and run the upstream e2e script with `ROUNDS=3` |
| `scripts/commit_db615a33.patch` | New commit patch applied on top of `5bd14c92` |

## Reassembling gzip parts

```bash
cat run_e2e.log.gz.part* > run_e2e.log.gz && gunzip run_e2e.log.gz
cat job.log.gz.part* > job.log.gz && gunzip job.log.gz
```

Parts are 40000-byte chunks of one gzip stream; concatenate in numeric order.
