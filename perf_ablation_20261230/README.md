# perf_ablation_20261230

30B DSpark feature-collection ablation data. See `summary.md` for setup, results and conclusion; `metrics.csv` for per-run numbers.

## Layout

- `summary.md` — one-page conclusion
- `metrics.csv` — per-run metrics (`perf/actor_train_time`, rollout, accept rate, `draft_collect_time`)
- `scripts/run_ablation.sh`, `scripts/run_ablation_r2.sh` — exact launchers (r1 / r2 replicates)
- `logs/` — raw training logs, gzip-compressed and split into 40000-byte parts

## Reassembling logs

Each log is stored as `<name>.log.gz.part001`, `<name>.log.gz.part002`, ... Concatenate the parts in order, then decompress.

bash:

```bash
cat full_r1.log.gz.part* > full_r1.log.gz
gunzip full_r1.log.gz
```

PowerShell:

```powershell
$parts = Get-ChildItem full_r1.log.gz.part* | Sort-Object Name
$out = [IO.File]::Create("$PWD\full_r1.log.gz")
foreach ($p in $parts) { $in = [IO.File]::OpenRead($p.FullName); $in.CopyTo($out); $in.Close() }
$out.Close()
```

Logs contain the periodic `perf/...` dictionaries; `grep 'perf/' full_r1.log` after decompression.
