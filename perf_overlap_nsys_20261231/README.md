# VIME 30B DSpark V3 overlap — Nsight Systems capture (2026-12-31)

Experiment: 8×H20, Qwen3-30B-A3B + DSpark (k=3), 2048 non-thinking, 32×8,
global batch 256, actor TP4/EP4, engine TP4, CPU optimizer offload,
`--update-weight-mode full --update-weight-transport nccl`.

- Branch: `HaoPang823/vime` `speculative/draft-overlap-gpu` @ `5bd14c92`
  (base `7520fa87`) + `vime-draft-nsys.patch` (identical to 5bd14c92 changes).
- Runner: `scripts/run_nsys.sh`, only `overlap` case, `ROUNDS=3`,
  `VIME_NSYS_VERSION=3` (capture the publish of weight version 3, which is
  the end of rollout 1 / start of rollout 2).
- Run window: 2026-12-31 02:48:56 UTC – 03:05:33 UTC (rc=0).
- Captured report: `nsys/overlap/draft_1688935.nsys-rep` (actor rank 0,
  `nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop`).
- SQLite export: `analysis/draft_trace.sqlite` (4.78 MB, `nsys export --type sqlite`).

## Files

| Path | Description |
| --- | --- |
| `logs/overlap.log` | Full 3-round training log (gzip + 40 KB parts) |
| `logs/run_nsys.log` | Runner stdout/stderr |
| `logs/nohup.out` | nohup launcher output |
| `nsys/overlap/draft_1688935.nsys-rep` | Raw Nsight Systems report (gzip + 40 KB parts) |
| `analysis/draft_trace.sqlite` | SQLite export of the report (gzip + 40 KB parts) |
| `analysis/draft_trace_analysis.txt` | Output of upstream `scripts/draft_trace.py` |
| `analysis/extra_analysis.txt` | Output of extended `analyze_trace.py` (stages, overlap, sync/malloc/memcpy, per-step) |
| `analysis/nsys_export.log` | `nsys export` log |
| `analysis/analyze_trace.py` | Extended trace analyzer (stdlib only) |
| `analysis/timeline_target.svg` | Full target_send window timeline |
| `analysis/timeline_target_train_zoom.svg` | Zoom on draft train window |
| `scripts/run_nsys.sh` | Runner script used for this capture |
| `scripts/vime-draft-nsys.patch` | Diagnostic patch applied to base 7520fa87 |

## Reassembling gzip parts

Files stored as `*.gz.partNNN` are 40000-byte chunks of one gzip stream.
Concatenate in numeric order, then gunzip:

```bash
cat overlap.log.gz.part* > overlap.log.gz && gunzip overlap.log.gz
cat draft_trace.sqlite.gz.part* > draft_trace.sqlite.gz && gunzip draft_trace.sqlite.gz
cat draft_1688935.nsys-rep.gz.part* > draft_1688935.nsys-rep.gz && gunzip draft_1688935.nsys-rep.gz
```

The `.nsys-rep` can be opened directly with Nsight Systems 2025.3.2, or
re-exported to SQLite with:

```bash
nsys export --type sqlite --output draft_trace.sqlite draft_1688935.nsys-rep
```

## Notes

- The first analysis pass output in `analysis/` is preliminary; a follow-up
  pass with corrected per-step segmentation will update `extra_analysis.txt`
  and the SVGs.
- Only actor rank 0 was profiled; rollout engines were not profiled.
- `VIME_NSYS_VERSION=3` captures the publish of version 3 (rollout 1's
  target+draft publish, overlapped with rollout 2's draft collect/train/prepare).
