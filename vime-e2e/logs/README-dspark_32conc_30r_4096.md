# DSpark 30-round full log (2026-12-14)

The full log is split into 64 parts because the upload proxy rejects request bodies >= ~100 KB.

Reassemble (Linux):
```
cat dspark_32conc_30r_4096.full.log.part?? > dspark_32conc_30r_4096.full.log
```
Windows:
```
copy /b part01+part02+...+part64 dspark_32conc_30r_4096.full.log
```

- Original size: 4,181,903 bytes
- SHA256: d219341620e8301f4634b507ae3eda1b1d267d259de08a4d0e78041a43e035cc
- Parts: 64 (65536 bytes each; last part 53,135 bytes)
- Source on server: `/home/p30088929/work/bench/dspark_32conc_30r_4096.full.log`
- Run config: 4 GPUs (actor=2, rollout=2, engine TP=2), num_rollout=30, rollout-batch=32, max response len=4096, DSpark 7 spec tokens, finished `rc=0`
- Final draft training (draft_version=30): accept_rate=0.6545, expected_accept_length=4.1712
- 30 `External Draft training` records are present, draft_version 1..30.