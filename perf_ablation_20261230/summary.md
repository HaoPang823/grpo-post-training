# 30B DSpark feature-collection ablation (2026-12-30)

Qwen3-30B-A3B + DSpark k=3, 8xH20 (actor 4 / rollout 4), 2048 non-thinking, 32x8, 256 global batch.
Same as bench30b dspark except:

- `VIME_DRAFT_ABLATION` selects collection behaviour: none | hook | hook_gather | full
- no actor/draft checkpoint saving; draft train/publish disabled (`--draft-train-interval 100000 --draft-publish-interval 100000`), collection every round
- 1 round per run, 2 independent replicates (r1, r2)

## Results (`perf/actor_train_time`, seconds)

| mode | r1 | r2 | mean |
|---|---|---|---|
| none | 84.04 | 83.63 | 83.84 |
| hook | 82.40 | 85.61 | 84.00 |
| hook_gather | 82.15 | 85.37 | 83.76 |
| full | 86.38 | 80.55 | 83.47 |

## Conclusion

- Hook registration, TP all-gather and payload packaging add no measurable cost: the four modes' 2-run means differ by <0.7 s (<1%), well inside the 3-6 s run-to-run spread.
- `draft_collect_time` is 2.3-3.0 s in every mode (Ray RPC/queue baseline), independent of mode.
- Therefore the earlier 30B DSpark in-train collection regression cannot be attributed to feature collection itself.

## Caveat

Each run uses a fresh rollout, so response length/truncation differ; that is the dominant residual noise. `none` was the most stable (0.4 s spread), `full` varied 80.6-86.4 s across replicates.
