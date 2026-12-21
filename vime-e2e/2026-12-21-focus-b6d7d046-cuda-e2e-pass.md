# Focus b6d7d046 CUDA External Draft E2E — PASS

- Date: 2026-12-21
- Repo: `HaoPang823/vime`
- Branch: `speculative/focus-external-draft`
- Commit: `b6d7d0469734e25af5d4acd34e6db654a9caa377`
- PR branch `speculative/unify-external-draft-training-main` untouched (still `2029cadb`).
- Hardware: 8 x NVIDIA H20 (actor 4 + rollout 4)
- Test: `tests/test_qwen3_4B_external_draft.py cuda {dspark,eagle3}`

## Result table

| Algorithm | Config | Result |
|---|---|---|
| DSpark | 8 GPU, train TP=4, engine TP=4, window=512, cap=1024 | PASS (rc=0) |
| EAGLE3 | 8 GPU, train TP=4, engine TP=4, window=512, cap=1024 | PASS (rc=0) |

No `NotImplementedError ... rotary_embedding ... Meta tensors` and no
`Invalid FlexAttention decode kernel options` in either job log.

## Image

- Tag: `vllm/vime:focus-b6d7d046`
- Digest: `sha256:6f4a4d837d83b3f8b307e7f29d35467d4720f7b2c9ba0ef0389545aa890c1f9d`
- Base lineage: same base digest as the canonical Dockerfile
  (`vllm/vllm-openai@sha256:cb12c301...`), i.e. the cached `vllm/vime:latest`
  (`sha256:40f3ad...`, built 2026-11-09) with the exact Dockerfile patch step re-applied.

**Build caveat (important):** a full `docker build` from `docker/Dockerfile`
was not possible on this host: no DNS, base image not cached, no buildx.
The image was produced with a derived Dockerfile:

```
FROM vllm/vime:latest
COPY vllm-dflash-draft-reload.patch /tmp/vllm-dflash-draft-reload.patch
RUN cd $(python3 -c "import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))") \
    && git apply -v /tmp/vllm-dflash-draft-reload.patch
```

Patch md5 `86a2a78357f26c9f040dd8ffbdc6f2a0` is identical to the one in
`b6d7d046` (`docker/patch/latest/vllm-dflash-draft-reload.patch`).
The build applied it cleanly (`Applied patch vllm/model_executor/models/qwen3_dflash.py cleanly`).

## Patch verification inside the image

```
grep -c _rebind_derived_buffer .../vllm/model_executor/models/qwen3_dflash.py  -> 4
grep -c _rebind_module_alias  .../vllm/model_executor/models/qwen3_dflash.py  -> 3
```

## Effective command-line flags (confirmed from job.log)

```
--tensor-model-parallel-size 4
--rollout-num-gpus-per-engine 4
--vllm-max-model-len 4096
--draft-hidden-window-tokens 512        # CUDA default in b6d7d046
--draft-max-tokens-per-rollout-per-dp 1024   # raised from 256 for this run
```

DSpark: `--vllm-gpu-memory-utilization 0.4`, `num_speculative_tokens=7`
EAGLE3: `--vllm-gpu-memory-utilization 0.6`, `num_speculative_tokens=3`, `--draft-feature-layer-ids 1,17,32`

NPU config was not touched (still window=64).

## Key metrics

### DSpark (3 rollouts / 3 draft versions)
- Rollout spec_accept_length: 3.561, 2.554, 3.651
- Draft training accept_rate: 0.658, 0.553, 0.617; expected_accept_length: 4.432, 3.470, 4.011
- loss: 0.444, 0.618, 0.524; top1_accuracy: 0.661, 0.565, 0.607

### EAGLE3 (3 rollouts / 3 draft versions)
- Rollout spec_accept_length: 1.932, 1.469, 2.007
- Draft training loss: 1.917, 1.801, 1.828; top1_accuracy: 0.557, 0.549, 0.524
- valid_tokens per draft step: 510

## Log paths (server)

- `/home/p30088929/work/e2e_focus/dspark-cuda-draft-smoke-output/job.log`
- `/home/p30088929/work/e2e_focus/eagle3-cuda-draft-smoke-output/job.log`
- Driver log: `/home/p30088929/work/e2e_focus/run_b6d7.log`
- DSpark rc marker: `E2E_OK cuda dspark`, `DSPARK_RC=0`
- EAGLE3 rc marker: `E2E_OK cuda eagle3`, `EAGLE3_RC=0`

## Interpretation

- DSpark: the restored CUDA DFlash reload patch removes the graph-replay
  Meta-tensor crash; 3 draft train/publish cycles completed.
- EAGLE3: with CUDA `--draft-hidden-window-tokens 512` (and `--draft-max-tokens-per-rollout-per-dp 1024`)
  the FlexAttention decode-kernel option error no longer occurs. EAGLE3 stayed on the
  default FlexAttention implementation; eager mode and disabled compile were not used.
- Two variables differ from the earlier failing run (window 64 -> 512 and cap 256 -> 1024),
  so this run alone does not separate their contributions. The optional window=64-only
  control was not run because both algorithms already passed with the requested config.
- PyTorch version was not changed; EAGLE3 production attention was not changed.