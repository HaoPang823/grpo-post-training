# EAGLE3 CUDA E2E failure log (focus 2a8dbfa)

Complete `job.log` from the failing EAGLE3 CUDA E2E run. Split into 5 parts due to the upload proxy rejecting request bodies >= ~100 KB.

Reassemble (Linux):
```
cat 2026-12-21-focus-2a8dbfa-eagle3-cuda-failure.job.log.part?? > job.log
```

- Original size: 298,148 bytes
- SHA256: d19f3f5a6e48a8f7e5731aa2484d2f6b4212102708b9d5d69b93599c4e46713c
- Parts: 5 (65536 bytes each; last part 36,004 bytes)
- Source: `/home/p30088929/work/e2e_focus/eagle3-cuda-draft-smoke-output-2a8dbfa/job.log`
- Failure: `torch._inductor.exc.InductorError ... ValueError: Invalid FlexAttention decode kernel options ... SPARSE_Q_BLOCK_SIZE=128, SPARSE_KV_BLOCK_SIZE=128, BLOCK_M=256, BLOCK_N=64`
- Stack passes `vime/speculative_training/backends/eagle3.py` -> `speculators/models/attention.py:55 flex_attention_forward`
- Run config at failure: 8 GPU, train TP=4, engine TP=4, CUDA `--draft-hidden-window-tokens 64`, `--draft-max-tokens-per-rollout-per-dp 256`