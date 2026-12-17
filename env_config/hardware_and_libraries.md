# Hardware & Library Configuration

Captured: 2026-12-17 (UTC) on `141.61.21.62` (host `ubuntu`).

## Hardware

| Item | Value |
| --- | --- |
| CPU | 2 × Intel Xeon Platinum 8480+ (56 cores / 112 threads each, 224 threads total) |
| NUMA | 2 nodes (node0: CPU 0-55,112-167; node1: CPU 56-111,168-223) |
| RAM | 2015 GiB total |
| GPU | 8 × NVIDIA H20, 97871 MiB each (~95.6 GiB) |
| GPU interconnect | NV18 NVLink within each 4-GPU group; GPU0-3 on NUMA0, GPU4-7 on NUMA1 |
| NVIDIA driver | 595.58.03 |
| Driver CUDA version | 13.2 |

The 30-round EAGLE3 experiments used 4 GPUs (GPU4-7 in `p30088929-vime-g47`, GPU0-3 in `p30088929-vime-g03`).

## Host / container platform

| Item | Value |
| --- | --- |
| Host OS | Ubuntu 22.04 LTS |
| Docker | 29.1.3 |
| Container image | `vllm/vime:latest` |
| Image ID | `sha256:40f3ad043c52695affc1b2f97bc8904c54824b66c03858a2405616e606e43249` |
| Image digest | `vllm/vime@sha256:1087f4d6f2408c750f78de2de14d87621f163be4b6e286e28f8cb7098a65cbc9` |
| Container OS | Ubuntu 24.04.3 LTS |
| Python | 3.12.3 |
| pip | 26.2.2 |
| Shared memory | 64 GiB (`--shm-size=64g`) |
| IPC | host |

## Key libraries

| Library | Version |
| --- | --- |
| torch | 2.14.0+cu130 |
| torch CUDA | 13.0 |
| cuDNN | 92400 |
| vLLM | 0.32.1rc1.dev361+g83c078d95 |
| Ray | 2.59.0 |
| Transformers | 5.20.2 |
| Megatron Core | 0.20.0+ae76c60 |
| Transformer Engine | 2.18.0+27486e03 |
| FlashAttention | 2.8.3 |
| NumPy | 2.2.6 |
| Triton | 3.8.0 |
| CuPy | 14.2.0 |
| speculators | 0.9.0 |
| hs-connectors | 0.9.0 |
| DeepSpeed | not installed |
| xFormers | not installed |

Full package list: [`pip_freeze.txt`](pip_freeze.txt).

## Code

- VIME code: `/workspace/work/vime.pr632_new` (post-PR632 snapshot; the copied tree has no `.git`, so no commit hash is available).

## Main experiment configuration (EAGLE3 30 rounds)

- Target model: Qwen3-4B
- Draft model: EAGLE3 (`/data/weights/Qwen3-4B_eagle3`)
- GPUs: 4 (actor 2 + rollout 2, rollout TP=2)
- Prompts: 32; rollouts per prompt: 8 → global batch 256 sequences
- `--vllm-max-num-seqs 32`
- Max response length: 4096
- `--draft-train-steps-per-trigger 10` (trigger=1 run used `-1`)
- Rounds: 30
