# VIME focus 分支 (2a8dbfa) CUDA E2E 失败记录

- 日期：2026-12-21
- 分支：`speculative/focus-external-draft`
- 提交：`2a8dbfa5f03b5d9bec09e3a45f39d0a7646ca3d1`
- 测试入口：`tests/test_qwen3_4B_external_draft.py cuda {dspark,eagle3}`
- 硬件：8 × NVIDIA H20（actor 4 + rollout 4）
- 结论：**两个算法都失败，但根因不同**。DSpark 挂在 vLLM serving；EAGLE3 挂在 focus 新训练路径里的 speculators FlexAttention 编译。

---

## 0. 环境

| 项 | 值 |
|---|---|
| 镜像 | `vllm/vime:latest`，image id `sha256:40f3ad043c52695affc1b2f97bc8904c54824b66c03858a2405616e606e43249`（built 2026-11-09） |
| vLLM | `0.32.1rc1.dev361+g83c078d95` |
| torch | `2.14.0+cu130` |
| transformers | `5.20.2` |
| speculators | `0.9.0`（`--no-deps` 安装） |
| hs-connectors | `0.9.0`（`--no-deps` 安装） |
| Python | 3.12.3 |
| 模型 | `/data/weights/Qwen3-4B`、`/data/weights/dspark_qwen3_4b_block7`、`/data/weights/Qwen3-4B_eagle3` |
| 数据 | `dapo-math-17k.jsonl` |

运行方式：8 GPU 单容器，`HF_HOME` 指向准备好的 `models/`、`datasets/` 软链目录（离线，无 `hf download`），focus 源码通过 `PYTHONPATH`/cwd 指向 `/workspace/work/vime.focus`。

---

## 1. DSpark：vLLM serving 崩溃（与 focus 改动无关）

### 1.1 现象

第一次 draft 训练并发布成功后，下一次 spec-decode `propose()` 时 vLLM EngineCore 直接 fatal，所有请求 500。

### 1.2 关键时间线（job.log）

```
10:46:11  External Draft training: {'trained': 1, 'algorithm': 'dspark', 'draft_version': 1,
           'loss': 0.8112, 'top1_accuracy': 0.419, 'accept_rate': 0.400,
           'expected_accept_length': 2.339, ...}          <-- draft 训练/发布成功
10:46:46  scheduler: setting pause state to PAUSED_NEW   <-- 权重更新
10:46:47  Worker_TP0..3 NotImplementedError: _C::rotary_embedding ... Meta tensors
10:46:47  EngineCore encountered a fatal error -> 500
```

**说明 draft 训练链路本身正常**，失败发生在发布之后 vLLM 的推理侧。

### 1.3 根因栈

```
vllm/v1/worker/gpu/model_runner.py:2294  sample_tokens
vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:582  propose
vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:237  _prepare_graph_replay
vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:391  _precompute_context_kv
vllm/model_executor/models/qwen3_dflash.py:841  precompute_and_store_context_kv
vllm/model_executor/models/qwen3_dflash.py:691  precompute_and_store_context_kv
vllm/_custom_ops.py:223  rotary_embedding
torch.ops._C.rotary_embedding(...)
NotImplementedError: _C::rotary_embedding: attempted to run this operator with Meta tensors,
but there was no fake impl or Meta kernel registered.
```

```
EngineCore:
RuntimeError: Worker failed with error '_C::rotary_embedding: attempted to run this operator
with Meta tensors, but there was no fake impl or Meta kernel registered ...'
```

### 1.4 原因分析

- 崩溃完全在 **vLLM 自带的 dflash/DSpark speculator + `qwen3_dflash.py`** 里：draft 的 CUDA graph replay 准备阶段会调用 `precompute_and_store_context_kv`，在 PT2/FakeTensor 追踪下执行到自定义算子 `_C::rotary_embedding`。
- 该 vLLM 版本的 `_C::rotary_embedding` 没有注册 fake impl / Meta kernel，于是 `torch.compile` 追踪时直接抛 `NotImplementedError`。
- 栈上没有任何 `vime/speculative_training/`、`loss.py`、`actor.py` 文件，因此**不是 focus 提交引入的逻辑回归**，而是镜像内 vLLM 版本与 DSpark spec-decode 编译路径的兼容问题。

### 1.5 为什么之前 4 卡跑没有报

之前成功的 DSpark bench 跑法与这次官方统一 E2E 的 serving 配置不同：

| 项 | 之前成功（bench） | 这次官方 E2E |
|---|---|---|
| GPU | 4 | 8 |
| `rollout-num-gpus-per-engine` | 2（TP=2） | **4（TP=4）** |
| `vllm-gpu-memory-utilization` | 0.7 | **0.4** |
| cudagraph | 同镜像默认 | 默认 `FULL_AND_PIECEWISE` |

目前不能把触发因素精确归到单个参数，但可以确定差异在 **vLLM serving 配置**，不在 focus 代码。新配置走到了 `_prepare_graph_replay -> precompute_and_store_context_kv` 这条路径并触发 fake-tensor 追踪。

---

## 2. EAGLE3：训练侧 speculators FlexAttention 编译失败

### 2.1 现象

EAGLE3 没进入 serving 崩溃，而是 focus 新迁移的训练路径在 `train_external_draft()` 里编译 eagle3 loss 时失败。

### 2.2 根因栈

```
train.py:90  train -> draft_loop.train(rollout_id)
vime/speculative_training/draft_group.py:227  train -> self._group.train_draft(...)
vime/speculative_training/draft_group.py:129  train_draft
ray::MegatronTrainRayActor.train_external_draft()
vime/speculative_training/actor.py:116  train_external_draft
vime/speculative_training/draft_trainer.py:659  train -> self._alg.compute_loss(...)
vime/speculative_training/backends/eagle3.py:179  _late_compute_loss
vime/speculative_training/backends/eagle3.py:133  compute_eagle3_loss -> model(**batch, **train_kwargs)
torch/_dynamo/eval_frame.py  (torch.compile)
torch/_inductor/kernel/flex/flex_attention.py:293  create_flex_decoding_kernel
torch/_inductor/kernel/flex/flex_decoding.py:387
ValueError: Invalid FlexAttention decode kernel options:
  Q and KV block sizes must be divisible by the selected tile sizes.
  Got SPARSE_Q_BLOCK_SIZE=128, SPARSE_KV_BLOCK_SIZE=128, and BLOCK_M=256, BLOCK_N=64.
speculators/models/attention.py:55  flex_attention_forward -> torch flex_attention
```

### 2.3 原因分析

- 失败发生在 **focus 新迁移的 Actor/训练器路径**（`speculative_training/actor.py` → `draft_trainer.py` → `backends/eagle3.py`），再进入 `speculators/models/attention.py` 的 `flex_attention_forward`。
- `speculators 0.9.0` 用 FlexAttention（block-sparse）实现 eagle3 draft attention；`torch 2.14.0+cu130` 的 inductor 选择了 `BLOCK_M=256, BLOCK_N=64`，与 `SPARSE_Q_BLOCK_SIZE=128, SPARSE_KV_BLOCK_SIZE=128` 不整除，抛 `InductorError`。
- 这是 **speculators 0.9.0 与 torch 2.14 inductor 的 kernel-option 兼容问题**，但它确实是在 focus 迁移后的新训练入口上暴露的。需要确认之前 4 卡 EAGLE3 成功跑时是否走了同一 `speculative_training/actor.py` 入口（旧代码路径可能是 `actor.py` 里的旧实现，未经过这次迁移）。

---

## 3. 与之前 4 卡 bench 的差异汇总

| 维度 | 之前成功 | 这次 focus E2E |
|---|---|---|
| 源码 | PR632（2029cadb 之前） | 2a8dbfa focus 重构 |
| GPU | 4 | 8 |
| train TP | 1 | 4 |
| engine TP | 2 | 4 |
| memory util | 0.7 | dspark 0.4 / eagle3 0.6 |
| DSpark 结果 | 成功 | vLLM rotary_embedding Meta tensor 崩溃 |
| EAGLE3 结果 | 成功 | speculators FlexAttention inductor 选项崩溃 |

---

## 4. 建议的下一步

### DSpark
1. 确认 CI 实际使用的 vLLM 镜像 digest 是否就是本机 `vllm/vime:latest`（`40f3ad…`，2026-11-09）。若 CI 用了更新镜像，需在 CI 镜像上复跑。
2. 若必须在当前镜像跑：临时避开 dflash graph replay（例如 `--enforce-eager` / 调整 cudagraph 或 compilation config），仅用于定位；正式修复应给 `_C::rotary_embedding` 补 fake impl 或升级 vLLM。
3. 保留 `--vllm-gpu-memory-utilization 0.4` 不是触发点，可先不动。

### EAGLE3
1. 确认 focus 迁移后的 `speculative_training/actor.py` / `draft_trainer.py` 是否与 CI 通过时的入口一致。
2. 对 speculators 0.9.0 的 `flex_attention_forward` 传兼容的 `kernel_options`（`fwd_BLOCK_M/BLOCK_N`）或改用 `mode='max-autotune-no-cudagraphs'`，验证是否能绕过 inductor 的 tile 不整除。
3. 或升级 speculators / torch 到 PR 目标版本，确认该 kernel-option 问题已修复。

---

## 5. 原始日志位置（服务器）

- DSpark job log：`/home/p30088929/work/e2e_focus/dspark-cuda-draft-smoke-output/job.log`
- EAGLE3 job log：`/home/p30088929/work/e2e_focus/eagle3-cuda-draft-smoke-output/job.log`
- 运行总日志：`/home/p30088929/work/e2e_focus/run.log`
- 崩溃摘录：`/home/p30088929/work/e2e_focus/dspark_crash_excerpt.txt`
- 结果：`DSPARK_RC=1`、`EAGLE3_RC=1`
