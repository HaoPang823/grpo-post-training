# 30B DSpark：为什么 vLLM 引擎停止后 VIME 还要约 1 分钟才收齐样本

日期：2026-12-24
实验：`bench30b_gpu_dspark`（8×H20，Actor+Rollout 4+4，thinking off，max response 2048，
max-num-seqs 32，max-num-batched-tokens 16384，spec tokens k=3，30 rollouts）

## 结论

那约 1 分钟不是 reward 打分，也不是 MoE 传输，而是 **score-centering top-k logprob 的客户端解码**：

- 训练参数启用了 `--use-score-centering --score-centering-top-k 128`；
- vLLM 每个响应因此返回 **每个 token 129 个 logprob**；
- 一条 ~1463 token 的响应 ≈ **9.4 MB JSON**；
- `utils/http_utils._post` 用 `asyncio.to_thread(decode_score_centering_response, ...)` 解码，
  但该解码是 Python/msgspec + numpy 的 **GIL 绑定**工作，32 线程几乎不能并行；
- 256 条响应一次性涌入时，解码总墙钟 ≈ **100s**；生成只要 ~46s，剩下的积压就表现为引擎 idle 之后的尾部。

## 时间线证据（第 0 轮）

| 项目 | 30B DSpark | 30B Baseline |
|---|---|---|
| 引擎开始满负荷（Running 32 / Waiting 212） | 13:29:12 | 11:41:48 |
| 引擎 `Running: 0, Waiting: 0` | **13:29:52** | 11:43:18 |
| tqdm `Rollout generation` 100% | **13:30:52** | ≈11:43:13 |
| 引擎 idle 后的尾部 | **≈60s** | ≈0 |

DSpark 的 vLLM 在 46s 内把 256 条全部生成完，但 VIME 到 ~106s 才收齐，中间 ~60s 是客户端处理。

**Baseline 也开了同一套 score-centering**（两侧 entrypoint 都是 `--rm-type deepscaler --use-score-centering --score-centering-top-k 128`），
但它生成慢，客户端解码能在生成窗口内跟上，只留下很小的尾。

30 轮统计（从日志逐轮解析：引擎第一个 `Running>0` → `Running: 0` 为生成窗口，tqdm 100% 减引擎 idle 为尾）：

| | 引擎生成窗口 | 聚合生成吞吐 | 引擎 idle 后的尾（均值 / 中位 / min–max） |
|---|---|---|---|
| 30B Baseline | 95.8 s | 3899 tok/s | **14.3 / 14.0 / 2–24 s** |
| 30B DSpark | 44.6 s | 7761 tok/s | **67.3 / 66.5 / 52–78 s** |

两者 rollout 墙钟 ≈ 生成窗口 + 尾：baseline ≈ 110s，DSpark ≈ 112s。**尾的大小取决于响应到达速率，而不是总工作量。**

## 微基准（30B 容器，实际运行的 workspace 代码副本）

构造与真实响应同规模的 payload：1463 token × 129 logprob ≈ 9.36 MB。

| 测量 | 结果 |
|---|---|
| `decode_score_centering_response` 单条 | **112 ms** |
| 256 条经 32 线程池（模拟 `to_thread`） | **106.7 s 墙钟** |
| 对照：无 score-centering 的 256 条 `json.loads` | 0.26 s |

线程没有带来加速（GIL 争用，甚至比串行更慢），因此这是一个**单核性质**的固定成本。

## 排除项：reward 打分不是原因

对日志中 30 轮各首/末样本共 **60 条真实响应**测 `get_deepscaler_rule_based_reward`（`--rm-type deepscaler`）：

- 平均 **0.2 ms**，中位 0.0 ms，最大 2.7 ms；
- 60 条中 12 次进入 sympy 分支，均很快；
- 256 条串行估算 ≈ **0.1 s**。

与“单条 271 ms 才能解释 69s 差值”的假设差三个数量级，故 reward 不是瓶颈。

## 4B 与 30B 的配置差异（这是跨尺寸对比的混淆源）

| 配置 | 4B（rollout 85.7 / 57.8s） | 30B（rollout 111 / 114s） |
|---|---|---|
| `--rm-type` | `math`（仅 mathd，无 sympy） | `deepscaler`（含 sympy） |
| score-centering | **未启用** | **top-128** |
| `--rollout-max-response-len` | 4096 | 2048 |

4B 没有 score-centering，响应 payload 很小，所以 `rollout_time ≈ e2e_latency_max`（差值 ~1s）；
30B 的 score-centering 才产生了这条尾部。**这是配置差异，不是模型尺寸导致的。**

## 机制：同一份开销，为什么只有 DSpark 的尾特别大

总客户端解码工作量两侧相同（256 条 × ~112ms ≈ 29s 单核 CPU），差别在**响应到达速率**：

- Baseline 以 ~2.7 条/s 的速率完成响应（256 条 / 96s），解码器跟得上，尾部只残留 ~14s；
- DSpark 以 ~5.7 条/s 完成（256 条 / 45s），且引擎把 waiting 队列快速排空，**末段一批响应几乎同时到达**；
  `asyncio.to_thread` 会同时拉起最多 32 个解码线程，全部争抢 GIL，单条 112ms 的解码退化成
  ~100s 级的总墙钟（微基准：256 条 @32 线程 = 106.7s）。积压排不掉，就成了引擎 idle 之后的 ~67s。
- 换言之：GIL 单核“收银台”服务时间固定，Baseline 顾客来得慢、队列短；DSpark 顾客一批涌进来、门关了还在排队。
- 这也正是 **DSpark rollout 墙钟没有提升**的直接原因：2.15× 的生成加速被这块客户端解码尾巴吃掉。

## 建议

1. 做 4B vs 30B 或 baseline vs 投机解码的公平对比时，**对齐 `--rm-type` 并同时关闭 score-centering**
   （或降低 top-k），否则结果不可比。
2. 若 score-centering 是训练必需，它当前是 rollout 的主要瓶颈，应优先优化该解码：
   向量化 numpy/`orjson`、批处理、避免逐 token Python 字典+排序、或放到独立进程以绕开 GIL。
3. 报告 rollout 加速比时，同时给出 `e2e_latency_max` 与 score-centering 配置，避免把“生成变快”误读成“rollout 变快”。

## 相关代码

- `vime/rollout/vllm_rollout.py:439` — `logprobs = score_centering_top_k + 1`
- `vime/utils/http_utils.py:215-224` — `to_thread(decode_score_centering_response, ...)`
- `vime/utils/score_centering.py:339` — `decode_score_centering_response`
- 证据脚本：同目录 `probe_client_cost.py`
