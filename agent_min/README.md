# agent_min — 最小 Agent：上下文管理 × 下游任务适配

**六个文件，843 行**（非空 721 行）。口径可复现：

```powershell
Get-ChildItem agent_min -Filter *.py | %{ (gc $_).Count } | Measure -Sum
```

**这是刻意压到最小的子集，不是全部工程。** 完整的 Agent 项目（工具沙箱、行为审计、轨迹构建、SFT/RL
训练）不在本仓库里，也没有公开。这里只保留回答下面这个问题所需的最少代码：2 个架构（ReAct /
Plan-and-Execute）、2 个工具（search / calculator）、4 个上下文策略（none / truncate / summarize /
retrieve）、4 类循环终止。**每加一样都配一次对照实验**，不是堆功能。

> 改上面那个行数之前必须重新数一遍：这个数字以前写在别处、过过一次期。

## 问题

固定上下文预算下，**怎么管理上下文**会不会改变多步任务的成功率？
每一步 search 的观测都会永久留在 prompt 里，所以一个 3 跳问题可能在拿到需要的事实之前就撑爆预算——
那正是策略开始起作用的时刻。

## 任务

本地合成的多跳问答：`人 -> 雇主 -> 城市 -> 国家`。

- 12 个实体 × 2 问 = **24 题**（12 题 2 跳、12 题 3 跳），另有 24 组同模板的干扰事实，共 108 篇文档。
- 判分是**精确匹配**，所以指标没有争议空间。
- 每个实体名都是编造的，**参数记忆里不存在**——所以"到底有没有用工具"是可观测的。
- 检索是三行词重叠（`corpus.search`），刻意做弱：本项目研究的是上下文管理，检索器太强会让上下文策略变得无关。

## 两条轴

| 轴 | 取值 |
|---|---|
| **上下文管理** | `none`（不管理）/ `truncate`（丢最旧）/ `summarize`（把前半段压成一段）/ `retrieve`（按与问题的词重叠保留） |
| **下游任务适配** | 零样本 / few-shot（prompt 里放一个完整示范） |

## 跑

```bash
python agent_min/run_eval.py --policies none truncate summarize retrieve --budget 900 --n 24
python agent_min/run_eval.py --policies none truncate summarize retrieve --budget 900 --n 24 --demo
```

## 指标

成功率（分 2 跳 / 3 跳）、平均步数、**峰值上下文 token**、截断次数、动作解析失败率、检索次数。

峰值 token 是关键那一列：如果各策略的成功率差不多但峰值 token 差一倍，那结论是"这个预算还没紧到
让策略起作用"，而不是"上下文管理没用"。**所以必须先看预算有没有真的被压住。**

## 已验证（不需要模型的部分）

```
truncate / retrieve: 258 tokens -> 86 tokens（预算 100）  ✅ 压住了
none:                258 tokens 不变                      ✅ 符合预期
动作解析: 'Action: ANSWER [Merrow40].' -> ('answer','Merrow40')  ✅
          'I think the answer is Yarrow76' -> NO MATCH          ✅ 不误判
```

## 第二阶段（还没做）

把成功轨迹拿去做 LoRA SFT，再重跑同一套评测——那才是"调优"的完整版。**先做 few-shot 是有意的**：
如果 few-shot 就把差距补上了，SFT 阶段就没有可解释的余地了。
