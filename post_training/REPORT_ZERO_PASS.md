# 「200 题读出 0.000」到底是谁造成的：三组重跑归因

模型 `Qwen/Qwen2.5-1.5B-Instruct` · GSM8K `test` 前 200 题 · batch 8 · greedy。
脚本 `pad_probe.py`，原始数据 `runs/pad_probe/pad512.json` / `pad320.json`。

> **方法**：每次只改一个旋钮，其余保持不动。否则「改了 A 之后数字变了」
> 无法区分是 A 起作用还是别的东西同时变了。

## 一、单旋钮对照（指标统一用「接受 `\boxed{}` 的解析器」）

| 条件 | max_new_tokens | padding | 准确率 | 相对基准 |
|---|---|---|---|---|
| 基准（padding 已修、解析器已修、token 够长） | 512 | left | **0.3550** | +0.0 pp |
| 只把 token 上限降回 320 | 320 | left | **0.2850** | -7.0 pp |
| 只把 padding 改回 right | 512 | right | **0.0750** | -28.0 pp |

| 再把解析器改回 `####`-only | 512 | left | **0.0000** | -35.5 pp |
| 同上，且 padding 也是 right（**当年三错并存**） | 512 | right | **0.0000** | -35.5 pp |

**读法**：token 上限和 padding 各自只损失几个到二十几个百分点，
**只有 `####`-only 解析器能归零**，而且在**两种 padding 下都归零**——
说明那个恰好 0.000 是解析器造成的，不是 padding。

## 二、核心问题：batch 内最长的那一行会不会受害于 padding？

| 量 | 512 右 | 512 左 | 320 右 | 320 左 |
|---|---|---|---|---|
| 最长行数 | 25 | 25 | 25 | 25 |
| 最长行 · **首 token 就是 EOS** | **0.0000** | **0.0000** | **0.0000** | **0.0000** |
| 最长行 · 接受 `\boxed{}` | **0.1200** | **0.1200** | **0.0800** | **0.0800** |

**首 token 是 EOS 的比例在所有条件下都是 0.0000**，
所以「短样本立刻吐 EOS、输出为空」这个机制**没有发生**。
真正发生的是：模型接着 pad 往下写，写出一段**流畅但无关**的文字（见第四节）。

### 逐字节核对：最长行的输出在两种 padding 下是否相同？

| 条件 | 最长行数 | 输出**完全相同**的行数 | 结论 |
|---|---|---|---|
| max_new_tokens=512 | 25 | **25** | padding 对无 pad 的行**完全没有影响** |
| max_new_tokens=320 | 25 | **25** | padding 对无 pad 的行**完全没有影响** |

## 三、失败形态分类（512 token，全部 200 行）

| 分类 | 右 padding | 左 padding |
|---|---|---|
| PARSER-LOSS: `\boxed{}` only, `####` parser missed it | 15 | 71 |
| marker, wrong value | 27 | 22 |
| no-marker | 158 | 107 |

`no-marker` 在右 padding 下是 174/200（320 token）/ 158/200（512 token）——
这些行**生成了正常长度的文字**，只是没有标记。所以 padding 的伤害是**内容退化**，
不是**输出为空**。

## 四、实例：同一道题，短行（有 pad）在两种 padding 下

**right**（pad=85，347 字符）：

```
Step1  To determine how many bolts of each Fiber Fab need to first AI robot with knowledge system Let the problem.   Let about what you by show write your final answer. A certain type year.  Final.   The Final Answer: [** Solution:  To solve the problem, we ne
```

**left **（pad=85，768 字符）：

```
To solve this problem, we need to determine how many bolts of each color of fiber are required for one robe.  1. **Determine the amount of blue fiber needed**: The problem states that a robe requires 2 bolts of blue fiber.     2. **Calculate the amount of whit
```

右 padding 下是**词沙拉**（`Fiber Fab need to first AI robot with knowledge system`），
左 padding 下同一题是连贯推理。这就是「模型看起来不会数学」的全部真相。

## 五、结论

1. **那个恰好 0.000 是 `####`-only 解析器造成的**，不是 padding。
   它在左 padding 下同样是 0.0000，所以 padding 的修复**不可能**让这个数变成非零。
2. **padding 的伤害是真的但有限**：28.0 pp（0.3550 → 0.0750，512 token）。
3. **320 token 上限的伤害**：7.0 pp（0.3550 → 0.2850，左 padding）。
4. **最长行完全不受 padding 影响**：两种 padding 下逐字节相同，
   首 token 是 EOS 的比例恒为 0。**「padding 让样本从 pad 续写」只解释了短行。**
5. 因此历史记录把第一次 0.000 归因给 padding 是**不完整的**：
   当时三个 bug 同时存在，先修 padding 之所以没救回准确率，
   恰恰因为还有解析器和长度上限两个独立原因。
   **0.000 这种「恰好为零」的数字，几乎总是管道问题；而单一原因很少能把它压到恰好零。**
