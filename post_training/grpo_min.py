"""GRPO 核心逻辑，白板版。没有 dataloader、没有 swap、没有日志，只有会被问到的部分。

背下来的顺序：rollout -> 组内打分 -> 组内标准化当基线 -> 带裁剪的 ratio -> 减 KL -> 更新 mu 次。
"""
import torch


def logp_of(logits, labels):
    # log p(y) = logits[y] - logsumexp(logits)，比 log_softmax().gather() 省一份 (B,T,V)
    tgt = logits.gather(-1, labels[..., None]).squeeze(-1)
    return tgt - torch.logsumexp(logits, dim=-1)


def group_adv(r, eps=1e-4):
    # r: (B, G) 同一 prompt 的 G 条回答。组内标准化就是 GRPO 的全部秘密：基线不用学，组内均值即可
    return (r - r.mean(-1, keepdim=True)) / (r.std(-1, keepdim=True) + eps)


def kl(logp, ref_logp, kind="k3"):
    d = ref_logp - logp                     # d = log(pi_ref / pi_theta)，注意方向和 KL(pi_t || pi_ref) 一致
    if kind == "k1":
        return -d                            # 无偏，但可以是负的 -> 当罚项会奖励跑偏
    if kind == "k2":
        return 0.5 * d * d                   # 恒 >= 0，最便宜，有偏（偶函数，放过 pi_t >> pi_ref）
    return torch.exp(d.clamp(-20, 20)) - d - 1.0   # k3，无偏且 >= 0，R1 用的就是它


def grpo_loss(logp, old_logp, ref_logp, adv, mask, beta=0.04, clip=0.2, kind="k3"):
    ratio = torch.exp((logp - old_logp).clamp(-20, 20))
    pg = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)   # PPO eq(7)，min 是不对称的
    per_token = -(pg - beta * kl(logp, ref_logp, kind))                  # 论文是最大化，取负做下降
    return (per_token * mask).sum() / mask.sum()


def gae(rew, v, mask, gamma=1.0, lam=1.0):
    """PPO 才有。rew 是每条序列一个终端分，塞到最后一个 token 上。"""
    n, t = v.shape
    R = torch.zeros_like(v)
    R[torch.arange(n, device=v.device), mask.sum(1).long() - 1] = rew
    adv, nxt_v, nxt_a = torch.zeros_like(v), 0.0, 0.0
    for i in reversed(range(t)):
        delta = R[:, i] + gamma * nxt_v - v[:, i]    # 这里是 V_{t+1}，是 value
        nxt_a = delta + gamma * lam * nxt_a          # 这里是 A_{t+1}，是 advantage
        adv[:, i] = nxt_a
        nxt_v = v[:, i]
    return adv * mask, (adv + v) * mask


def train(policy, rm, opt, prompts, B=8, G=8, mu=4, **kw):
    for _ in range(1000):
        batch = [prompts[i] for i in torch.randint(len(prompts), (B,))]
        with torch.no_grad():
            out = policy.generate(batch, num_return_sequences=G)   # ① 一条 prompt 采 G 条
            old = logp_of(policy(out).logits, out)
            ref = logp_of(ref_policy(out).logits, out)             # ② 参考模型，用来算 KL
            r = rm(out).view(B, G)                                 # ③ 分数：整条序列一个数
            adv = group_adv(r).reshape(-1, 1)                      # ④ 组内基线，广播到每个 token
        for _ in range(mu):                                        # ⑤ mu 次！论文里不是 1 次
            new = logp_of(policy(out).logits, out)
            loss = grpo_loss(new, old, ref, adv, mask, **kw)
            loss.backward()
            opt.step()
            opt.zero_grad()


# PPO 只多两样：一个 critic 给逐 token 的基线，和 GAE 做多步信用分配。
#     v = value_head(policy(out, output_hidden_states=True).hidden_states[-1])
#     adv, ret = gae(rm(out).view(B, G).flatten(), v, mask)
#     adv = (adv - adv[mask].mean()) / adv[mask].std()      # PPO 要标准化，不然步长取决于 RM 的绝对尺度
#     loss = grpo_loss(...) + 0.5 * (((v - ret) ** 2 * mask).sum() / mask.sum())
# 判据：V_ev = 1 - Var(ret - v) / Var(ret)。<= 0 说明 critic 还没一个常数好用，这时的 PPO 就是"更吵的 GRPO"。


# ------------------------------------------------------------------ 面试怎么答，六句话
# Q 为什么不要 critic？   A 同一 prompt 采 G 条，组内均值就是基线，省一个和策略同规模的模型。
# Q ratio 是谁比谁？     A pi_theta / pi_old，old 是这轮 rollout 的权重；GRPO 里这就隐含了 importance sampling。
# Q 为什么 mu 次？       A 论文 Algorithm 1 就是 for grpo_iter = 1..mu。mu=1 时 ratio 恒等于 1，裁剪永远不触发。
# Q 为什么 length norm？ A 按 token 平均会让长回答的每个 token 权重变小，Dr.GRPO 去掉 /|o| 就是为了修这个。
# Q k1/k2/k3 差别？      A 都是 KL(pi_t||pi_ref) 的估计：k1 无偏可负，k2 有偏恒正，k3 无偏恒正（默认）。
# Q DAPO 改了什么？      A 去掉 length norm、提高 clip 上界、动态采样丢掉全对/全错的组、token 级 loss。
