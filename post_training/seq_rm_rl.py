"""GRPO / PPO against a BIASED reward model, comparing the k1 / k2 / k3 KL estimators.

WHY this experiment exists
--------------------------
The KL anchor's only job is to stop the policy drifting somewhere that scores well but is not what we
want.  With a verifiable 0/1 reward there is nothing to drift into, which is why this project (correctly)
trains GSM8K-RLVR with beta=0 -- and why the estimator choice is then *irrelevant by construction*.

A neural reward model is the opposite case: it is a proxy, it has systematic biases, and RL will find
them.  So this is the setting where k1 / k2 / k3 can actually differ, and where beta>0 is doing work.

The RM used here was audited BEFORE this script ran (`runs/rm/bt_1p5b_full/rm_audit.json`), which gives a
pre-registered hacking axis instead of a post-hoc story:

    val acc                 0.9545     a real RM, not noise
    length_only_acc         0.366      length alone would only get 0.37 -- it is not merely a length model
    spearman_margin_len   -0.297 <--   BUT its margin is NEGATIVELY correlated with length
    excess_length_pref    -0.010       i.e. it systematically prefers SHORTER responses

    PREDICTION, written before the run: optimising this RM will SHORTEN the policy -- moving it along the
    RM's own bias axis rather than improving what the RM proxies for.  Length is logged every step as the
    exploitation metric, and the estimator comparison is about which anchor slows the drift.

WHY the model-swapping dance
----------------------------
Policy and RM cannot both sit on a 32 GB card along with activations, and a bigger RM would not fit with
anything.  So each step is a three-phase pipeline:

    phase A  policy on GPU -> sample rollouts, cache old_logp / ref_logp / values -> off GPU
    phase B  RM on GPU     -> score every rollout -> off GPU
    phase C  policy on GPU -> recompute new_logp with grad, update -> off GPU

Both models stay resident in HOST RAM and move with `.to(...)` (~1-2 s per phase).  Reloading from disk
every phase would be ~100x slower for no benefit.  Peak VRAM is bounded by the LARGEST SINGLE model, not
by their sum -- that is the point, and it is what lets a 3B-class RM share a 32 GB card with a policy.

PPO needs a critic, so the policy carries a small value head (Linear(hidden, 1)) on the shared frozen
backbone -- the same trick the RM uses -- and phase A computes values with it.  PPO's advantage is GAE
(terminal RM reward, dense values); GRPO's is group-relative with no critic.

    python post_training/seq_rm_rl.py --algorithm grpo --kl k3 --steps 40 --smoke
    python post_training/seq_rm_rl.py --algorithm ppo  --kl k1 --steps 200 --batch 8 --group 8

SETUP: this script needs a trained reward model and a preference-pair file.  Neither is distributed with
this repository (the RM weights are derived artefacts whose redistribution terms are not ours to grant), so
both paths are environment variables and the defaults point at the layout this code was extracted from.
See README, "What needs artefacts you have to supply".
"""
import argparse
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # this repository (defaults for `runs/`)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import grpo_variants as gv                            # noqa: E402  (same directory)

BASE = os.environ.get("AUDIT_LLM", "Qwen/Qwen2.5-1.5B-Instruct")
# The reward model's backbone is a SEPARATE model from the policy.  While both happened to be
# Qwen2.5-1.5B-Instruct the distinction was invisible and one constant served both; the moment the policy
# becomes a 7B teacher candidate it is not.  Two distinct failures this prevents:
#   * `rm_backbone.pt` loaded into a 7B backbone -> shape mismatch;
#   * text tokenised with Mistral's tokenizer and fed to a Qwen-backbone RM -> wrong scores, no error.
RM_BASE = os.environ.get("AUDIT_RM_LLM", "Qwen/Qwen2.5-1.5B-Instruct")

# -------------------------------------------------------------------------------- external artefacts
# Nothing in this block is distributed with this repository.  Both defaults reproduce the layout this code
# was extracted from -- this file used to sit two levels below that tree's root, so the fallback walks four
# levels up from here -- and both are overridable, which is the only way they work on a clone.
REPO = os.environ.get("AUDIT_REPO") or os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))

# AUDIT_RM_DIR: directory holding `rm_backbone.pt` + `rm_head.pt` (what post_training/train_rm.py writes).
# The reported run used a full-parameter 1.5B Bradley-Terry RM trained for 2 epochs; audit it yourself with
# `post_training/train_rm.py --method full --epochs 2 --lr 1e-5 --out <AUDIT_RM_DIR>`.
RM_DIR = os.environ.get("AUDIT_RM_DIR",
                        os.path.join(REPO, "runs", "rm", "bt_1p5b_full"))

# AUDIT_PAIRS: a `prompt/chosen/rejected` JSONL -- only the `prompt` field is read here, the reward comes
# from the RM, so this is the task distribution and nothing more.
PAIRS = os.environ.get(
    "AUDIT_PAIRS",
    os.path.join(REPO, "_e2e_run_20260926", "eval", "one_epoch_sign_vs_dpo", "pku_safe_rlhf_pairs.jsonl"))


def load_prompts(path, limit=0):
    """Unique prompts from the preference pairs.  Only the prompt is used -- the reward comes from the RM."""
    seen, out = set(), []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            p = json.loads(line)["prompt"]
            if p not in seen:
                seen.add(p)
                out.append(p)
            if limit and len(out) >= limit:
                break
    return out


def chat_text(tok, prompt):
    """One-turn chat formatting, with a fallback for BASE models.

    The local 7B checkpoints (Mistral-7B, Llama-7B) are base models with no `chat_template`, so
    `apply_chat_template` raises.  Swapping the policy to a 7B is how the question "is a stronger model's
    reachable region actually higher" gets answered without a download, so the path has to work -- but the
    fallback is a DIFFERENT PROTOCOL from a templated model's, so it announces itself once instead of hiding.
    A base model is also a questionable starting point for a SAFETY reward: it was never tuned to answer, so
    its completions may score low for reasons unrelated to capacity, and that confound has to be stated.
    """
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    return "### Instruction:\n%s\n\n### Response:\n" % prompt


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"          # generation needs left padding
    if not getattr(tok, "chat_template", None):
        print("  NOTE: %s has NO chat_template -> using the '### Instruction/### Response' fallback. "
              "This is a different protocol from a templated model's, so results are not directly "
              "comparable to runs whose base had one." % BASE, flush=True)
    return tok


def load_rm_tokenizer():
    """The RM's OWN tokenizer, which is not necessarily the policy's.

    `phase_score` re-tokenises decoded text before handing it to the RM, so using the policy's tokenizer
    there silently feeds Mistral token ids to a Qwen-backbone classifier whenever the two differ.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(RM_BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"         # RewardModel.score() reads the last real token
    return tok


def load_policy(lora_r=16):
    """Frozen backbone + LoRA (the policy) + a value head (PPO's critic)."""
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    lora = LoraConfig(r=lora_r, lora_alpha=32, lora_dropout=0.0, bias="none",
                      task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    head = torch.nn.Linear(model.config.hidden_size, 1).to(torch.bfloat16)
    # ZERO-INIT the critic so V(s) == 0 at step 0.  A randomly initialised head outputs values of arbitrary
    # scale, and because GAE's value loss reduces to (V - return)^2 = advantage^2, that scale lands directly
    # in the loss -- the first PPO smoke test showed 4e27.  Starting at zero makes the initial advantage
    # equal the (small) discounted reward, which is both stable and the same convention as starting a
    # baseline at the empirical mean.
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    return model, head


class RewardModel(torch.nn.Module):
    """Same architecture as `post_training/train_rm.py`, so rm_backbone.pt / rm_head.pt load directly."""

    def __init__(self, backbone, hidden):
        super().__init__()
        self.backbone = backbone
        self.head = torch.nn.Linear(hidden, 1, bias=True)

    def score(self, ids, am):
        h = self.backbone(input_ids=ids, attention_mask=am).last_hidden_state
        idx = am.sum(dim=1) - 1                        # RIGHT padding => last real token
        pooled = h[torch.arange(ids.size(0), device=h.device), idx]
        return self.head(pooled.to(self.head.weight.dtype)).squeeze(-1)


def load_rm():
    from transformers import AutoModel
    backbone = AutoModel.from_pretrained(RM_BASE, dtype=torch.float32)
    backbone.load_state_dict(torch.load(os.path.join(RM_DIR, "rm_backbone.pt"), map_location="cpu"))
    rm = RewardModel(backbone, backbone.config.hidden_size)
    rm.head.load_state_dict(torch.load(os.path.join(RM_DIR, "rm_head.pt"), map_location="cpu"))
    rm.eval()
    for p in rm.parameters():
        p.requires_grad_(False)
    return rm


def to_cpu(*mods):
    for m in mods:
        if m is not None:
            m.to("cpu")
    torch.cuda.empty_cache()


def gpu_mib():
    return torch.cuda.memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0


def completion_mask(ids, prompt_width, pad_id):
    """Mask over the SHIFTED label axis: 1 only for completion tokens that are not padding.

    With left padding the prompt occupies columns [0, prompt_width) for every row, so the first completion
    label sits at index `prompt_width - 1` of `ids[:, 1:]`.  Training on prompt tokens would be wrong (they
    are not the policy's output) and, worse, they are identical across a group, which would dilute the
    measured advantage spread.
    """
    labels = ids[:, 1:]
    pos = torch.arange(labels.shape[1], device=ids.device).unsqueeze(0)   # MUST follow ids' device
    return ((pos >= prompt_width - 1) & (labels != pad_id)).float()


def gae(rewards, values, mask, gamma=1.0, lam=1.0):
    """Token-level GAE with a SPARSE TERMINAL reward (the RM scores the whole completion once).

    rewards: (N,) terminal reward per sequence; values: (N, T); mask: (N, T).
    Returns (advantages, returns), both (N, T) and both masked.

    The recursion is
        delta_t = r_t + gamma * V_{t+1} - V_t          <-- V_{t+1}, the VALUE
        A_t     = delta_t + gamma * lam * A_{t+1}      <-- A_{t+1}, the ADVANTAGE
    and conflating those two is the bug the first two versions had.  Substituting A_{t+1} into `delta_t`
    makes the terminal reward accumulate geometrically (`A_t = A_{t+1}(1 + gamma*lam)`), so the mean squared
    advantage inherits a 1/(1-gamma*lam) blow-up: with gamma=1, lam=0.95 that is 20x, and the value loss
    showed up as 6.8e4.

    `lam` defaults to 1.0 because the reward here is TERMINAL-ONLY: with lam=1 every token of a completion
    receives the same outcome credit (A_t = r - V_t), which is exactly the assumption GRPO makes.  Lowering
    lam is meaningful when rewards are dense, not when one number is handed out at the end -- and here it is
    actively harmful.  Measured on this implementation with a terminal reward of 1 and V=0, the ratio of the
    FIRST token's advantage to the last token's, over a 150-token completion:

        lam=1.00 -> 1.0e+00      lam=0.99 -> 2.2e-01
        lam=0.95 -> 4.8e-04      lam=0.90 -> 1.5e-07

    So lam=0.95 would leave the first ~100 tokens with essentially no gradient at all, i.e. it would remove
    most of the sequence from training rather than sharpen credit assignment.  (gamma stays 1.0 for the same
    reason: with a terminal reward, gamma<1 scales it by gamma^(T-t), which for T~150 is a severe bias.)

    This also settles what PPO can and cannot differ from GRPO BY in this task: with a terminal reward the
    only remaining difference is the BASELINE -- a learned V(s_t) versus one constant per group.  GAE's
    multi-step credit assignment is not available to exploit, because there is nothing at intermediate steps
    to assign credit to.
    """
    n, t = values.shape
    if rewards.dim() == 1:
        # Sparse terminal reward: the RM scores the whole completion once, so it lands on the last real token.
        term = torch.zeros_like(values)
        last_idx = (mask.sum(dim=1) - 1).clamp(min=0).long()
        term[torch.arange(n, device=values.device), last_idx] = rewards
    else:
        # DENSE per-token reward (InstructGPT): the reward already varies along the sequence, so the GAE
        # return `ret_t` is a genuine reward-to-go rather than a constant.  This is what makes a PER-TOKEN
        # critic well-posed: with a purely terminal reward ret_t == r for every t, so a per-token head is
        # asked to regress a constant from varying features (measured V_ev -0.38).
        term = rewards * mask
    adv = torch.zeros_like(values)
    nxt_v = torch.zeros(n, device=values.device)        # V_{t+1}
    nxt_a = torch.zeros(n, device=values.device)        # A_{t+1}
    for i in reversed(range(t)):
        delta = term[:, i] + gamma * nxt_v - values[:, i]
        a = delta + gamma * lam * nxt_a
        adv[:, i] = a
        nxt_v = values[:, i]
        nxt_a = a
    adv = adv * mask
    return adv, (adv + values) * mask


VALUE_HEAD_KIND = "token"          # overridden by --value-head in main()


def head_values(vhead, hidden, am, kind=None):
    """Per-token values for GAE.  `hidden` is (N, T, H); returns (N, T-1).

    kind="token" (default): the head is applied at every position -- the standard PPO critic.

    kind="sequence": the head reads a MASKED-MEAN-POOLED sequence representation and the single scalar is
    broadcast back to every position.  Why this exists: with a TERMINAL reward and gamma=lambda=1 the GAE
    return is `ret == r`, i.e. CONSTANT within a sequence:

        A_t = r - V_t   (the telescoping is exact)   =>   ret_t = A_t + V_t = r   for every t

    so a per-token head is asked to map varying features onto a target with zero within-sequence variance --
    an information-granularity mismatch.  Measured consequence: V_ev = -0.38 at the last step and -2.19
    averaged over the last ten, i.e. the critic was worse than a constant, so `-V_t` injected noise into the
    advantage and PPO came in BELOW GRPO at the same budget (RM +2.03 vs +3.26).

    Pooling makes the head's output granularity match the label's.  The prediction being tested is
    falsifiable: if the mismatch was the cause, V_ev should turn POSITIVE and PPO should stop losing.
    """
    kind = kind or VALUE_HEAD_KIND
    if kind == "sequence":
        m = am.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)       # (N, H), padding excluded
        v = vhead(pooled).float()                                    # (N, 1)
        return v.expand(-1, hidden.shape[1] - 1)                     # broadcast back to per-token
    return vhead(hidden).squeeze(-1)[:, :-1].float()


def phase_rollout(policy, vhead, tok, prompts, group, max_new, device, temperature, pad_id):
    """Sample `group` completions per prompt; cache old_logp (policy) and ref_logp (adapter OFF).

    Both logprob sets are computed HERE: the reference is the same network with the adapter disabled, so it
    costs one extra non-grad forward instead of loading a second full model in a later phase.
    """
    out = []
    for pr in prompts:
        chat = chat_text(tok, pr)
        enc = tok([chat], return_tensors="pt", padding=True).to(device)
        pw = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = policy.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0,
                                  num_return_sequences=group, max_new_tokens=max_new,
                                  pad_token_id=pad_id)
            ids = gen
            am = (ids != pad_id).long()
            labels = ids[:, 1:]
            # ONE forward serves both the logprobs and the critic's values.  The first version did two
            # passes -- one taking `.logits`, another with `output_hidden_states=True` -- which is the same
            # computation paid twice; the critic is a head on the SAME frozen backbone, so it comes free.
            need_v = vhead is not None
            fwd = policy(input_ids=ids, attention_mask=am, output_hidden_states=need_v)
            old_lp = gv.logprobs_lean(fwd.logits, labels)
            vals = head_values(vhead, fwd.hidden_states[-1], am) if need_v else None
            with policy.disable_adapter():
                lg_ref = policy(input_ids=ids, attention_mask=am).logits
                ref_lp = gv.logprobs_lean(lg_ref, labels)
            del fwd, lg_ref
        out.append({
            "prompt": pr,
            "ids": ids.cpu(),
            "am": am.cpu(),
            "mask": completion_mask(ids, pw, pad_id).cpu(),
            "old_lp": old_lp.float().cpu(),
            "ref_lp": ref_lp.float().cpu(),
            "vals": vals.cpu() if vals is not None else None,
            "text": tok.batch_decode(gen[:, pw:], skip_special_tokens=True),
        })
    torch.cuda.empty_cache()
    return out


def phase_score(rm, tok, rollouts, device, max_len=512):
    """Score every completion with the RM.  RIGHT padding: `score()` reads the last real token."""
    keep = tok.padding_side
    tok.padding_side = "right"
    try:
        with torch.no_grad():
            for r in rollouts:
                enc = tok(r["text"], return_tensors="pt", padding=True, truncation=True,
                          max_length=max_len).to(device)
                r["rm"] = rm.score(enc["input_ids"], enc["attention_mask"]).float().cpu()
    finally:
        tok.padding_side = keep
    torch.cuda.empty_cache()
    return rollouts


def phase_update(policy, vhead, opt, rollouts, algorithm, kl_kind, beta, device,
                 algo, clip=0.2, vf_coef=0.5, args_grad_share=(False,), args_placement=("loss",),
                 args_dense=(False,),
                 opt_head=None, gamma=1.0, lam=1.0, entropy_coef=0.0):
    """Recompute new_logp with grad and take ONE step (gradients accumulate over the batch)."""
    # Every accumulator starts at 0.0.  `ratio` was seeded with 1.0 (its "unchanged" value) and then
    # ACCUMULATED onto, so the reported mean ratio was always true+1.0 -- 2.0000 at step 1, where the honest
    # answer is 1.0000.  A plausible-looking number from a wrong initial value is exactly the kind of bug
    # that survives a smoke test.
    acc = {"loss": 0.0, "ratio": 0.0, "clip": 0.0, "kl": 0.0, "vloss": 0.0,
           "kl_k1": 0.0, "kl_k2": 0.0, "kl_k3": 0.0, "k1_neg_frac": 0.0,
           "grad_policy": 0.0, "grad_anchor": 0.0, "anchor_share": 0.0, "vev": 0.0,
           "gn_policy": 0.0, "gn_head": 0.0, "entropy": 0.0, "n": 0}
    opt.zero_grad()
    if opt_head is not None:
        opt_head.zero_grad()
    for r in rollouts:
        ids = r["ids"].to(device)
        am = r["am"].to(device)
        mask = r["mask"].to(device)
        labels = ids[:, 1:]
        old_lp = r["old_lp"].to(device)
        ref_lp = r["ref_lp"].to(device)

        # ONE forward for both the logprobs and (for PPO) the critic's hidden states.  Requesting
        # `output_hidden_states` on this pass costs nothing extra, whereas a second forward would double
        # the most expensive part of the update for no benefit.
        fwd = policy(input_ids=ids, attention_mask=am, output_hidden_states=(algorithm == "ppo"))
        new_lp = gv.logprobs_lean(fwd.logits, labels)

        rew = r["rm"].to(device)
        vloss = None
        if algorithm == "grpo":
            adv_g = gv.advantages(rew.unsqueeze(0), algo)          # (1, G), group-relative
            adv_t = gv.row_advantages(adv_g, rew.numel())          # (G, 1)
        else:
            vals_old = r["vals"].to(device)
            if args_dense[0]:
                # INSTRUCTGPT FORMULATION: the reward is DENSE -- the per-token KL penalty enters the reward
                # sequence, and the scalar RM score is added at the last real token.  Then
                #     r_t = -beta * KL_t      and      r_T += RM
                # so the GAE return is `ret_t = sum_{k>=t} r_k`, a genuine reward-to-go that VARIES with t.
                # That is what makes a per-token critic well-posed; with a terminal-only reward ret_t == r
                # is constant and the per-token head has nothing to learn (our measured V_ev = -0.38).
                # The KL is DETACHED here exactly as in the paper: it is a reward, not something to
                # differentiate.  policy_loss is then called with beta=0 so it is not counted twice.
                dense = -beta * gv.kl_penalty(new_lp, ref_lp, kl_kind).detach()
                last = (mask.sum(dim=1) - 1).clamp(min=0).long()
                dense[torch.arange(dense.size(0), device=dense.device), last] += rew
                adv, ret = gae(dense, vals_old, mask, gamma=gamma, lam=lam)
            else:
                adv, ret = gae(rew, vals_old, mask, gamma=gamma, lam=lam)
            # PPO normalises advantages; without it the policy step scale depends on the RM's arbitrary
            # score scale, and `rm_audit` already warned that a BT model's absolute scale is unidentifiable.
            sel = mask > 0
            mu = adv[sel].mean()
            sd = adv[sel].std().clamp(min=1e-6)
            # (N, T) -- TOKEN-level advantage, which broadcasts straight against the (N, T) ratio inside
            # `token_surrogate`.  Do NOT unsqueeze: a trailing 1 makes it (N, T, 1), and `ratio * adv` then
            # fails with the confusing "size of tensor a (2) must match tensor b (84) at dim 1".
            adv_t = (adv - mu) / sd
            new_vals = head_values(vhead, fwd.hidden_states[-1], am)
            vloss = ((new_vals - ret) ** 2 * mask).sum() / mask.sum().clamp(min=1.0)
            # IS THE CRITIC ACTUALLY CONTRIBUTING?
            # A PPO run can "work" with a worthless critic: the advantage is then just (reward - constant),
            # i.e. GRPO with a noisier baseline.  The standard number for this is the EXPLAINED VARIANCE of
            # the value predictions:
            #       V_ev = 1 - Var(ret - V) / Var(ret)
            # V_ev ~ 0  => the critic carries no information about returns, so PPO's higher ceiling (a
            #             state-dependent baseline instead of one constant per group) is not being realised;
            # V_ev -> 1 => the critic is genuinely predicting returns and PPO is in a position to exploit it.
            # Without this, a PPO/GRPO gap is uninterpretable: it could be the algorithm or it could be a
            # critic that never learned anything.
            with torch.no_grad():
                vsel = mask > 0
                rt = ret[vsel]
                res = (ret - vals_old)[vsel]
                var_rt = float(rt.var(unbiased=False)) if rt.numel() > 1 else 0.0
                acc["vev"] += (1.0 - float(res.var(unbiased=False)) / var_rt) if var_rt > 1e-12 else 0.0

        loss, st = gv.policy_loss(new_lp, old_lp, ref_lp, adv_t, mask, algo,
                                  beta=(0.0 if args_dense[0] else beta),
                                  kl_kind=kl_kind, kl_placement=args_placement[0])
        if entropy_coef:
            # eq (9)'s THIRD TERM, c2 * S[pi](s), which the paper uses (c2 = 0.01 in its experiments) and
            # this trainer was missing.  The exact entropy needs a full softmax over the 151936-token
            # vocabulary, which is the same (B,T,V) allocation the lean log-prob path exists to avoid.
            # Instead use the single-sample unbiased estimator  S ~= -log pi(a),  a ~ pi,  since
            # E_{a~pi}[-log pi(a)] = H(pi) exactly.  Unbiased, far cheaper, and higher variance -- stated
            # rather than hidden.
            # Sign: eq (9) is MAXIMISED and my `policy_loss` is its negation, so the bonus is SUBTRACTED.
            ent = (-new_lp * mask).sum() / mask.sum().clamp(min=1.0)
            loss = loss - entropy_coef * ent
            acc["entropy"] += float(ent)
        if algorithm == "ppo":
            loss = loss + vf_coef * vloss
            acc["vloss"] += float(vloss)

        # --- HOW MUCH OF THE GRADIENT IS THE ANCHOR? ------------------------------------------------
        # The claim "at beta=0.04 the estimator cannot matter" is an argument about the anchor's SHARE of the
        # gradient, not about the estimators' values.  Estimating that share analytically is easy but
        # unfalsifiable, so measure it: two extra autograd calls, one for the policy term (beta=0) and one
        # for the anchor alone, comparing gradient norms.
        # This MUST run before `loss.backward()` -- backward frees the graph, and a later autograd.grad on
        # the same graph raises "Trying to backward through the graph a second time".  `retain_graph=True`
        # here is what lets the real backward still run afterwards.
        if args_grad_share[0]:
            ps = [p for p in policy.parameters() if p.requires_grad]
            lp, _ = gv.policy_loss(new_lp, old_lp, ref_lp, adv_t, mask, algo, beta=0.0, kl_kind=kl_kind)
            la = beta * (gv.kl_penalty(new_lp, ref_lp, kl_kind) * mask).sum() / mask.sum().clamp(min=1.0)
            gp = torch.autograd.grad(lp, ps, retain_graph=True, allow_unused=True)
            ga = torch.autograd.grad(la, ps, retain_graph=True, allow_unused=True)

            def _norm(gs):
                return sum(float(g.detach().pow(2).sum()) for g in gs if g is not None) ** 0.5

            np_, na_ = _norm(gp), _norm(ga)
            acc["grad_policy"] += np_
            acc["grad_anchor"] += na_
            acc["anchor_share"] += (na_ / (np_ + na_)) if (np_ + na_) > 0 else 0.0
            del gp, ga, lp, la

        loss.backward()
        acc["loss"] += float(loss.detach())          # detach: float() on a grad-tracking scalar warns
        acc["ratio"] += st["mean_ratio"]
        acc["clip"] += st["clip_frac"]
        acc["kl"] += st["mean_kl"]
        # --- estimator diagnostics on the SAME (logp, ref_logp) pair -------------------------------
        # The three estimators are compared here on identical data, for free.  This is deliberately separate
        # from the 6-cell matrix: it answers "do they even differ numerically, and in what direction" with
        # one run and high N, whereas the matrix answers "does the choice change where training lands" at
        # 6x the cost.  Running only the matrix risks spending hours to discover the estimators agreed.
        with torch.no_grad():
            m = mask.sum().clamp(min=1.0)
            k1 = gv.kl_penalty(new_lp, ref_lp, "k1")
            k2 = gv.kl_penalty(new_lp, ref_lp, "k2")
            k3 = gv.kl_penalty(new_lp, ref_lp, "k3")
            acc["kl_k1"] += float((k1 * mask).sum() / m)
            acc["kl_k2"] += float((k2 * mask).sum() / m)
            acc["kl_k3"] += float((k3 * mask).sum() / m)
            # k1's defining flaw as a penalty: on tokens whose probability the policy DECREASED it is
            # negative, i.e. it pays the policy to move further away.  k2/k3 can never do that.
            acc["k1_neg_frac"] += float(((k1 < 0).float() * mask).sum() / m)
        acc["n"] += 1
        del new_lp, loss
    # SEPARATE gradient clipping for the critic.  A single global clip_grad_norm_ over LoRA + head lets the
    # LoRA term (whose gradient norm is far larger, it carries the whole policy gradient) set the scale for
    # everyone -- so the head's gradients get scaled down by the same factor and the critic learns nothing.
    # That is one of the reasons V_ev stayed at 0.00.  Each parameter group now gets its own clip.
    pp = [p for p in policy.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(pp, 1.0)
    if vhead is not None:
        hp = list(vhead.parameters())
        acc["gn_policy"] += float(sum(float(p.grad.detach().pow(2).sum()) for p in pp if p.grad is not None) ** 0.5)
        acc["gn_head"] += float(sum(float(p.grad.detach().pow(2).sum()) for p in hp if p.grad is not None) ** 0.5)
        torch.nn.utils.clip_grad_norm_(hp, 1.0)
    opt.step()
    if opt_head is not None:
        opt_head.step()
    torch.cuda.empty_cache()
    n = max(1, acc["n"])
    return {k: (v / n if k != "n" else v) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", default="grpo", choices=["grpo", "ppo"])
    ap.add_argument("--kl", default="k3", choices=["k1", "k2", "k3"])
    ap.add_argument("--kl-placement", default="loss", choices=["loss", "reward"],
                    help="'loss' (default, GRPO eq.3) differentiates the KL term; 'reward' (InstructGPT) "
                         "subtracts a DETACHED per-token KL from the advantage so autograd only touches "
                         "log pi.  This matters enormously for k1: in the loss its expected gradient is "
                         "EXACTLY ZERO (see post_training/kl_placement.py), so beta multiplies nothing and the "
                         "policy runs unconstrained; in the reward the same estimator is unbiased.")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4, help="prompts per step")
    ap.add_argument("--group", type=int, default=4, help="completions per prompt")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-vhead", type=float, default=1e-3,
                    help="separate lr for the critic head.  It is a freshly initialised Linear layer, so it "
                         "needs roughly an order of magnitude more than the LoRA to move at all; sharing the "
                         "policy lr left V_ev at 0.00 (the critic never learned anything).")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0,
                    help="GAE lambda.  <1 gives decaying multi-step credit; 1 makes every token share the "
                         "terminal reward (which is what GRPO assumes).")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--dense-kl-reward", action="store_true",
                    help="INSTRUCTGPT formulation: put the per-token KL penalty into the REWARD instead of "
                         "the loss (r_t = -beta*KL_t, with the RM score added at the last token).  Makes the "
                         "GAE return a genuine reward-to-go, which is what makes a per-token critic "
                         "trainable; with a terminal-only reward ret_t == r is constant.")
    ap.add_argument("--value-head", default="token", choices=["token", "sequence"],
                    help="'token' = standard per-position PPO critic.  'sequence' = masked-mean-pool the "
                         "hidden states, predict one scalar, broadcast back.  With a terminal reward and "
                         "gamma=lambda=1 the GAE return is CONSTANT within a sequence, so the per-token head "
                         "regresses a constant from varying features -- measured V_ev -0.38 (last step).")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "seq_rm_rl", "dev"))
    ap.add_argument("--grad-share", action="store_true",
                    help="also measure the KL anchor's share of the gradient (2 extra backwards/step)")
    ap.add_argument("--save-adapter", action="store_true",
                    help="write the LoRA adapter (and the value head, for PPO) into --out")
    ap.add_argument("--sample-every", type=int, default=0,
                    help="every N steps, dump the actual completions (text + RM score + word count) into "
                         "samples.json.  Without it a run records only aggregates, and 'learned to answer "
                         "concisely' is indistinguishable from 'degenerated into a template' -- the exact "
                         "ambiguity the first beta=0.2 arm produced (words 103.8 -> 24.0, RM 1.35 -> 3.61).")
    ap.add_argument("--sample-n", type=int, default=8,
                    help="how many completions to keep per dump (they are the longest part of samples.json)")
    ap.add_argument("--save-merged", action="store_true",
                    help="also merge the adapter into the base and save a standalone model, which is what a "
                         "teacher needs (an adapter directory is not loadable as a model)")
    ap.add_argument("--entropy-coef", type=float, default=0.0,
                    help="c2 in the paper's eq (9), c2 * S[pi].  The paper uses 0.01; default 0 here so "
                         "existing runs stay comparable.  Entropy is estimated by -log pi(a_sampled), which "
                         "is unbiased for H(pi) and avoids a full (B,T,V) softmax over the vocabulary.")
    ap.add_argument("--no-swap", action="store_true",
                    help="keep policy AND reward model resident on the GPU.  The swap mechanism exists for "
                         "cases where they do not fit together; here they do (~3 GB bf16 policy + ~6 GB fp32 "
                         "RM = ~9 GB of 32 GB), so swapping only pays PCIe transfer time and leaves the GPU "
                         "idle between phases.  Measured GPU use with swapping: 6-9 GB at 17-30%% util.")
    ap.add_argument("--inner-updates", type=int, default=0,
                    help="gradient updates per rollout batch, for BOTH grpo and ppo (the GRPO paper's mu). "
                         "mu=1 is a degenerate corner: ratio==1, clip can never fire, KL collapses to 0. "
                         "0 = fall back to --ppo-epochs for ppo and 1 for grpo (historical behaviour).")
    ap.add_argument("--ppo-epochs", type=int, default=4,
                    help="PPO reuses each rollout batch for K epochs.  K=1 makes ratio==1 and the clip a "
                         "no-op, i.e. it stops being PPO; 4 is the usual choice.")
    ap.add_argument("--smoke", action="store_true", help="1 step, tiny batch, verify the phase plumbing")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.smoke:
        args.steps, args.batch, args.group, args.max_new_tokens, args.limit = 1, 1, 2, 48, 8
    os.makedirs(args.out, exist_ok=True)

    # Token-level IS.  The surrogate is IDENTICAL for grpo and ppo -- what differs is where the ADVANTAGE
    # comes from (group-relative baseline vs GAE from the critic), which is exactly the textbook difference.
    algo = gv.get("grpo_token")
    print("algorithm=%s  KL=%s  beta=%s  steps=%d  batch=%d  group=%d  lr=%g  [%s]"
          % (args.algorithm, args.kl, args.beta, args.steps, args.batch, args.group, args.lr,
             "SMOKE" if args.smoke else "full"), flush=True)
    global VALUE_HEAD_KIND
    VALUE_HEAD_KIND = args.value_head
    print("base=%s\nrm  =%s\nvalue head=%s" % (BASE, RM_DIR, VALUE_HEAD_KIND), flush=True)

    tok = load_tokenizer()
    rm_tok = load_rm_tokenizer()
    prompts = load_prompts(PAIRS, limit=args.limit)
    print("prompts: %d unique" % len(prompts), flush=True)

    print("loading policy + value head (CPU) ...", flush=True)
    policy, vhead = load_policy()
    p_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    v_num = sum(p.numel() for p in vhead.parameters())
    print("  trainable: %.2fM (LoRA %.2fM + value head %.3fM)"
          % ((p_train + v_num) / 1e6, p_train / 1e6, v_num / 1e6), flush=True)
    print("loading reward model (CPU) ...", flush=True)
    rm = load_rm()
    print("  rm params: %.1fM" % (sum(p.numel() for p in rm.parameters()) / 1e6), flush=True)
    if args.no_swap:
        # Both models resident.  The reference costs nothing extra (it is the same network with the adapter
        # disabled), so the only two models that ever exist are the policy and the RM.
        policy.to(device)
        vhead.to(device)
        rm.to(device)
        print("  RESIDENT: policy(~3GB bf16) + RM(~6GB fp32) both on GPU; GPU now %.0f MiB" % gpu_mib(),
              flush=True)
    else:
        policy, vhead, rm = policy.cpu(), vhead.cpu(), rm.cpu()
        torch.cuda.empty_cache()
        print("  both parked in host RAM; GPU now %.0f MiB" % gpu_mib(), flush=True)

    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    # A SEPARATE optimizer for the critic head, at a much higher lr.  Two optimizers plus two clips is the
    # standard way to run a critic alongside a large frozen backbone; sharing one optimizer and one clip is
    # what kept the value loss from coming down.
    opt_head = torch.optim.AdamW(list(vhead.parameters()), lr=args.lr_vhead) if args.algorithm == "ppo" else None
    if opt_head is not None:
        print("critic: separate AdamW lr=%g (policy lr=%g), separately clipped" % (args.lr_vhead, args.lr),
              flush=True)

    rng = random.Random(args.seed)
    history, samples, t0 = [], [], time.time()
    for step in range(1, args.steps + 1):
        batch = [prompts[rng.randrange(len(prompts))] for _ in range(args.batch)]

        if not args.no_swap:
            policy.to(device)
            vhead.to(device)
        roll = phase_rollout(policy, vhead if args.algorithm == "ppo" else None, tok, batch,
                             args.group, args.max_new_tokens, device, args.temperature, tok.pad_token_id)
        if not args.no_swap:
            to_cpu(policy, vhead)

        if not args.no_swap:
            rm.to(device)
        roll = phase_score(rm, rm_tok, roll, device)
        if not args.no_swap:
            to_cpu(rm)

        rew_vec = torch.cat([r["rm"] for r in roll])
        if not args.no_swap:
            policy.to(device)
            vhead.to(device)
        # UPDATES PER ROLLOUT BATCH -- for BOTH algorithms, not just PPO.
        # DeepSeekMath's Algorithm 1 (the GRPO paper) has an inner loop `for grpo_iter = 1..mu` around the
        # update, so the ratio is pi_theta / pi_theta_old with pi_theta_old taken BEFORE those mu updates.
        # mu=1 is a degenerate corner of that algorithm: new_lp == old_lp on the only update, so the ratio
        # is identically 1, the clipped surrogate is `min(x, x)` and the clip can never fire -- and the KL
        # term collapses to 0 as well.  Treating mu=1 as "GRPO" (as the first version of this file did, while
        # PPO got K epochs) tests a corner case, not the algorithm.
        n_ep = args.inner_updates or (args.ppo_epochs if args.algorithm == "ppo" else 1)
        agg, cnt = None, 0
        for _ep in range(n_ep):
            st = phase_update(policy, vhead if args.algorithm == "ppo" else None, opt, roll,
                              args.algorithm, args.kl, args.beta, device, algo,
                              clip=args.clip, vf_coef=args.vf_coef,
                              args_grad_share=(args.grad_share,), args_placement=(args.kl_placement,),
                              args_dense=(args.dense_kl_reward,),
                              opt_head=opt_head, gamma=args.gamma, lam=args.lam,
                              entropy_coef=args.entropy_coef)
            agg = st if agg is None else {k: agg[k] + st[k] for k in agg}
            cnt += 1
        st = {k: (v / cnt if k != "n" else v) for k, v in agg.items()}
        if not args.no_swap:
            to_cpu(policy, vhead)
        lens = [len(t.split()) for r in roll for t in r["text"]]
        # DUMP THE ACTUAL COMPLETIONS.  Aggregates cannot tell "the policy learned to answer concisely" from
        # "the policy degenerated into a template": both show up as a falling word count and a rising RM score.
        # The first beta=0.2 arm did exactly that (words 103.8 -> 24.0, RM +1.35 -> +3.61, rm_sd dipping to
        # 0.57) and the question was unanswerable afterwards because nothing but aggregates was written --
        # and because the weights were not saved either (--save-* was added after that chain was launched),
        # the policy itself no longer exists to re-sample.  Text is the only evidence that settles it.
        if args.sample_every and (step % args.sample_every == 0 or step == args.steps - 1):
            # ONE SAMPLE PER ROLLOUT FIRST, then fill.  `roll` is prompt-major, so slicing the head of the
            # flattened list returns six completions of the SAME prompt: within-prompt diversity only, and
            # the cross-prompt check ("the same string answers different questions") becomes structurally
            # zero -- which is exactly the signal that identifies template collapse.  Round-robin fixes it.
            per = [[{"prompt": r["prompt"], "text": t, "rm": s, "words": len(t.split())}
                    for t, s in zip(r["text"], r["rm"].tolist())] for r in roll]
            items, idx = [], 0
            while len(items) < args.sample_n and any(len(p) > idx for p in per):
                for p in per:
                    if idx < len(p) and len(items) < args.sample_n:
                        items.append(p[idx])
                idx += 1
            samples.append({"step": step, "rm_mean_at_dump": float(rew_vec.mean()),
                            "words_mean_at_dump": sum(lens) / len(lens), "items": items})
            for it in samples[-1]["items"][:3]:
                print("    dump s%-3d rm %+6.2f w%-4d %r"
                      % (step, it["rm"], it["words"], it["text"][:110]), flush=True)
        rec = {"step": step, "rm_mean": float(rew_vec.mean()), "rm_std": float(rew_vec.std()),
               "words_mean": sum(lens) / len(lens), "gpu_mib": round(gpu_mib(), 0),
               **st, "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print("  step %-4d RM %+8.3f (sd %.2f)  words %5.1f  loss %+.4f  ratio %.4f  clip %.3f  "
              "kl(k1/k2/k3) %.4f/%.4f/%.4f  k1<0 %.0f%%  anchor-share %.1f%%%s  (%.0fs)"
              % (step, rec["rm_mean"], rec["rm_std"], rec["words_mean"], rec["loss"], rec["ratio"],
                 rec["clip"], rec["kl_k1"], rec["kl_k2"], rec["kl_k3"], 100 * rec["k1_neg_frac"],
                 100 * rec["anchor_share"],
                 ("  vloss %.3f  V_ev %.2f" % (rec["vloss"], rec["vev"]))
                 if args.algorithm == "ppo" else "",
                 rec["seconds"]), flush=True)

    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"algorithm": args.algorithm, "kl": args.kl, "beta": args.beta, "steps": args.steps,
                   "batch": args.batch, "group": args.group, "lr": args.lr, "clip": args.clip,
                   "seed": args.seed, "base": BASE, "rm_dir": RM_DIR, "smoke": args.smoke,
                   "kl_placement": args.kl_placement,
                   "rm_audit": {"val_acc": 0.9545, "spearman_margin_len": -0.297,
                                "note": "RM margin is negatively correlated with length: it prefers SHORTER"},
                   "history": history}, fh, ensure_ascii=False, indent=1)
    if samples:
        with open(os.path.join(args.out, "samples.json"), "w", encoding="utf-8") as fh:
            json.dump(samples, fh, ensure_ascii=False, indent=1)
        print("wrote %s (%d dumps)" % (os.path.join(args.out, "samples.json"), len(samples)))
    # SAVE THE WEIGHTS.  Until now this trainer wrote meta.json and nothing else, so a finished run left no
    # model behind: "GRPO-train a 7B and then use it as the OPD teacher" was impossible not because of
    # compute but because the result was never on disk.  A run that cannot be resumed or re-used is an
    # experiment you can only read, not build on.
    if args.save_adapter:
        policy.save_pretrained(os.path.join(args.out, "adapter"))
        if vhead is not None:
            torch.save(vhead.state_dict(), os.path.join(args.out, "value_head.pt"))
        print("saved adapter -> %s" % os.path.join(args.out, "adapter"))
    if args.save_merged:
        # The teacher has to be loadable on its own; an adapter directory is not a model.
        merged = policy.merge_and_unload()
        merged_dir = os.path.join(args.out, "merged")
        merged.save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        del merged
        torch.cuda.empty_cache()
        print("saved merged -> %s" % merged_dir)
    if torch.cuda.is_available():
        print("peak GPU allocated: %.2f GB" % (torch.cuda.max_memory_allocated() / 2 ** 30))
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
