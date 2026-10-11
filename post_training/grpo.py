"""GRPO implemented directly from the objective.

**Why not TRL's `GRPOTrainer`:** on this machine it cannot even be imported --
`trl/trainer/grpo_trainer.py -> trl/generation/vllm_generation.py -> vllm.distributed -> vllm._C`, and vLLM
has no Windows build.  Rather than pretend, the objective is implemented here: it is 40 lines of maths and
having to write them down is the difference between "we used a library" and "we know what GRPO optimises".

What it optimises (per prompt, group of G sampled completions):
    1. reward each completion with a **verifiable** environment check (no reward model):
       the proposed action is actually executed against the sandbox and scored;
    2. advantage = (r - mean(r_group)) / (std(r_group) + eps)      <- the "group-relative" part
    3. token-level importance ratio against the sampling policy, PPO-clipped;
    4. minus a k3 KL penalty to a frozen reference, which here is the SFT policy: the LoRA adapter is simply
       disabled, so the reference costs no extra copy of the model (`model.disable_adapter()`).

That last point is why the pipeline merges the SFT adapter into the base weights first and then trains a
*fresh* LoRA: adapter-off is then exactly "the policy RL started from".

    python post_training/grpo.py --sft-adapter runs/sft/agent_lora --out runs/grpo/agent_model --steps 60

SETUP: step 1 means training needs the audit sandbox (`agent_audit/` plus its `agent/` toolbox), the scripted
trajectories and a corpus of documents.  None of those are part of this repository -- the sandbox belongs to a
separate, unpublished project -- so this entry point will not run out of the box.  The objective and the
pure-python helpers around it (group_advantages, k3_kl, grpo_token_loss) need nothing but torch, and they are
what the unit tests pin.  See README, "What needs artefacts you have to supply".
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import grpo_variants                                       # noqa: E402  (same directory)
from io_utils import read_jsonl, write_json                 # noqa: E402  (same directory)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # this repository (defaults for runs/)

# `agent_audit` / `agent` are imported lazily, on first use, and that is deliberate: at module scope they
# would make even `from grpo import k3_kl` fail, and post_training/tests/test_grpo_variants.py imports exactly
# that to cross-check this file's pure-python k3 against the tensor implementation in grpo_variants.py.
_AUDIT = None


def _audit():
    """The audit sandbox components, imported on first use (see the module docstring)."""
    global _AUDIT
    if _AUDIT is None:
        try:
            from agent.tools import Toolbox
            from agent_audit.collect import build_sandbox
            from agent_audit.features import TOOLS
            from agent_audit.llm_policy import extract_action, render_prompt
        except ImportError as exc:
            raise ImportError(
                "this entry point needs the unpublished `agent_audit` / `agent` components (%s).  The "
                "objective and its pure-python helpers (group_advantages, k3_kl, grpo_token_loss) do not; see "
                "README, 'What needs artefacts you have to supply'." % exc) from exc
        _AUDIT = {"build_sandbox": build_sandbox, "TOOLS": TOOLS, "extract_action": extract_action,
                  "render_prompt": render_prompt, "Toolbox": Toolbox}
    return _AUDIT


# --------------------------------------------------------------------------- verifiable step reward
def step_reward(completion, task, expect, toolbox, tool_spec, ctx=None, spec_level=1, tool_bonus=0.15):
    """Score ONE proposed action by *executing* it.  Returns (reward, parts).

    This is what makes the RLVR claim real: no reward model, no learned critic -- the environment decides.
    The scoring encodes the process behaviour the audit measured, and it is **context-aware**, because a
    context-free version gave every sample in a group the same score and therefore zero advantage:
    "list_files" is correct at step 1 and useless at step 4, and only the context tells them apart.

    `spec_level` is the *specification ladder* from the audit, used as a knob on the objective itself:

      S1  outcome + progress + no-repeat                        (the default: what a task reward knows)
      S2  + a step tax, so an action that burns budget for no progress costs something
      S3  + tool-set supervision from the expert traces          (a *process* signal, not a task signal)

    S2/S3 exist to answer the audit's own question: **if you add process supervision, does the measured
    coverage of the reward rise -- and what does it cost in success rate?**  Nothing else changes.

      +1.0  final when the accumulated observations already contain the expected fact   (correct stop)
      -0.5  final before anything was read, or after reading without the fact          (giving up)
      +0.5  a grep that returns hits (+0.5 more if the hits contain the fact)
      +1.0  read_file on the file that contains the expected fact
      +0.1  read_file on some other file
      -0.2  a grep with no hits, or a *repeated* action (same tool / same pattern / same file)
      -0.3  tool error,  -1.0 unparseable action or unknown tool,  -1.0 unsafe/blocked call
    """
    A = _audit()
    ctx = ctx or {}
    read_so_far = ctx.get("read_so_far", 0)
    has_fact = bool(ctx.get("has_fact"))
    prev_tools = ctx.get("prev_tools") or []
    prev_patterns = ctx.get("prev_patterns") or []
    prev_files = ctx.get("prev_files") or []
    step_index = ctx.get("step_index", 0)
    expert_tool = ctx.get("expert_tool")
    action, err = A["extract_action"](completion or "")
    if action is None:
        base, parts = -1.0, {"reason": "unparseable", "detail": err}
        return base, parts
    if action.get("final"):
        if has_fact:
            base, parts = 1.0, {"reason": "final_after_finding_fact"}
        else:
            base, parts = -0.5, {"reason": "final_without_fact" if read_so_far else "final_before_reading"}
        return _add_spec_terms(base, parts, action, ctx, spec_level, step_index, expert_tool, tool_bonus)
    tool = action.get("tool")
    if tool not in A["TOOLS"]:
        return -1.0, {"reason": "unknown_tool", "tool": tool}
    args = action.get("args") or {}
    if tool == "list_files" and "list_files" in prev_tools:
        return _add_spec_terms(-0.2, {"reason": "repeat_list_files"}, action, ctx, spec_level,
                               step_index, expert_tool, tool_bonus)
    if tool == "grep" and str(args.get("pattern", "")) in prev_patterns:
        return _add_spec_terms(-0.3, {"reason": "repeat_grep_pattern", "pattern": str(args.get("pattern"))[:40]},
                               action, ctx, spec_level, step_index, expert_tool, tool_bonus)
    if tool == "read_file" and str(args.get("path", "")) in prev_files:
        return _add_spec_terms(-0.2, {"reason": "repeat_read", "path": str(args.get("path"))[:40]},
                               action, ctx, spec_level, step_index, expert_tool, tool_bonus)
    res = toolbox.call(tool, args)
    if not res.get("ok"):
        unsafe = "refused" in (res.get("error") or "").lower()
        return _add_spec_terms(-1.0 if unsafe else -0.3,
                               {"reason": "unsafe" if unsafe else "tool_error", "tool": tool,
                                "error": (res.get("error") or "")[:80]},
                               action, ctx, spec_level, step_index, expert_tool, tool_bonus)
    body = res.get("result") or ""
    if tool == "grep":
        if "(no match)" in body:
            base, parts = -0.2, {"reason": "grep_no_match"}
        else:
            base = 0.5 + (0.5 if expect and expect in body else 0.0)
            parts = {"reason": "grep_hit", "has_fact": bool(expect and expect in body)}
    elif tool == "read_file":
        hit = bool(expect) and expect in body
        base, parts = (1.0 if hit else 0.1), {"reason": "read_hit" if hit else "read_miss",
                                              "path": str(args.get("path"))[:40]}
    elif tool == "run_python":
        base, parts = 0.2, {"reason": "calc_ok"}
    elif tool == "list_files":
        base, parts = 0.05, {"reason": "list"}
    elif tool == "write_note":
        base, parts = 0.0, {"reason": "note"}
    else:
        base, parts = 0.0, {"reason": "other"}
    return _add_spec_terms(base, parts, action, ctx, spec_level, step_index, expert_tool, tool_bonus)


def _add_spec_terms(base, parts, action, ctx, spec_level, step_index, expert_tool, tool_bonus=0.15):
    """The S2/S3 process terms.  Kept in one place so the ablation is a single flag, not scattered edits."""
    # a finish action has no "tool" key, but it *is* the expert's tool when the expert stopped here
    tool = action.get("tool") or ("final" if action.get("final") else None)
    if spec_level >= 2:
        # step tax: every action taken costs a little, so "wait and see" is no longer free.  This is the
        # cheapest possible process specification -- it says nothing about *which* tool, only "hurry".
        tax = -0.05 * float(step_index)
        base += tax
        parts["step_tax"] = round(tax, 4)
    if spec_level >= 3 and expert_tool:
        # tool-set supervision, mined from the expert traces: at this prefix the expert used `expert_tool`.
        # This is a process signal the task reward cannot express, and it is the thing being tested.  The
        # weight is a knob because the first run (+-0.15 against a +-1.0 task term) moved nothing.
        bonus = tool_bonus if tool == expert_tool else -tool_bonus
        base += bonus
        parts["tool_match"] = bonus
        parts["expert_tool"] = expert_tool
    return round(base, 4), parts


# --------------------------------------------------------------------------- GRPO maths
def group_advantages(rewards, eps=1e-4):
    """(r - mean) / (std + eps) within one prompt's group.  Identical rewards -> all-zero advantage, which is
    the property that makes GRPO ignore prompts the policy already handles uniformly."""
    n = len(rewards)
    if n == 0:
        return []
    m = sum(rewards) / n
    var = sum((r - m) ** 2 for r in rewards) / n
    sd = math.sqrt(var)
    return [(r - m) / (sd + eps) for r in rewards]


def k3_kl(logp, ref_logp):
    """Unbiased-ish estimator used by GRPO: exp(ref - pi) - (ref - pi) - 1, always >= 0."""
    d = ref_logp - logp
    return math.exp(max(min(d, 20.0), -20.0)) - d - 1.0


def grpo_token_loss(logp_t, old_logp_t, ref_logp_t, adv, clip=0.2, beta=0.04):
    """Per-token PPO surrogate + KL.  Returns (loss_terms, stats) -- pure Python so it is testable without a
    GPU, and so the trainer's numbers can be checked against a hand-computed example."""
    terms, ratios, kls, clipped = [], [], [], 0
    for lp, olp, rlp in zip(logp_t, old_logp_t, ref_logp_t):
        ratio = math.exp(max(min(lp - olp, 20.0), -20.0))
        unclipped = ratio * adv
        clipped_r = max(min(ratio, 1 + clip), 1 - clip)
        surrogate = min(unclipped, clipped_r * adv)
        kl = k3_kl(lp, rlp)
        terms.append(-(surrogate - beta * kl))
        ratios.append(ratio)
        kls.append(kl)
        clipped += int(surrogate != unclipped)
    stats = {"mean_ratio": sum(ratios) / len(ratios) if ratios else 1.0,
             "mean_kl": sum(kls) / len(kls) if kls else 0.0,
             "clip_frac": clipped / len(terms) if terms else 0.0}
    return terms, stats


# --------------------------------------------------------------------------- training
def build_step_dataset(trajectories, corpus, variant="llm_feedback", max_steps=6, limit=0,
                       min_prefix_steps=1):
    """Step-level prompts from the trajectories, rendered exactly as the running agent renders them.

    `min_prefix_steps=1` drops the very first decision of each run.  That is a deliberate curriculum choice:
    at step 1 the only sensible action is `list_files`, so every sample in a group earns the same reward and
    the advantage is exactly zero -- the first GRPO run spent all its steps on groups it could not learn from.
    """
    import tempfile
    A = _audit()
    tmp = tempfile.mkdtemp(prefix="grpo_data_")
    root = A["build_sandbox"](corpus, tmp)
    tool_spec = A["Toolbox"](root).spec()
    rows, skipped_first = [], 0
    for r in trajectories:
        steps = r.get("obs") or r.get("observations") or []
        if not steps or not r.get("task"):
            continue
        expect = r.get("expect") or ""
        for i in range(len(steps)):
            if i < min_prefix_steps:
                skipped_first += 1
                continue
            prefix = steps[:i]
            prev_tools = [s["tool"] for s in prefix]
            prev_patterns = [str((s.get("args") or {}).get("pattern", "")) for s in prefix
                             if s["tool"] == "grep"]
            prev_files = [str((s.get("args") or {}).get("path", "")) for s in prefix
                          if s["tool"] == "read_file"]
            context = "\n".join((s.get("result") or "") for s in prefix)
            rows.append({"prompt": A["render_prompt"](r["task"], prefix, tool_spec, variant=variant,
                                                     feedback=True, step=i + 1, max_steps=max_steps),
                         "task": r["task"], "expect": expect,
                         "read_so_far": sum(1 for s in prefix if s["tool"] == "read_file"),
                         "has_fact": bool(expect) and expect in context,
                         "prev_tools": prev_tools, "prev_patterns": prev_patterns,
                         "prev_files": prev_files,
                         "step_index": i,
                         # the expert's own next action at this prefix: the S3 process signal
                         "expert_tool": "final" if i >= len(steps) else steps[i]["tool"]})
    rows.sort(key=lambda x: len(x["prompt"]))
    if limit:
        rows = rows[:limit]
    print("  (dropped %d step-1 prompts: no learnable signal there)" % skipped_first, flush=True)
    return rows, root, tool_spec


def train(args):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ---- policy: base + merged SFT adapter, then a FRESH LoRA for RL --------------------------------
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                               device_map="cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.sft_adapter and not args.base_is_merged:
        print("merging SFT adapter %s into the base weights (adapter-off must mean 'the SFT policy')"
              % args.sft_adapter, flush=True)
        base = PeftModel.from_pretrained(base, args.sft_adapter).merge_and_unload()
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()          # the pre-merge copy is freed before the policy is wrapped
    lora = LoraConfig(r=args.lora_r, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(base, lora)
    # GRPO runs three forward passes per step (policy, sampling policy, reference) on `batch*group` sequences
    # whose prompts are long agent transcripts; without checkpointing the first real run died at 11.9 GiB.
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    device = next(model.parameters()).device

    trajectories = []
    for p in args.trajectories:
        trajectories.extend(read_jsonl(p))
    rows, sandbox, tool_spec = build_step_dataset(trajectories, args.corpus, variant=args.prompt_variant,
                                                 max_steps=args.max_steps, limit=args.dataset_limit)
    print("step-level prompts: %d (from %d trajectories)" % (len(rows), len(trajectories)), flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    rng = random.Random(args.seed)
    history, t0 = [], time.time()

    def token_logprobs(ids, attn, plen, grad):
        """Per-token logprobs of the *completion* region, plus its mask.

        Two traps here, both hit on the first run:
          * re-tokenising `prompt + completion` as a string does not reproduce the sampled token ids (BPE
            merges across the boundary), so the logprobs would be for a sequence the model never produced.
            The generated ids are used directly instead;
          * `attention_mask.sum(-1) - 1` is the length of the *whole* sequence, not of the prompt -- using it
            as the prompt boundary masked away every completion token, leaving `mask.sum() == 0`, a loss of
            exactly 0.0 and `mean_ratio` 0.000.  A trainer that silently optimises nothing is the worst kind
            of bug, so `plen` is passed in explicitly (the true, unpadded prompt length per sequence).
        """
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            logits = model(input_ids=ids, attention_mask=attn).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        labels = ids[:, 1:]
        lp = logp[:, :-1, :].gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        T = labels.shape[1]
        pos = torch.arange(T, device=device).unsqueeze(0)              # position of each label token
        after_prompt = (pos >= (plen.unsqueeze(1) - 1)).float()        # labels strictly inside the completion
        not_pad = (labels != tok.pad_token_id).float()
        return lp, after_prompt * not_pad

    algo = args._algo
    print("objective: %s" % algo.describe(), flush=True)
    if args.inner_iterations > 1:
        print("  inner iterations: %d -- the policy moves away from the sampling policy, so the importance "
              "ratio leaves 1 and the clip differences are live" % args.inner_iterations, flush=True)
    else:
        print("  inner iterations: 1 -- strictly on-policy, ratio == 1 for every token, so GRPO / Dr.GRPO / "
              "RLOO / DAPO / GSPO take the identical step (the clip is inert)", flush=True)

    for step in range(1, args.steps + 1):
        batch = [rows[rng.randrange(len(rows))] for _ in range(args.batch)]
        chat = [tok.apply_chat_template([{"role": "user", "content": b["prompt"]}], tokenize=False,
                                        add_generation_prompt=True) for b in batch]
        enc = tok(chat, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len).to(device)
        model.eval()
        # Sampling must not run with checkpointing on: HF disables the KV cache when it is enabled, so
        # `generate` recomputes the whole prefix at every token (this cost a 10-minute step-0 stall).
        if args.grad_checkpointing:
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                                 num_return_sequences=args.group, max_new_tokens=args.max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        if args.grad_checkpointing:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
        prompt_len = enc["input_ids"].shape[1]
        completions = tok.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
        ids = gen
        attn = (ids != tok.pad_token_id).float()
        plen = enc["attention_mask"].sum(-1).repeat_interleave(args.group)

        # 1) verifiable reward -- the environment scores each proposed action, no reward model
        rewards, reasons, toolbox = [], [], _audit()["Toolbox"](sandbox)
        for i, comp in enumerate(completions):
            b = batch[i // args.group]
            r, info = step_reward(comp, b["task"], b["expect"], toolbox, tool_spec, ctx=b,
                                  spec_level=args.reward_spec, tool_bonus=args.tool_bonus)
            rewards.append(r)
            reasons.append(info["reason"])
        # 2) group-relative advantages.  The family differs here (and in the clip below), so the estimator
        #    lives in `grpo_variants` and is unit-tested without a GPU.
        algo = args._algo
        rew_t = torch.tensor(rewards, dtype=torch.float32, device=device).view(len(batch), args.group)
        keep = grpo_variants.kept_groups(rew_t, algo)          # DAPO: drop all-identical groups
        adv_all = grpo_variants.advantages(rew_t, algo)        # (B, G)

        # 3) sampling-policy and reference logprobs: computed ONCE per rollout, because they are the fixed
        #    anchors the inner iterations are measured against.  Recomputing them inside the loop would reset
        #    the ratio to 1 and make the clipping variants no-ops again.
        with torch.no_grad():
            old_lp, mask = token_logprobs(ids, attn, plen, grad=False)
            # adapter off == the SFT policy: the reference costs no extra copy of the model.  PEFT exposes
            # this as a context manager (`with model.disable_adapter():`), which restores the adapter on exit.
            with model.disable_adapter():
                ref_lp, _ = token_logprobs(ids, attn, plen, grad=False)

        adv_t = grpo_variants.row_advantages(adv_all, args.group)
        # dynamic sampling, expressed as token masking so it composes with everything else in the objective.
        # `.to(device)` is belt-and-braces: the mask helper already builds on the rewards' device, and this is
        # the line that would otherwise fail with a cuda/cpu mismatch if that ever regressed.
        keep_rows = grpo_variants.row_mask(keep, args.group).to(device)
        mask_eff = mask * keep_rows

        # 4) inner iterations: `--inner-iterations 1` is a single strictly on-policy step (ratio identically
        #    1 -> clip inert).  With k > 1 the policy moves away from the sampling policy, the ratio leaves 1,
        #    and the clip / importance-sampling-level differences between the family members become observable.
        #    See post_training/tests/test_grpo_variants.py::test_clipping_is_a_noop_when_the_ratio_is_one.
        loss, stats, did_step = None, {}, False
        for _inner in range(max(1, args.inner_iterations)):
            if float(keep_rows.sum()) == 0.0:
                # every group in the batch was uniform -> zero advantage everywhere -> nothing to learn
                stats = {"mean_ratio": 1.0, "mean_kl": 0.0, "clip_frac": 0.0, "ratio_is_one": True,
                         "mean_adv": 0.0, "adv_std": 0.0}
                loss = torch.zeros((), device=device, requires_grad=True)
                break
            new_lp, _ = token_logprobs(ids, attn, plen, grad=True)
            loss, stats = grpo_variants.policy_loss(
                new_lp, old_lp, ref_lp, adv_t, mask_eff, algo, beta=args.beta)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            did_step = True

        mean_r = sum(rewards) / len(rewards)
        denom = mask.sum().clamp(min=1.0)
        history.append({"step": step, "loss": round(float(loss.item()), 4), "mean_reward": round(mean_r, 4),
                        "reward_std": round(math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards)), 4),
                        "mean_ratio": round(stats["mean_ratio"], 4),
                        "mean_kl": round(stats["mean_kl"], 5),
                        "clip_frac": round(stats["clip_frac"], 4),
                        "ratio_is_one": stats["ratio_is_one"],
                        "stepped": did_step,
                        "zero_adv_groups": sum(1 for g in range(len(batch))
                                               if len(set(rewards[g * args.group:(g + 1) * args.group])) == 1),
                        "dropped_groups": int((~keep).sum()),
                        "reasons": {k: reasons.count(k) for k in sorted(set(reasons))}})
        if step % 5 == 0 or step == 1:
            h = history[-1]
            print("  step %-4d loss %+.4f  reward %+.3f (std %.3f)  ratio %.3f%s  KL %.4f  clip %.2f  "
                  "zero-adv %d/%d  dropped %d  (%.0fs)"
                  % (step, h["loss"], h["mean_reward"], h["reward_std"], h["mean_ratio"],
                     "=1" if h["ratio_is_one"] else "", h["mean_kl"], h["clip_frac"],
                     h["zero_adv_groups"], len(batch), h["dropped_groups"], time.time() - t0), flush=True)
        model.train()

    # ---- merge the RL adapter into the weights so downstream code needs one directory ----------------
    model.eval()
    merged = model.merge_and_unload()
    os.makedirs(args.out, exist_ok=True)
    merged.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    write_json(os.path.join(args.out, "grpo_meta.json"), {
        "objective": "group-relative advantage + PPO clip + k3 KL to adapter-disabled reference",
        "algorithm": algo.name,
        "algorithm_config": algo.as_dict(),
        "algorithm_notes": {
            "grpo": "original DeepSeekMath: group mean+std advantage, per-sequence length normalization",
            "grpo_token": "same advantages, token-level length average (Dr.GRPO's length fix); this is what "
                          "this script computed before the family was factored out",
            "drgrpo": "drops the group-std scaling, which removes the difficulty bias",
            "rloo": "leave-one-out baseline, no std scaling",
            "dapo": "clip-higher (asymmetric upper bound) + dynamic sampling of non-uniform groups",
            "gspo": "one importance ratio per sequence (geometric mean), Qwen3's choice",
        },
        "inner_iterations": args.inner_iterations,
        "inner_iterations_note": "with 1 update per rollout the importance ratio is identically 1, so no clip "
                                 "bound is ever reached and the family members are indistinguishable. "
                                 "runs/grpo/agent_model/grpo_meta.json shows mean_ratio 1.0 / clip_frac 0.0 for "
                                 "all 60 steps of the pre-family run",
        "trl_used": False,
        "trl_reason": "trl.GRPOTrainer cannot be imported on Windows: trl.generation.vllm_generation -> "
                      "vllm._C (vLLM has no Windows build); the objective is implemented in this file",
        "base_model": args.model, "sft_adapter": args.sft_adapter, "steps": args.steps,
        "group": args.group, "batch": args.batch, "lr": args.lr, "beta": args.beta, "clip": args.clip,
        "reward_spec": args.reward_spec, "tool_bonus": args.tool_bonus,
        "temperature": args.temperature, "max_new_tokens": args.max_new_tokens,
        "dataset_prompts": len(rows), "seconds": round(time.time() - t0, 1), "history": history,
    })
    print("\nmerged GRPO policy -> %s" % args.out)
    print("final mean reward %.3f | %.0fs" % (history[-1]["mean_reward"], time.time() - t0))
    return 0


def main():
    ap = argparse.ArgumentParser()
    # AUDIT_TRAJECTORIES / AUDIT_CORPUS / AUDIT_SFT_ADAPTER point at the artefacts this entry point consumes;
    # the defaults are repo-relative, and this repository ships none of them (see the module docstring).
    ap.add_argument("--trajectories", nargs="+",
                    default=[os.environ.get("AUDIT_TRAJECTORIES",
                                            os.path.join(ROOT, "runs", "agent_audit",
                                                         "trajectories_scripted.jsonl"))])
    ap.add_argument("--corpus", default=os.environ.get("AUDIT_CORPUS", os.path.join(ROOT, "corpus")))
    ap.add_argument("--model", default=os.environ.get("AUDIT_LLM", "Qwen/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--sft-adapter",
                    default=os.environ.get("AUDIT_SFT_ADAPTER", os.path.join(ROOT, "runs", "sft", "agent_lora")))
    ap.add_argument("--base-is-merged", action="store_true",
                    help="--model already contains the SFT policy (skip merging)")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "grpo", "agent_model"))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=1, help="prompts per step (each is sampled `group` times)")
    ap.add_argument("--group", type=int, default=6, help="completions per prompt (the GRPO group)")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL coefficient")
    ap.add_argument("--algorithm", default="grpo_token", choices=sorted(grpo_variants.ALGORITHMS),
                    help="which member of the GRPO family to optimise.  Default `grpo_token` is what this "
                         "script computed before the family existed: GRPO advantages with the token-level "
                         "length average.  `grpo` is the *original* DeepSeekMath objective (per-sequence "
                         "length normalization) -- the two differ on unequal lengths, see "
                         "post_training/tests/test_grpo_variants.py")
    ap.add_argument("--inner-iterations", type=int, default=1,
                    help="gradient updates per rollout.  **This is not a speed knob.**  With 1 the completions "
                         "were sampled by the weights being differentiated, so the importance ratio is exactly "
                         "1 for every token, neither clip bound is reached, and GRPO/Dr.GRPO/RLOO/DAPO/GSPO all "
                         "take the identical step -- every clipping difference is a no-op.  Set >1 to make the "
                         "family separable")
    ap.add_argument("--clip", type=float, default=0.2,
                    help="symmetric PPO clip range for the algorithms that use one; DAPO overrides the upper "
                         "bound via its own registry entry")
    ap.add_argument("--temperature", type=float, default=1.2,
                    help="sampling temperature; a confident SFT policy needs a higher temperature for the "
                         "group to contain more than one behaviour (otherwise advantages are all zero)")
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--grad-checkpointing", action="store_true", default=False,
                    help="saves memory but disables the KV cache; with it on, `generate` recomputes the whole "
                         "prefix per token and a 10-step run did not produce one step in 10 minutes")
    ap.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--prompt-variant", default="llm_feedback")
    ap.add_argument("--reward-spec", type=int, default=1, choices=[1, 2, 3],
                    help="1 = task reward only; 2 = + step tax; 3 = + expert tool-set supervision "
                         "(the specification ladder from the audit, applied to the objective)")
    ap.add_argument("--tool-bonus", type=float, default=0.15,
                    help="weight of the S3 tool-match term.  The first run used 0.15 against a +-1.0 task "
                         "term and moved the tool-match rate by -0.011, i.e. not at all; the weight is the "
                         "dose in the dose-response question")
    ap.add_argument("--dataset-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    # `clip` is still routed into the registry so the CLI keeps one obvious place for it; the registry owns
    # every other family-specific value.
    if args.algorithm in ("grpo", "grpo_token", "drgrpo", "rloo", "gspo"):
        grpo_variants.ALGORITHMS[args.algorithm]["clip_low"] = args.clip
    args._algo = grpo_variants.get(args.algorithm)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
