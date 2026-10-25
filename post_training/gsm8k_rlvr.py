"""GSM8K + GRPO: the canonical RLVR setup, on data an interviewer recognises.

Why this file exists next to `post_training/grpo.py`: that trainer is **step-level** -- one completion is one
tool call, and the reward comes from executing it.  GSM8K is **response-level**: one completion is a whole
reasoning chain, and the reward is whether the final number is right.  The two share nothing but the objective,
and the objective already lives in `post_training/grpo_variants.py`, so this file is the thin layer that feeds
it.

The point of running this benchmark rather than a bespoke one: every number here is comparable to something the
reader has already seen.  GSM8K is the standard RLVR task -- verifiable outcome reward, no reward model, no
critic -- and GRPO on GSM8K is the experiment DeepSeekMath introduced GRPO for.  A result on it needs no
explanation; a result on a synthetic company handbook needs a paragraph of it.

Reward (verifiable, no model): extract the number after `####` from the completion and compare it to the
reference.  Nothing else.  That is the whole RLVR claim, and it is why this trains on one GPU.

Data: `data/gsm8k/{train,test}.jsonl`, the original OpenAI release (MIT), NOT committed here.  Fetch it with
`python post_training/gsm8k_rlvr.py --stage fetch` -- GitHub raw works where the HF Hub does not.

    python post_training/gsm8k_rlvr.py --stage fetch
    python post_training/gsm8k_rlvr.py --stage eval  --limit 200
    python post_training/gsm8k_rlvr.py --stage train --steps 100 --algorithm drgrpo
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # this repository (defaults for data/ and runs/)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import grpo_variants                           # noqa: E402  (same directory)

# GSM8K_DATA overrides where {train,test}.jsonl live; `--stage fetch` downloads them there.  The data is
# the original OpenAI release (MIT) and is NOT committed -- see README.
DATA = os.environ.get("GSM8K_DATA", os.path.join(ROOT, "data", "gsm8k"))
RAW = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data"
MODEL = os.environ.get("GSM8K_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

PROMPT = """Solve the problem. Think step by step, then give the final answer on its own last line in \
exactly this format:

#### <number>

Problem: {q}
"""

# Multiple choice needs its OWN prompt.  Measured: with the numeric prompt above, Qwen2.5-1.5B-Instruct
# answered MMLU by writing a paragraph of prose and emitted `#### <letter>` **0 times out of 12**, so the
# benchmark scored 0.000 -- a pure format failure wearing the costume of an incapable model.  Same lesson as
# the left/right padding bug: check the baseline before believing any number.
#
# The `#### <letter>` convention is kept so the same extraction machinery applies, and DeepSeek-R1's template
# does the same thing with `<think>`/`<answer>` (arXiv 2501.12948 Table 1) -- an explicit output contract is
# part of the method, not an implementation detail.
CHOICE_PROMPT = """Answer the multiple-choice question. Think briefly, then give the final answer on its \
own last line in exactly this format:

#### <letter>

Question: {q}
"""


def prompt_for(question, answer_type="numeric"):
    return (CHOICE_PROMPT if answer_type == "choice" else PROMPT).format(q=question)


# --------------------------------------------------------------------------- data
def fetch():
    import urllib.request
    os.makedirs(DATA, exist_ok=True)
    for fn in ("train.jsonl", "test.jsonl"):
        dst = os.path.join(DATA, fn)
        if os.path.exists(dst) and os.path.getsize(dst) > 1000:
            print("  have %s" % fn)
            continue
        url = "%s/%s" % (RAW, fn)
        print("  fetching %s" % url, flush=True)
        with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as fh:
            fh.write(r.read())
        print("  %s %.2f MB" % (fn, os.path.getsize(dst) / 1e6))


def load_split(name, data_dir=None):
    path = os.path.join(data_dir or DATA, "%s.jsonl" % name)
    if not os.path.exists(path):
        raise SystemExit("missing %s -- run --stage fetch first" % path)
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# --------------------------------------------------------------------------- verifiable reward
# The marker is mandatory -- but there are TWO standard ones and the model picks its own.
#
# This is the mirror image of the `tool_echo` finding in the agent half of this repo.  There, a verifier scored a
# run as SUCCESS when no document had been read (a false positive).  Here it scored a run as FAILURE when the
# answer was right: Qwen2.5-1.5B answers GSM8K with `\boxed{18}`, not `#### 18`, so a `####`-only parser
# reported 0.000 on 200 questions while the completions visibly solved the problems.  Both times the verifier was
# wrong and the model was not.
#
# Accepting both markers is not laxity, it is the difference between grading the ANSWER and grading obedience to
# an arbitrary string.  Real GSM8K harnesses try several patterns for the same reason.
_MARK = re.compile(r"####\s*(-?\\?\$?[\d,]*\.?\d+)")
_BOXED = re.compile(r"\\boxed\{\s*(-?\\?\$?[\d,]*\.?\d+)\s*\}")


def _clean(s):
    # strip the LaTeX escape as well as the currency sign: models write `\$1,500` inside `\boxed{}`
    return s.replace("\\", "").replace(",", "").replace("$", "").strip().rstrip(".")


def _last_marker(text):
    """The last `#### n` or `\\boxed{n}`, whichever appears later in the text.

    Taking the last by POSITION rather than preferring one pattern matters: reasoning restates intermediate
    numbers, so an early marker is not the answer.  With both patterns merged and sorted, a chain of thought
    that boxes an intermediate value and then gives the final one still grades on the final one.
    """
    text = text or ""
    hits = [(m.start(), _clean(m.group(1))) for m in _MARK.finditer(text)]
    hits += [(m.start(), _clean(m.group(1))) for m in _BOXED.finditer(text)]
    if not hits:
        return None
    hits.sort()
    return hits[-1][1]


def gold_number(answer):
    """GSM8K marks the reference answer with `#### <number>` on the last line."""
    return _last_marker(answer)


def pred_number(completion):
    """The model must put `#### <number>` at the end; the LAST marker wins.

    Taking the last match rather than the first matters: a chain of thought naturally restates intermediate
    numbers, and a model that says "#### 12" and then keeps going has not finished.  Grading the first marker
    would reward abandoning the format."""
    return _last_marker(completion)


def lenient_number(completion):
    """The marker if present; otherwise the single number on the model's **final non-empty line**.

    This is for REWARD SHAPING only, and it is deliberately narrower than the 2026-08 August scorer's rule
    ("the last number anywhere in the text").  That wider rule is fine as a *measurement* -- a separate
    diagnostic script (not part of this repository) still uses it, precisely because being lenient there is
    conservative -- but it is unsafe as a *reward*, because a chain of thought that ends with a check like
    `18 = 3 * 6` has its last number read as `6`.  A reward must not be able to pay for a wrong answer, so:

      * look only at the line the model actually ended on;
      * if that line contains more than one number, the commitment is AMBIGUOUS -> return None (pay nothing).

    Failing closed matters: an ambiguous read can only WITHHOLD credit, never grant it.  "Tolerate format,
    do not tolerate answers."
    """
    p = _last_marker(completion)
    if p is not None:
        return p
    lines = [ln for ln in (completion or "").splitlines() if ln.strip()]
    if not lines:
        return None
    nums = re.findall(r"-?\d+\.?\d*", lines[-1])
    if len(nums) != 1:
        return None
    return nums[0]


def _num_eq(p, gold):
    if p is None or gold is None:
        return False
    try:
        return abs(float(p) - float(gold)) < 1e-6
    except ValueError:
        return p == gold


def is_correct(completion, gold):
    return _num_eq(pred_number(completion), gold)


def is_correct_lenient(completion, gold):
    return _num_eq(lenient_number(completion), gold)


# --------------------------------------------------------------- multiple-choice answers (general data)
# MMLU / ARC keys are single letters, and a letter will never match `_MARK`'s numeric pattern, so a choice
# dataset scored with the numeric extractor would read as 0.000 -- the same class of silent failure as padding
# on the wrong side.  Same convention (`#### X`), different alphabet.
def _last_choice(text):
    hits = []
    for m in re.finditer(r"####\s*\(?([A-Za-z])\)?", text or ""):
        hits.append((m.start(), m.group(1).upper()))
    for m in re.finditer(r"\\boxed\{\s*\(?([A-Za-z])\)?\s*\}", text or ""):
        hits.append((m.start(), m.group(1).upper()))
    if not hits:
        return None
    hits.sort()
    return hits[-1][1]


def gold_choice(answer):
    return _last_choice(answer)


def pred_choice(completion):
    return _last_choice(completion)


def is_correct_choice(completion, gold):
    p = pred_choice(completion)
    return p is not None and gold is not None and p == str(gold).strip().upper()


def gold_of(answer, answer_type="numeric"):
    return gold_choice(answer) if answer_type == "choice" else gold_number(answer)


def correct_of(completion, gold, answer_type="numeric"):
    return is_correct_choice(completion, gold) if answer_type == "choice" else is_correct(completion, gold)


def reward_for(completion, gold, mode="strict", partial_credit=0.5, answer_type="numeric"):
    """The RLVR reward for one rollout.

    `strict`  : 1.0 iff correctly formatted AND correct, else 0.  This is the historical behaviour.
    `partial` : the same 1.0, but a rollout whose arithmetic is right while its FORMAT is wrong still earns
                `partial_credit`.

    Why `partial` exists -- measured, not assumed.  Under `strict`, ~50% of rollouts score 0 purely for
    missing the marker, while the half that carries a marker is already ~73% correct.  So almost all of the
    reward VARIANCE is about format, and RL puts its gradient where the variance is: the marker rate went
    50.4% -> 97.8% while accuracy *given* a marker moved only 0.730 -> 0.736.  Paying for the number without
    paying for the marker moves the variance back onto the arithmetic, which is what the run is for.
    """
    if correct_of(completion, gold, answer_type):
        return 1.0
    # partial credit is defined for NUMERIC answers only: the format gate being softened was "emitted a
    # `#### <number>`", and `lenient_number` is a numeric reader.  Extending it to letters would need its own
    # fail-closed rule, and quietly reusing the numeric one would be the kind of silent conflation this file
    # keeps warning about.
    if mode == "partial" and answer_type == "numeric" and is_correct_lenient(completion, gold):
        return float(partial_credit)
    return 0.0


# --------------------------------------------------------------------------- model
def load_tokenizer(model_name):
    """Tokenizer with LEFT padding.  Split out from `load_model` so the padding invariant can be tested without
    loading 3 GB of weights -- a guard that costs a minute gets skipped, and this guard is the one that would
    have caught the 0.000 baseline immediately."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # LEFT padding, not right.  A decoder-only model continues from the last token, so a row that HAS a pad
    # continues from the pad and emits word salad instead of a solution.  Measured, not assumed
    # (`bench/pad_probe.py`, `runs/pad_probe/REPORT_ZERO_PASS.md`): right padding costs **28.0 pp**
    # (0.3550 -> 0.0750 at 512 new tokens), and the damage is confined to the PADDED rows.
    #
    # It is NOT what produced the historical 0.000, which an earlier version of this comment claimed.  The
    # longest row of each batch has no pad, so it is untouched: under either padding side its completion is
    # byte-identical (25/25 batches at both 512 and 320 new tokens) and its first generated token is EOS in
    # 0/25 rows.  With the `####`-only parser this file then had, accuracy was exactly 0.000 under LEFT
    # padding too -- the zero was the parser, and it only moved once `\boxed{}` was accepted.  Three bugs were
    # live at once; fixing the padding first changed nothing, which is the tell that it never caused the zero.
    # A number that lands on exactly 0 is a pipeline bug, and one bug rarely pins it to exactly 0.
    tok.padding_side = "left"
    return tok


def load_model(model_name, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM
    tok = load_tokenizer(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda" if torch.cuda.is_available() else "cpu")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model


# --------------------------------------------------------------------------- eval
def evaluate(tok, model, rows, limit, max_new_tokens, temperature=0.0, batch=8, show=0, items_path=None,
             answer_type="numeric"):
    import torch
    model.eval()
    rows = rows[:limit] if limit else rows
    correct, shown = 0, 0
    items = {}
    t0 = time.time()
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        prompts = [prompt_for(r["question"], answer_type) for r in chunk]
        chat = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                        add_generation_prompt=True) for p in prompts]
        enc = tok(chat, return_tensors="pt", padding=True, truncation=True,
                  max_length=1024).to(model.device)
        gen = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id}
        if temperature and temperature > 0:
            gen.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**enc, **gen)
        comps = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, (r, c) in enumerate(zip(chunk, comps)):
            at = r.get("answer_type") or answer_type          # per-row, same rule as training
            gold = gold_of(r["answer"], at)
            # the stored `pred` must be the SAME reader that `correct_of` used, or the saved artifact
            # disagrees with the reported number.  It was hardcoded to the numeric reader, so a choice run
            # saved `pred="1"` (a digit scraped from the text) for a question scored on a LETTER.
            pred = pred_choice(c) if at == "choice" else pred_number(c)
            ok = correct_of(c, gold, at)
            correct += int(ok)
            # per-item records are what a paired test needs: two aggregate accuracies taken on the same items
            # cannot be compared without knowing WHICH items changed, which is the whole point of McNemar.
            items[str(i + j)] = {"gold": gold, "pred": pred, "correct": bool(ok),
                                 "question": r["question"][:120]}
            if show and shown < show:
                shown += 1
                print("    Q: %s\n    gold=%s pred=%s ok=%s\n    ...%s\n"
                      % (r["question"][:90], gold, pred, ok, c.strip().replace("\n", " ")[-150:]))
        if i % (batch * 8) == 0:
            done = min(i + batch, len(rows))
            print("    %d/%d  acc %.3f  (%.0fs)" % (done, len(rows), correct / done, time.time() - t0),
                  flush=True)
    if items_path:
        os.makedirs(os.path.dirname(os.path.abspath(items_path)), exist_ok=True)
        with open(items_path, "w", encoding="utf-8") as fh:
            json.dump({"n": len(rows), "correct": correct, "accuracy": correct / max(1, len(rows)),
                       "items": items}, fh, ensure_ascii=False, indent=1)
        print("    wrote %s" % items_path)
    return correct, len(rows)


# --------------------------------------------------------------------------- GRPO on GSM8K
def train(args):
    import torch
    from peft import LoraConfig, get_peft_model

    # `--seed` used to control ONLY the data order (`random.Random(args.seed)` below), while the torch RNG was
    # never seeded and `generate` was never given `generator=`.  So two runs at `--seed 0` sampled DIFFERENT
    # rollouts, and every "same seed, one field changed" comparison silently carried an extra source of
    # variation on top of the variable under test.  Found when two identically configured gate runs disagreed
    # on step-1 group accuracy (0.500 vs 0.250).  This must come before the model/LoRA are built so that weight
    # initialisation is reproducible too.
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    # Sampling determinism alone is not enough: after a couple of optimiser steps two identically configured
    # runs still diverge (measured: step-1 group acc matched at 0.250/0.250, by step 3 it was 0.5 vs 0.75).
    # That residue is GPU kernel nondeterminism in the backward pass, so the A/B noise floor is NOT zero and
    # any effect smaller than it is uninterpretable.  These flags remove what can be removed cheaply; the
    # honest response to the rest is a same-config replicate arm rather than a claim of bitwise reproducibility.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:                                    # older torch, or an op with no deterministic path
        print("use_deterministic_algorithms unavailable: %s" % e, flush=True)

    algo = grpo_variants.get(args.algorithm)
    if args.clip_low is not None:
        # `Algorithm` copies its fields off the registry dict, so an override is a plain setattr and the
        # `clip_upper` property follows automatically.  Passing a huge value (1e9) turns PPO clipping OFF
        # while leaving every other term identical -- the only clean way to ablate the trust region itself.
        algo.clip_low = args.clip_low
        algo.clip_high = args.clip_low
    print("objective: %s" % algo.describe(), flush=True)
    if args.clip_low is not None:
        print("clip override: symmetric +-%.3g  (PPO clipping %s)"
              % (args.clip_low, "DISABLED" if args.clip_low > 1.0 else "enabled"), flush=True)
    tok, model = load_model(args.model)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=list(args.lora_targets)))
    # Print the targets that were ACTUALLY applied.  A first version of the --lora-targets flag was added
    # to the CLI but line 233 kept the hardcoded list, so an A/B on target modules silently ran the same
    # configuration twice and "found no difference".  Never let a knob be invisible in the log.
    print("LoRA targets: %s  (r=%d)" % (",".join(args.lora_targets), args.lora_r), flush=True)
    print("reward mode: %s%s" % (args.reward_mode,
                                 "" if args.reward_mode == "strict"
                                 else "  (unmarked-but-correct credit = %g)" % args.partial_credit), flush=True)
    model.print_trainable_parameters()
    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    rows = load_split("train")
    rng = random.Random(args.seed)
    opt.zero_grad()
    history, t0 = [], time.time()

    def logprobs(ids, attn, cut, grad):
        """Per-token logprobs of the COMPLETION region, plus its mask.

        `cut` is the label index at which the completion starts.  With left padding every row's prompt occupies
        exactly the same width (`enc["input_ids"].shape[1]`), so labels are shifted one place and the first
        completion label sits at `cut = prompt_width - 1`.  Deriving it from `attention_mask.sum()` would be
        wrong here: that is the *unpadded* prompt length, which for a left-padded batch does not locate the
        boundary at all.
        """
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            # NOTE: no `.float()` on the whole tensor.  Upcasting (B, T, V) to fp32 and then taking a full
            # log_softmax materialises two ~3.5 GB tensors, and the grad path RETAINS the second one for
            # backward (plus its gradient) -- ~10 GB on this one line, which is what pushed the mixing runs
            # past the card and into host memory.
            logits = model(input_ids=ids, attention_mask=attn).logits
        labels = ids[:, 1:]
        lgt = logits[:, :-1, :]
        if getattr(args, "logprob_mode", "lean") == "full":
            logp = torch.log_softmax(logits.float(), dim=-1)
            lp = logp[:, :-1, :].gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        else:
            # log p(y) = logits[y] - logsumexp(logits), which is exactly what log_softmax(...)[y] computes.
            # The target logit is gathered in the model's own dtype; the log-sum-exp is accumulated in fp32
            # over CHUNKS of the sequence axis, so the largest fp32 tensor alive is (B, CH, V) instead of
            # (B, T, V).  Algebraically identical, and pinned as such by a reward-extraction test suite that is
            # not part of this repository.
            tgt = lgt.gather(-1, labels.unsqueeze(-1)).squeeze(-1).float()
            ch = 128
            lse = torch.cat([torch.logsumexp(lgt[:, i:i + ch, :].float(), dim=-1)
                             for i in range(0, lgt.shape[1], ch)], dim=1)
            lp = tgt - lse
        pos = torch.arange(labels.shape[1], device=device).unsqueeze(0)
        after = (pos >= (cut - 1)).float()
        return lp, after * (labels != tok.pad_token_id).float()

    for step in range(1, args.steps + 1):
        batch = [rows[rng.randrange(len(rows))] for _ in range(args.batch)]
        chat = [tok.apply_chat_template([{"role": "user", "content": prompt_for(
                    b["question"], b.get("answer_type") or args.answer_type)}],
                                        tokenize=False, add_generation_prompt=True) for b in batch]
        enc = tok(chat, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len).to(device)
        model.eval()
        if args.grad_checkpointing:
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=0.95,
                                 num_return_sequences=args.group, max_new_tokens=args.max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        if args.grad_checkpointing:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False

        plen_prompt = enc["input_ids"].shape[1]
        comps = tok.batch_decode(gen[:, plen_prompt:], skip_special_tokens=True)
        # PER-ITEM answer type: a row may carry its own `answer_type`, so one run can hold numeric
        # (GSM8K/MATH) and multiple-choice (MMLU/ARC) tasks at once -- a single global flag cannot express
        # that, and the global value is only the default.  MMLU and GSM8K are both 0/1 rewards, so the two
        # are commensurable; only the SCORER differs.
        rewards = [reward_for(c, gold_of(batch[i // args.group]["answer"],
                                         batch[i // args.group].get("answer_type") or args.answer_type),
                              args.reward_mode, args.partial_credit,
                              batch[i // args.group].get("answer_type") or args.answer_type)
                   for i, c in enumerate(comps)]

        ids = gen
        attn = (ids != tok.pad_token_id).float()
        # left padding => every row's prompt has the same width, so the completion boundary is one number
        prompt_width = enc["input_ids"].shape[1]
        rew_t = torch.tensor(rewards, dtype=torch.float32, device=device).view(len(batch), args.group)
        keep = grpo_variants.kept_groups(rew_t, algo)
        adv_all = grpo_variants.advantages(rew_t, algo)

        with torch.no_grad():
            old_lp, mask = logprobs(ids, attn, prompt_width, grad=False)
            # SKIP the reference forward when beta == 0.  The KL anchor enters the objective only as
            # `-beta * kl`, so at beta=0 both its value and its gradient are exactly zero -- running it is a
            # pure waste of a full model forward pass per step, plus the fp32 logits/log-softmax of an entire
            # (B, T, V) tensor live alongside old_lp's.  This is an exact change, not an approximation.
            if args.beta:
                with model.disable_adapter():
                    ref_lp, _ = logprobs(ids, attn, prompt_width, grad=False)
            else:
                ref_lp = None

        adv_t = grpo_variants.row_advantages(adv_all, args.group)
        keep_rows = grpo_variants.row_mask(keep, args.group).to(device)
        mask_eff = mask * keep_rows

        loss, stats, stepped = None, {}, False
        for _ in range(max(1, args.inner_iterations)):
            if float(keep_rows.sum()) == 0.0:
                loss = torch.zeros((), device=device, requires_grad=True)
                stats = {"mean_ratio": 1.0, "mean_kl": 0.0, "clip_frac": 0.0, "ratio_is_one": True}
                break
            new_lp, _ = logprobs(ids, attn, prompt_width, grad=True)
            loss, stats = grpo_variants.policy_loss(new_lp, old_lp, ref_lp, adv_t, mask_eff, algo,
                                                    beta=args.beta)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            stepped = True

        acc = sum(rewards) / len(rewards)
        history.append({"step": step, "loss": round(float(loss.item()), 4),
                        "group_acc": round(acc, 4),
                        "zero_adv_groups": int((~keep).sum()),
                        "mean_ratio": round(stats.get("mean_ratio", 1.0), 4),
                        "clip_frac": round(stats.get("clip_frac", 0.0), 4),
                        "ratio_is_one": stats.get("ratio_is_one")})
        if step % 5 == 0 or step == 1:
            h = history[-1]
            print("  step %-4d loss %+8.4f  group acc %.3f  ratio %.4f%s  clip %.4f  zeroadv %d/%d  (%.0fs)"
                  % (step, h["loss"], h["group_acc"], h["mean_ratio"],
                     "=1" if h["ratio_is_one"] else "", h["clip_frac"],
                     h["zero_adv_groups"], len(batch), time.time() - t0), flush=True)
        model.train()

    os.makedirs(args.out, exist_ok=True)
    model.eval()
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "gsm8k_grpo_meta.json"), "w", encoding="utf-8") as fh:
        # `benchmark` stays "gsm8k" for backwards compatibility with readers, but it is also a field that
        # LIES whenever --data-dir points at MATH or a mix: this same script trains and evaluates those.
        # `data_dir` and `data_provenance` are added so the artefact records what it actually consumed.
        # (Six mix arms share this writer and differ ONLY in --data-dir, so without this a mix run is
        #  indistinguishable from a GSM8K run once the driver log scrolls away.)
        _dd = os.path.abspath(DATA)
        _prov = {}
        _mani = os.path.join(DATA, "mix_manifest.json")
        if os.path.exists(_mani):
            try:
                with open(_mani, encoding="utf-8") as _mf:
                    _m = json.load(_mf)
                _prov = {"mix_manifest": _mani,
                         "requested": _m.get("requested"),
                         "realized_proportions": _m.get("realized_proportions"),
                         "realized_counts": _m.get("realized_counts"),
                         "n": _m.get("n"),
                         "content_hash": _m.get("content_hash"),
                         "difficulty_filter": _m.get("difficulty_filter")}
            except Exception as _e:                       # never fail a finished run over provenance
                _prov = {"mix_manifest": _mani, "error": str(_e)}
        json.dump({"benchmark": "gsm8k", "split": "train", "algorithm": algo.name,
                   "algorithm_config": algo.as_dict(), "model": args.model, "steps": args.steps,
                   "data_dir": _dd, "data_provenance": _prov,
                   "batch": args.batch, "group": args.group, "lr": args.lr, "beta": args.beta,
                   "inner_iterations": args.inner_iterations, "temperature": args.temperature,
                   "max_new_tokens": args.max_new_tokens, "seed": args.seed,
                   "lora_r": args.lora_r, "lora_targets": list(args.lora_targets),
                   "reward_mode": args.reward_mode, "partial_credit": args.partial_credit,
                   "logprob_mode": args.logprob_mode,
                   "clip_low_override": args.clip_low,
                   "answer_type": args.answer_type,
                   "mean_group_acc": round(sum(h["group_acc"] for h in history) / len(history), 4),
                   "peak_gpu_allocated_gb": (round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
                                             if torch.cuda.is_available() else None),
                   "peak_gpu_reserved_gb": (round(torch.cuda.max_memory_reserved() / (1024 ** 3), 2)
                                            if torch.cuda.is_available() else None),
                   "seconds": round(time.time() - t0, 1), "history": history}, fh,
                  ensure_ascii=False, indent=1)
    print("\nmerged policy -> %s" % args.out)
    print("mean training-batch accuracy %.3f | %.0fs"
          % (sum(h["group_acc"] for h in history) / len(history), time.time() - t0))
    # Peak GPU memory is reported because this run is genuinely close to the card's limit: a backward pass
    # through `group` full-length sequences reserves tens of GB, and when the reserved pool reaches the
    # device total Windows starts paging to shared system memory and the machine can lock up.
    # Without this number there is no way to tell "fits with headroom" from "one longer sequence from a
    # freeze" -- and the earlier 4-5 GB readings were all taken during EVAL (no backward pass), which made
    # training look far cheaper than it is.
    if torch.cuda.is_available():
        _pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
        _rs = torch.cuda.max_memory_reserved() / (1024 ** 3)
        _tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        # `allocated` is the real peak demand.  `reserved` is NOT trustworthy when the allocator runs with
        # expandable_segments: it counts virtual segment space and was observed to report 58.20 GB on a
        # 31.84 GB card (183%).  Reporting that as "% of card" is nonsense, so the percentage is based on
        # allocated, and reserved is labelled as unreliable rather than silently printed as a fact.
        print("peak GPU: allocated %.2f GB (%.0f%% of %.2f GB card) | reserved %.2f GB%s"
              % (_pk, 100.0 * _pk / _tot, _tot, _rs,
                 "  <- virtual, inflated by expandable_segments; do not read as physical"
                 if _rs > _tot else ""))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["fetch", "eval", "train"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--show", type=int, default=0, help="print N examples while evaluating")
    ap.add_argument("--items", default=None,
                    help="write per-item correctness here; two accuracies on the same items cannot be compared "
                         "without it (McNemar needs the disagreements, not the totals)")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "gsm8k", "grpo"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.0,
                    help="KL to the reference.  The RLVR default is 0: the reward is exact, so there is "
                         "nothing to anchor against and the KL term only slows learning down")
    ap.add_argument("--algorithm", default="drgrpo", choices=sorted(grpo_variants.ALGORITHMS),
                    help="default Dr.GRPO: the group-std scaling is the one piece of the original objective "
                         "that is known to bias toward hard prompts, and GSM8K groups are heterogeneous")
    ap.add_argument("--inner-iterations", type=int, default=1)
    ap.add_argument("--reward-mode", default="strict", choices=["strict", "partial"],
                    help="strict = marker required for any credit (the historical behaviour). "
                         "partial = a correct number WITHOUT the marker still earns --partial-credit, "
                         "which moves the reward variance off the format and onto the arithmetic.")
    ap.add_argument("--partial-credit", type=float, default=0.5)
    ap.add_argument("--clip-low", type=float, default=None,
                    help="override the algorithm's symmetric clip bound (clip_high follows). Pass a huge "
                         "value such as 1e9 to turn PPO clipping OFF with everything else identical. "
                         "Note that at lr=1e-5 with one inner iteration the ratio never leaves 1+/-0.2, so "
                         "clipping is inert no matter what this is set to -- check clip_frac in the log.")
    ap.add_argument("--answer-type", default="numeric", choices=["numeric", "choice"],
                    help="numeric = `#### <number>` (GSM8K/MATH). choice = `#### <letter>` (MMLU/ARC). "
                         "A letter never matches the numeric pattern, so the wrong choice scores 0.000 "
                         "silently -- check the baseline before believing any number.")
    ap.add_argument("--data-dir", default=None,
                    help="directory holding {train,test}.jsonl in this schema. Defaults to $GSM8K_DATA or "
                         "data/gsm8k. A different split (e.g. MATH) can be fetched separately and pointed at "
                         "here; the fetch script for it is not part of this repository.")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-targets", nargs="+",
                    default=["q_proj", "k_proj", "v_proj", "o_proj"],
                    help="LoRA target modules. Pass 'q_proj k_proj' to reproduce the 2026-08 "
                         "hand-written setup, which adapted only q and k (half the capacity).")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-checkpointing", action="store_true", default=True)
    ap.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    ap.add_argument("--logprob-mode", default="lean", choices=["lean", "full"],
                    help="'lean' (default) computes per-token logprobs as logits[y]-logsumexp(logits) in "
                         "fp32 chunks, never materialising a full (B,T,V) fp32 tensor; 'full' is the original "
                         "log_softmax path.  The two are algebraically identical -- checked by a test suite "
                         "that is not part of this repository -- and differ only in peak memory.")
    args = ap.parse_args()

    global DATA
    if args.data_dir:
        DATA = args.data_dir
        print("data dir: %s" % DATA, flush=True)

    if args.stage == "fetch":
        fetch()
        return 0
    if args.stage == "eval":
        tok, model = load_model(args.model, args.adapter)
        rows = load_split(args.split)
        n_ok, n = evaluate(tok, model, rows, args.limit, args.max_new_tokens,
                           temperature=args.temperature, show=args.show, items_path=args.items,
                           answer_type=args.answer_type)
        print("\n%s  acc %d/%d = %.4f" % (args.split, n_ok, n, n_ok / n))
        return 0
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
