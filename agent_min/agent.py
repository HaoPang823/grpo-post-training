"""The agent loop: two architectures, loop control, and the memory hooks.

Three things live here, and each answers one of the interview layers:

  ARCHITECTURE (layer 1).  `react` interleaves thought and action one step at a time; `plan_execute` first
  commits to a numbered plan and then executes it.  They share the tools, the budget and the context policy,
  so the comparison isolates the architecture.  Neither is "better": ReAct adapts when the next step depends
  on what the last one returned, and pays for it by never having a global view; Plan-and-Execute commits
  early, which is what makes a long chain stable, and is brittle exactly when step 2 invalidates the plan.

  LOOP CONTROL (layer 2).  Four independent stops, because they fail differently: a step cap bounds cost, a
  repeated-action detector catches the common degenerate loop (the model re-issuing the same search), a
  token budget bounds the context, and a parse-failure counter catches "the protocol broke" rather than
  "the model is looping".  Recording WHICH one fired is what makes a failure explainable.

  MEMORY HOOKS (layer 2).  Short-term = the turn list, managed by `manage()`.  Long-term = retrieved facts
  injected into the system prompt, written back only after a VERIFIED success (see memory.py).

The protocol is text, not a native tool-calling API: the local model is a 1.5B instruct model whose native
tool calls are unreliable, and parsing it by hand is the part a framework would otherwise hide.
"""
import re

SYSTEM = """You are an agent answering multi-hop questions with tools.
Each turn, reply with exactly two lines:
Thought: <one short sentence>
Action: <one tool call>

Available tools:
{tools}

Rules:
- Search first. You usually need two or three searches.
- One entity name per search, copied exactly from what you have already seen.
- When you know the answer: Action: answer[<value>] -- the value only, no extra words.
- Never invent a name you have not seen in a tool result."""

PLANNER = """You are planning how to answer a multi-hop question with tools.
Reply with a numbered plan only, 2-4 steps, one lookup per step. No preamble.

Question: {q}
Plan:"""

ACTION_RE = re.compile(r"Action:\s*([a-z_]+)\s*\[(.*?)\]", re.I | re.S)
PLAN_RE = re.compile(r"^\s*(\d+)[.)]\s*(.+)$", re.M)


def count_tokens(tok, messages):
    return len(tok.encode("\n".join(m["content"] for m in messages), add_special_tokens=False))


def _drop_oldest(history):
    if len(history) >= 2:
        return history[2:]
    return history[1:] if history else history


def manage(history, tok, policy, budget, question, model=None):
    """Short-term memory: keep the droppable turns under `budget`.  Returns (history, n_dropped)."""
    if policy == "none":
        return history, 0
    n_dropped = 0
    if policy == "summarize" and count_tokens(tok, history) > budget and len(history) >= 4:
        head, tail = history[: len(history) // 2], history[len(history) // 2:]
        convo = "\n".join("%s: %s" % (m["role"], m["content"]) for m in head)
        out = generate(model, tok, [{"role": "system", "content": "Compress the notes below into one short "
                                                                    "paragraph. Keep every name and relation."},
                                    {"role": "user", "content": convo}], max_new_tokens=80)
        history = [{"role": "user", "content": "Notes so far: " + out.strip()}] + tail
        n_dropped += len(head)
    if policy == "retrieve":
        q = set(w.lower().strip(".,?") for w in question.split() if len(w) > 2)
        scored = [(len(q & set(w.lower().strip(".,?") for w in m["content"].split())), i, m)
                  for i, m in enumerate(history)]
        keep = set(i for _s, i, _m in sorted(scored, key=lambda x: -x[0])[:max(2, len(history) // 2)])
        new = [m for i, m in enumerate(history) if i in keep]
        n_dropped += len(history) - len(new)
        history = new
    while history and count_tokens(tok, history) > budget:
        history = _drop_oldest(history)
        n_dropped += 1
    return history, n_dropped


def generate(model, tok, messages, max_new_tokens=64):
    import torch
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


def _base_record(question, answer, arch, policy, demo):
    return {"question": question, "gold": answer, "arch": arch, "policy": policy, "demo": demo,
            "steps": 0, "peak_tokens": 0, "truncations": 0, "parse_fail": 0, "tool_calls": {},
            "pred": None, "stop": None, "trajectory": [], "observations": [], "plan": None,
            "success": False, "fail_reason": None}


def _system(tok, tools, demo, memory, question):
    sys = SYSTEM.format(tools=tools.schema()) + (DEMO if demo else "")
    if memory is not None:
        facts = memory.retrieve(question)
        if facts:
            sys += "\n\nKnown facts (from earlier tasks, may be stale):\n" + "\n".join("- " + f for f in facts)
    return sys


def _act(model, tok, system, question, history):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}] + history
    return messages, generate(model, tok, messages, max_new_tokens=64)


def _tool_step(tools, name, arg, history, rec, raw):
    """Execute one tool call and append (assistant turn, observation) to the short-term history."""
    hits, obs = tools.run(name, arg)
    rec["tool_calls"][name] = rec["tool_calls"].get(name, 0) + 1
    if hits:
        rec["observations"].extend(d["text"] for d in hits)
    history.append({"role": "assistant", "content": raw.strip()[:200]})
    history.append({"role": "user", "content": "Observation: " + str(obs)})
    rec["trajectory"].append({"step": rec["steps"], "action": name, "arg": arg, "obs": str(obs)[:200],
                              "ok": hits is not None and "error" not in str(obs) and "failed" not in str(obs)})
    return history


def run_react(model, tok, tools, question, answer, policy="truncate", budget=900, max_steps=6,
              memory=None, demo=False, max_repeat=2):
    rec = _base_record(question, answer, "react", policy, demo)
    system = _system(tok, tools, demo, memory, question)
    history, seen = [], {}
    for step in range(max_steps):
        history, dropped = manage(history, tok, policy, budget, question, model=model)
        rec["truncations"] += dropped
        messages, raw = _act(model, tok, system, question, history)
        rec["peak_tokens"] = max(rec["peak_tokens"], count_tokens(tok, messages))
        rec["steps"] = step + 1
        m = ACTION_RE.search(raw)
        if not m:
            rec["parse_fail"] += 1
            if rec["parse_fail"] >= 2:
                rec["stop"] = "protocol_broken"
                break
            history.append({"role": "assistant", "content": raw.strip()[:200]})
            history.append({"role": "user", "content": "Observation: malformed. Reply with exactly "
                                                       "'Action: search[query]' or 'Action: answer[value]'."})
            continue
        name, arg = m.group(1).lower(), m.group(2).strip()
        if name == "answer":
            rec["pred"], rec["stop"] = arg, "answered"
            break
        key = (name, arg.lower())
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > max_repeat:
            # The degenerate loop this catches is real and specific: the model re-issues a search it already
            # ran, gets the same observation, and re-issues it.  Without this the step cap fires instead and
            # the trajectory looks like "ran out of budget" rather than "looped".
            rec["stop"] = "loop_detected"
            break
        history = _tool_step(tools, name, arg, history, rec, raw)
    if rec["stop"] is None:
        rec["stop"] = "max_steps"
    return _finish(rec, answer, memory)


def run_plan_execute(model, tok, tools, question, answer, policy="truncate", budget=900, max_steps=6,
                     memory=None, demo=False, max_repeat=2):
    """Commit to a plan, then execute it.  Same tools, same budget: only the control flow differs."""
    rec = _base_record(question, answer, "plan_execute", policy, demo)
    system = _system(tok, tools, demo, memory, question)
    raw_plan = generate(model, tok, [{"role": "user", "content": PLANNER.format(q=question)}],
                        max_new_tokens=120)
    steps = [s.strip() for _n, s in PLAN_RE.findall(raw_plan)][:max_steps]
    rec["plan"] = steps
    history = [{"role": "user", "content": "Plan:\n" + "\n".join("%d. %s" % (i + 1, s)
                                                                for i, s in enumerate(steps))}]
    if not steps:
        rec["stop"] = "protocol_broken"
        rec["fail_reason"] = "planner produced no numbered steps"
        return rec
    for i, sub in enumerate(steps):
        history, dropped = manage(history, tok, policy, budget, question, model=model)
        rec["truncations"] += dropped
        # The plan step names the lookup; the model turns it into a concrete query.
        messages = ([{"role": "system", "content": system}, {"role": "user", "content": question}]
                    + history + [{"role": "user", "content": "Execute step %d: %s\nReply with one line: "
                                                            "Action: search[query]" % (i + 1, sub)}])
        raw = generate(model, tok, messages, max_new_tokens=48)
        rec["steps"] = i + 1
        rec["peak_tokens"] = max(rec["peak_tokens"], count_tokens(tok, messages))
        m = ACTION_RE.search(raw)
        if not m or m.group(1).lower() != "search":
            rec["parse_fail"] += 1
            rec["trajectory"].append({"step": i + 1, "action": "invalid", "arg": sub, "obs": raw[:120],
                                      "ok": False})
            continue
        history = _tool_step(tools, "search", m.group(2).strip(), history, rec, raw)
    # Final answer, from the plan's observations only.
    hist2, _d = manage(history, tok, policy, budget, question, model=model)
    messages = ([{"role": "system", "content": system},
                 {"role": "user", "content": question + "\nNow reply with one line: Action: answer[value]"}]
                + hist2)
    raw = generate(model, tok, messages, max_new_tokens=32)
    rec["peak_tokens"] = max(rec["peak_tokens"], count_tokens(tok, messages))
    m = ACTION_RE.search(raw)
    if m and m.group(1).lower() == "answer":
        rec["pred"], rec["stop"] = m.group(2).strip(), "answered"
    else:
        rec["pred"] = raw.strip().split("\n")[-1][:60]
        rec["stop"] = "answered"          # it said something; whether it is right is scored below
    return _finish(rec, answer, memory)


def _finish(rec, answer, memory):
    """Score, write long-term memory on success only, and name the failure mode."""
    rec["success"] = bool(rec["pred"]) and rec["pred"].strip().lower() == answer.strip().lower()
    if memory is not None:
        memory.write(rec["observations"], rec["success"])
    if not rec["success"]:
        if rec["stop"] == "max_steps":
            rec["fail_reason"] = "steps exhausted before answering"
        elif rec["stop"] == "loop_detected":
            rec["fail_reason"] = "repeated the same tool call %d times" % 2
        elif rec["stop"] == "protocol_broken":
            rec["fail_reason"] = "model stopped emitting parsable actions"
        elif rec["pred"] is None:
            rec["fail_reason"] = "no answer emitted"
        else:
            bad = [t for t in rec["trajectory"] if not t["ok"]]
            wrong = [t for t in rec["trajectory"] if t["action"] not in ("search", "calculator")]
            if bad:
                rec["fail_reason"] = "tool call failed and was not recovered from"
            elif wrong:
                rec["fail_reason"] = "called a non-existent tool: %s" % wrong[0]["action"]
            else:
                rec["fail_reason"] = "answered the wrong value (retrieval or reasoning, not the loop)"
    return rec


DEMO = """

Worked example:
Question: Which city is the employer of Mira Votar headquartered in?
Thought: I need Mira Votar's employer first.
Action: search[Mira Votar]
Observation: Mira Votar works at Bracken Optics.
Thought: The employer is Bracken Optics; now its city.
Action: search[Bracken Optics]
Observation: Bracken Optics is headquartered in Talvik58.
Action: answer[Talvik58]"""

ARCHITECTURES = {"react": run_react, "plan_execute": run_plan_execute}


def run_one(model, tok, tools, question, answer, arch="react", **kw):
    return ARCHITECTURES[arch](model, tok, tools, question, answer, **kw)
