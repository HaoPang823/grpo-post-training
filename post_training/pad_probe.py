"""Reproduce the 0.000 GSM8K baseline with the ORIGINAL configuration, and find out which rows
fail and why.

The original config, per the comments in `gsm8k_rlvr.py` and `tests/test_gsm8k_reward.py`:

  * Qwen/Qwen2.5-1.5B-Instruct
  * batched generation with `padding_side = "right"`   <- documented bug #1
  * a `####`-only answer parser                        <- documented bug #2
  * a `max_new_tokens` cap of 320                      <- documented bug #3

All three were live at once, and the single number they produced was 0.000 on 200 GSM8K
questions.  Neither buggy run's artifacts were kept, so this script re-runs the config and
instruments it.

THE QUESTION THIS ANSWERS.  With right padding the LONGEST row of a batch has no pad token: its
last position is a real token, so -- in isolation -- it should decode normally.  If the baseline
was genuinely 0.000, then those rows failed too.  Padding alone cannot explain that.  So for every
batch we identify the longest row and report its outcome separately, plus a failure taxonomy:

    empty / first-token-is-EOS   -> the row continued from a pad  (the padding explanation)
    no marker at all             -> it generated, but broke the `####` contract
    marker, wrong value          -> it committed to a wrong answer
    correct by `####` only       -> the original parser would have paid it

We run the same questions under LEFT padding as the control, so the difference is attributable to
the padding side rather than to the model or the questions.

Needs `data/gsm8k/test.jsonl` (fetch with `python gsm8k_rlvr.py --stage fetch`).  Run:

    python pad_probe.py --max-new-tokens 512 --tag pad512
    python pad_probe.py --max-new-tokens 320 --tag pad320
    python zero_pass_analysis.py          # turns the two into REPORT_ZERO_PASS.md
"""

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch                                                            # noqa: E402

from gsm8k_rlvr import (_MARK, _clean, _num_eq, gold_number,            # noqa: E402
                        load_split, pred_number, prompt_for)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
N = 200
BATCH = 8
MAX_NEW = 512
MAX_LEN = 1024


def _cli():
    """`--max-new-tokens 320` reproduces the generation cap that was in force at the time; 512
    isolates the padding effect on its own."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW)
    ap.add_argument("--limit", type=int, default=N)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--tag", default="pad_probe")
    return ap.parse_args()


def parse_marker_only(text):
    """The ORIGINAL parser: `####` only.  `\\boxed{}` is invisible to it."""
    hits = [(m.start(), _clean(m.group(1))) for m in _MARK.finditer(text or "")]
    if not hits:
        return None
    hits.sort()
    return hits[-1][1]


def classify(row):
    """One label per row, mutually exclusive, in order of how early the failure happened."""
    if row["first_is_eos"]:
        return "first-token-is-EOS"
    if not row["completion"].strip():
        return "empty-text"
    if row["pred_marker"] is None and row["pred_any"] is None:
        return "no-marker"
    if row["ok_marker"]:
        return "correct(both parsers agree)"
    if row["ok_any"]:
        return "PARSER-LOSS: `\\boxed{}` only, `####` parser missed it"
    return "marker, wrong value"


def run(padding_side, rows, tok, model, device):
    tok.padding_side = padding_side
    out = []
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        chats = [tok.apply_chat_template([{"role": "user", "content": prompt_for(r["question"])}],
                                         tokenize=False, add_generation_prompt=True) for r in chunk]
        enc = tok(chats, return_tensors="pt", padding=True, truncation=True,
                  max_length=MAX_LEN).to(device)
        width = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW,
                                 pad_token_id=tok.pad_token_id)
        comps = tok.batch_decode(gen[:, width:], skip_special_tokens=True)
        lens = enc["attention_mask"].sum(dim=1).tolist()
        longest = max(range(len(chunk)), key=lambda j: lens[j])
        for j, (r, c) in enumerate(zip(chunk, comps)):
            gold = gold_number(r["answer"])
            pm, pa = parse_marker_only(c), pred_number(c)
            out.append({
                "batch": i // BATCH, "row": j, "is_longest": j == longest,
                "prompt_tokens": lens[j], "prompt_width": width,
                "n_pad": width - lens[j],
                "first_is_eos": int(gen[j, width].item()) == int(tok.eos_token_id),
                "completion": c, "completion_chars": len(c or ""),
                "gold": gold, "pred_marker": pm, "pred_any": pa,
                "ok_marker": _num_eq(pm, gold), "ok_any": _num_eq(pa, gold),
            })
        if (i // BATCH + 1) % 5 == 0:
            print("  %s: %d/%d batches" % (padding_side, i // BATCH + 1,
                                           (len(rows) + BATCH - 1) // BATCH), flush=True)
    for r in out:
        r["label"] = classify(r)
    return out


def summarise(name, res):
    n = len(res)
    acc_m = sum(r["ok_marker"] for r in res) / n
    acc_a = sum(r["ok_any"] for r in res) / n
    longest = [r for r in res if r["is_longest"]]
    nl = max(1, len(longest))
    labels = collections.Counter(r["label"] for r in res)
    return {
        "name": name, "n": n,
        "acc_marker_only": acc_m, "acc_any_marker": acc_a,
        "n_longest": len(longest),
        "longest_acc_marker_only": sum(r["ok_marker"] for r in longest) / nl,
        "longest_acc_any_marker": sum(r["ok_any"] for r in longest) / nl,
        "longest_first_is_eos": sum(r["first_is_eos"] for r in longest) / nl,
        "labels": dict(labels),
        "mean_n_pad": sum(r["n_pad"] for r in res) / n,
        "mean_completion_chars": sum(r["completion_chars"] for r in res) / n,
    }


def main():
    global BATCH, MAX_NEW, N
    args = _cli()
    BATCH, MAX_NEW, N = args.batch, args.max_new_tokens, args.limit
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("loading %s" % MODEL, flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    device = next(model.parameters()).device
    rows = load_split("test")[:N]
    print("questions: %d, batch %d, greedy, max_new_tokens %d" % (len(rows), BATCH, MAX_NEW),
          flush=True)

    both = {}
    for side in ("right", "left"):
        print("\n=== padding_side = %s ===" % side, flush=True)
        res = run(side, rows, tok, model, device)
        both[side] = {"summary": summarise(side, res), "rows": res}

    outdir = os.path.join(ROOT, "runs", "pad_probe")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "%s.json" % args.tag), "w", encoding="utf-8") as fh:
        json.dump({"model": MODEL, "n": N, "batch": BATCH, "max_new_tokens": MAX_NEW,
                   "split": "test", "decoding": "greedy", "runs": both}, fh,
                  ensure_ascii=False, indent=1)

    print("\n%s: marker-only %.4f, any-marker %.4f" %
          ("right", both["right"]["summary"]["acc_marker_only"],
           both["right"]["summary"]["acc_any_marker"]))
    print("%s: marker-only %.4f, any-marker %.4f" %
          ("left ", both["left"]["summary"]["acc_marker_only"],
           both["left"]["summary"]["acc_any_marker"]))
    print("wrote %s" % os.path.join(outdir, "%s.json" % args.tag))


if __name__ == "__main__":
    main()
