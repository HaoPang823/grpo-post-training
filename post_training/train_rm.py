"""Bradley-Terry reward model: hand-written, no TRL.

Why this exists: the 混元 "Agent 后训练算法" JD lists **奖励模型（RM）训练** explicitly, and this
repository has never trained one -- August *used* an off-the-shelf 8B RM (Skywork-Reward-V2-Llama-3.1-8B)
as a scorer.  "I used a reward model" and "I trained a reward model" are different claims.

What an RM actually is (this is the part that is easy to get wrong):
  * **nobody pre-trains an RM from scratch.**  The standard construction -- InstructGPT's included -- is
    *initialise from an existing SFT/base model*, replace the LM head with a **scalar head**, and fit it on
    preference pairs.  So "training an RM" *is* "fine-tuning a model with a different head".  That is why a
    single 32 GB card is enough: the memory cost is the same as SFT at the same size
    (measured on this machine: 1.5B full = 15700 MB, 7B QLoRA = 5452 MB).
  * the only real cost difference vs SFT is **two forwards per pair** (chosen + rejected).  One backward,
    same memory, because the two forwards are sequential.

Objective (Bradley-Terry, the RLHF paper's):
    loss = -log sigmoid( r(chosen) - r(rejected) )
which is `softplus(-margin)`; it only ever sees the **difference** of the two scores, so the RM's absolute
scale is unidentifiable by construction -- remember that before reading anything into a raw score.

Padding invariant (this repository has been bitten by this before):
    the score is read at the **last real token**, so padding is **RIGHT** and the index is
    `attention_mask.sum(dim=1) - 1` **per row**.  With left padding that expression is wrong, and the RM
    would silently score a pad token.  `--padding-side` is asserted, not assumed.

    # smoke test (200 pairs, a few minutes)
    python post_training/train_rm.py --limit 200 --epochs 1 --method lora

    # the real run, full-parameter 1.5B (fits: 15700 MB measured)
    python post_training/train_rm.py --method full --epochs 2 --lr 1e-5

Writes, under `--out`:
    rm_head.pt / rm_backbone/ (adapter or full state)   the model
    rm_scores.jsonl                                     per-pair scores for EVERY pair (train + val)
    rm_meta.json                                        hyperparameters + the measured numbers

`rm_scores.jsonl` is deliberately emitted for all pairs, not just val: a separate RM audit (not part of
this repository) needs the train-side scores too, to ask whether the RM's *errors* are systematic (length
bias) rather than noise: a claimed number and a verified number, side by side.
"""
import argparse
import json
import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from io_utils import read_jsonl, write_json                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # this repository (defaults for `runs/`)

# ------------------------------------------------------------------------------------- external data
# `--pairs` defaults to the PKU-SafeRLHF preference pairs.  They are NOT redistributed here (see README):
# point AUDIT_PAIRS at your own `prompt/chosen/rejected` JSONL.
#
# The fallback reproduces the layout this code was extracted from.  The file used to be
# `<private-tree>/agent_train/train_rm.py` and the pairs
# `<private-tree>/_e2e_run_20260926/eval/one_epoch_sign_vs_dpo/pku_safe_rlhf_pairs.jsonl`, i.e. four levels
# above this file.  Set AUDIT_REPO to the root of your own tree if it differs.
REPO = os.environ.get("AUDIT_REPO") or os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DEFAULT_PAIRS = os.environ.get(
    "AUDIT_PAIRS",
    os.path.join(REPO, "_e2e_run_20260926", "eval", "one_epoch_sign_vs_dpo", "pku_safe_rlhf_pairs.jsonl"))


# --------------------------------------------------------------------------------------- data

def load_pairs(paths, limit=0):
    """Preference pairs: the schema this repo already uses everywhere -- prompt/chosen/rejected."""
    rows = []
    for p in paths:
        if not os.path.exists(p):
            raise SystemExit("preference file not found: %s" % p)
        for r in read_jsonl(p):
            pr, c, j = r.get("prompt"), r.get("chosen"), r.get("rejected")
            if not pr or not c or not j or c == j:
                continue
            row = {"prompt": pr, "chosen": c, "rejected": j}
            for k in ("prompt_id", "prompt_source", "rung_ladder"):
                if k in r:
                    row[k] = r[k]
            rows.append(row)
    rows.sort(key=lambda r: (r.get("prompt_id") or "", r["prompt"], r["chosen"]))
    if limit:
        rows = rows[:limit]
    return rows


def encode(tok, prompt, response, max_len, use_chat):
    """One (prompt, response) -> token ids, truncated from the LEFT-kept... no: from the RIGHT end.

    For an RM the *response* end carries the signal, so on overflow we drop from the **front** of the
    prompt, not from the end of the response.  Truncating the response away would leave the RM scoring a
    prompt with no answer.
    """
    if use_chat and getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": prompt},
                {"role": "assistant", "content": response}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    else:
        ids = tok(prompt + "\n\n" + response)["input_ids"]
    # Defensive: across transformers versions this returns ints, a BatchEncoding, a string, or a
    # single-element batch.  `list(<str>)` would silently explode into characters and only fail later
    # inside the collate -- assert the shape here instead of guessing.
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if isinstance(ids, str):
        ids = tok(ids)["input_ids"]
    if len(ids) and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    ids = [int(t) for t in ids]
    if len(ids) > max_len:
        ids = ids[-max_len:]
    return ids


def collate(batch, pad_id, device):
    import torch
    width = max(len(x) for x in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((len(batch), width), dtype=torch.long, device=device)
    for i, x in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long, device=device)
        am[i, :len(x)] = 1
    return ids, am                                     # RIGHT padding


# --------------------------------------------------------------------------------------- model

def build_model(args, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    # Right padding is REQUIRED: the head reads the last real token via attention_mask.sum()-1.
    tok.padding_side = "right"
    assert tok.padding_side == "right", "RM pooling assumes RIGHT padding"

    dtype = torch.bfloat16 if args.bf16 else torch.float32
    backbone = AutoModel.from_pretrained(args.model, dtype=dtype,
                                        device_map=device if device != "cpu" else None)
    backbone.config.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    class RewardModel(torch.nn.Module):
        def __init__(self, backbone, hidden):
            super().__init__()
            self.backbone = backbone
            self.head = torch.nn.Linear(hidden, 1, bias=True)

        def score(self, ids, am):
            out = self.backbone(input_ids=ids, attention_mask=am)
            h = out.last_hidden_state                       # (B, T, H) -- no LM head, no all-layer cache
            idx = am.sum(dim=1) - 1                         # RIGHT padding => last real token
            pooled = h[torch.arange(ids.size(0), device=h.device), idx]
            return self.head(pooled.to(self.head.weight.dtype)).squeeze(-1)   # (B,)

    model = RewardModel(backbone, backbone.config.hidden_size)

    if args.method in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model
        if args.method == "qlora":
            from peft import prepare_model_for_kbit_training
            model.backbone = prepare_model_for_kbit_training(model.backbone,
                                                             use_gradient_checkpointing=args.grad_checkpointing)
        lora = LoraConfig(r=args.lora_r, lora_alpha=32, lora_dropout=0.05, bias="none",
                          task_type="FEATURE_EXTRACTION",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        model.backbone = get_peft_model(model.backbone, lora)
        for p in model.head.parameters():                   # the head is ours; keep it trainable
            p.requires_grad_(True)
    elif args.method == "full":
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        raise SystemExit("unknown --method %s" % args.method)

    if args.grad_checkpointing:
        model.backbone.gradient_checkpointing_enable()
        model.backbone.config.use_cache = False

    return tok, model


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


# --------------------------------------------------------------------------------------- run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=[DEFAULT_PAIRS],
                    help="preference jsonl with prompt/chosen/rejected")
    ap.add_argument("--model", default=os.environ.get("AUDIT_LLM", "Qwen/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "rm", "bt_1p5b"))
    ap.add_argument("--method", default="full", choices=["full", "lora", "qlora"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5,
                    help="RMs are usually trained a notch below SFT lr; 1e-5 for full 1.5B")
    ap.add_argument("--batch", type=int, default=4, help="preference PAIRS per step")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--grad-checkpointing", action="store_true", default=False)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--no-chat-template", dest="use_chat", action="store_false", default=True,
                    help="concatenate prompt\\n\\nresponse instead of applying the chat template")
    ap.add_argument("--limit", type=int, default=0, help="cap pairs AFTER the split (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    rows = load_pairs(args.pairs, limit=0)
    if len(rows) < 10:
        raise SystemExit("only %d usable pairs" % len(rows))

    # deterministic, task-agnostic split: hash the prompt so the same prompt never straddles the split
    import hashlib
    def bucket(r):
        h = hashlib.sha1(("rm|%s" % r["prompt"]).encode("utf-8")).hexdigest()
        return int(h[:8], 16) / 0xFFFFFFFF
    val = [r for r in rows if bucket(r) < args.val_frac]
    trn = [r for r in rows if bucket(r) >= args.val_frac]
    assert not (set(r["prompt"] for r in trn) & set(r["prompt"] for r in val)), "prompt leaked across split"
    if args.limit:
        trn, val = trn[:args.limit], val[:max(16, args.limit // 5)]

    print("pairs: %d train / %d val (of %d) | method=%s lr=%g epochs=%d"
          % (len(trn), len(val), len(rows), args.method, args.lr, args.epochs), flush=True)

    tok, model = build_model(args, device)
    model.to(device)
    n_tr = sum(p.numel() for p in trainable(model))
    print("trainable params: %.1fM (method=%s)" % (n_tr / 1e6, args.method), flush=True)

    # ---- encode once (tokenisation dominates startup on this data)
    t0 = time.time()
    def enc_all(rs):
        out = []
        for r in rs:
            c = encode(tok, r["prompt"], r["chosen"], args.max_len, args.use_chat)
            j = encode(tok, r["prompt"], r["rejected"], args.max_len, args.use_chat)
            if not c or not j:
                continue
            out.append({"row": r, "chosen": c, "rejected": j})
        return out
    trn_e, val_e = enc_all(trn), enc_all(val)
    print("encoded %d/%d in %.1fs" % (len(trn_e), len(val_e), time.time() - t0), flush=True)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    opt = torch.optim.AdamW(trainable(model), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))

    @torch.no_grad()
    def evaluate(items, bs=8):
        model.eval()
        scores, correct, margins = [], [], []
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            ci, ca = collate([x["chosen"] for x in chunk], pad_id, device)
            ji, ja = collate([x["rejected"] for x in chunk], pad_id, device)
            rc = model.score(ci, ca).float().cpu()
            rj = model.score(ji, ja).float().cpu()
            for k in range(len(chunk)):
                sc, sj = float(rc[k]), float(rj[k])
                scores.append({"split": "val" if items is val_e else "train", "rc": sc, "rj": sj,
                               "margin": sc - sj, "correct": sc > sj,
                               "chosen_len": len(chunk[k]["chosen"]),
                               "rejected_len": len(chunk[k]["rejected"]),
                               "prompt_id": chunk[k]["row"].get("prompt_id"),
                               "prompt": chunk[k]["row"]["prompt"][:200]})
                correct.append(sc > sj)
                margins.append(sc - sj)
        model.train()
        acc = sum(correct) / max(1, len(correct))
        mean_m = sum(margins) / max(1, len(margins))
        return acc, mean_m, scores

    hist, all_scores = [], []
    step = 0
    for ep in range(args.epochs):
        order = list(range(len(trn_e)))
        g = torch.Generator().manual_seed(args.seed + ep)
        order = torch.randperm(len(trn_e), generator=g).tolist()
        run_loss, run_acc, nb = 0.0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi in range(0, len(order), args.batch):
            idxs = order[bi:bi + args.batch]
            if not idxs:
                continue
            chunk = [trn_e[i] for i in idxs]
            ci, ca = collate([x["chosen"] for x in chunk], pad_id, device)
            ji, ja = collate([x["rejected"] for x in chunk], pad_id, device)
            rc = model.score(ci, ca)
            rj = model.score(ji, ja)
            # Bradley-Terry: -log sigmoid(rc - rj) == softplus(-(rc - rj))
            loss = F.softplus(-(rc.float() - rj.float())).mean() / args.grad_accum
            loss.backward()
            run_loss += float(loss.detach()) * args.grad_accum
            run_acc += float((rc.detach() > rj.detach()).float().mean())
            nb += 1
            if (bi // args.batch + 1) % args.grad_accum == 0 or bi + args.batch >= len(order):
                torch.nn.utils.clip_grad_norm_(trainable(model), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    print("  ep%d step %d loss %.4f train_acc %.3f"
                          % (ep, step, run_loss / max(1, nb), run_acc / max(1, nb)), flush=True)
                    run_loss, run_acc, nb = 0.0, 0.0, 0
        vacc, vmargin, vscores = evaluate(val_e)
        tacc, tmargin, tscores = evaluate(trn_e)
        hist.append({"epoch": ep, "val_acc": vacc, "val_margin": vmargin,
                     "train_acc": tacc, "train_margin": tmargin})
        all_scores = tscores + vscores
        print("epoch %d: val_acc %.4f (margin %+.4f) | train_acc %.4f (margin %+.4f)"
              % (ep, vacc, vmargin, tacc, tmargin), flush=True)

    # ---- save
    if args.method == "full":
        torch.save(model.backbone.state_dict(), os.path.join(args.out, "rm_backbone.pt"))
    else:
        model.backbone.save_pretrained(os.path.join(args.out, "rm_backbone"))
    torch.save(model.head.state_dict(), os.path.join(args.out, "rm_head.pt"))

    with open(os.path.join(args.out, "rm_scores.jsonl"), "w", encoding="utf-8") as f:
        for s in all_scores:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # ---- the numbers, plus a plain-language reading of them
    base_rate = sum(1 for r in val_e if len(r["chosen"]) > len(r["rejected"])) / max(1, len(val_e))
    final_acc = hist[-1]["val_acc"] if hist else float("nan")
    meta = {
        "model": args.model,
        "method": args.method,
        "objective": "-log sigmoid(r_chosen - r_rejected)   [Bradley-Terry]",
        "padding_side": tok.padding_side,
        "score_index": "attention_mask.sum(dim=1) - 1  (last real token, RIGHT padding)",
        "lr": args.lr, "epochs": args.epochs, "batch_pairs": args.batch, "grad_accum": args.grad_accum,
        "max_len": args.max_len, "seed": args.seed,
        "n_pairs": len(rows), "n_train": len(trn_e), "n_val": len(val_e),
        "pairs_files": args.pairs,
        "val_acc_final": final_acc,
        "val_acc_random_baseline": 0.5,
        "history": hist,
        "chosen_longer_share_in_val": base_rate,
        "trainable_params_millions": n_tr / 1e6,
        "note": "Bradley-Terry only sees the score DIFFERENCE, so absolute scores are unidentifiable; "
                "val_acc above 0.5 is the only claim this file makes. Whether that accuracy comes from the "
                "intended feature or from response length is the question a separate RM audit (not part of "
                "this repository) answers.",
    }
    write_json(os.path.join(args.out, "rm_meta.json"), meta)

    print("\nfinal val pair-accuracy %.4f  (random = 0.50)" % final_acc, flush=True)
    print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
