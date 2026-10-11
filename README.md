# GRPO / PPO post-training, from the objective up

Two self-contained projects about **post-training language models**:

| | what it is | needs |
|---|---|---|
| **`post_training/`** | A hand-written GRPO/PPO trainer family, a Bradley-Terry reward model, GSM8K RLVR, and the two small gradient probes that decided where the KL anchor goes. No TRL, no `GRPOTrainer`, no `PPOTrainer` -- the objectives are written out. | torch for the maths and the tests; `transformers` + `peft` and a GPU for actual training |
| **`agent_min/`** | A 843-line ReAct / Plan-and-Execute agent with context management, plus an ablation driver and a **failure-attribution** evaluator, on a synthetic multi-hop corpus that needs no network. | an instruct model (a cached `Qwen/Qwen2.5-1.5B-Instruct` is enough) |

Nothing here is a wrapper around a library. That is the point of the repository: the interesting content is the
places where writing the objective yourself forces a decision you would otherwise never see -- where the KL term
goes, which member of the GRPO family you are actually running, whether the clip can bind at all, and whether an
agent's failure was the model or the loop.

---

## Project 1 -- `post_training/`

### The trainer family

`grpo_variants.py` is the core: a six-field configuration table (advantage estimator, std scaling, length
normalisation, clip bounds, dynamic sampling, importance-sampling level) from which **six algorithm variants**
are generated -- `grpo`, `grpo_token`, `drgrpo`, `rloo`, `dapo`, `gspo`. The point of a *family* is that the
members differ in exactly one place, so `post_training/tests/test_grpo_variants.py` has one test per difference
and asserts the number each variant produces, rather than one test that "the loss goes down" (which passes for
five algorithms and several wrong ones).

`grpo.py` is the same objective written out longhand against a verifiable, *executed* reward, and it is what the
tests cross-check the tensor implementation against.

### The results this repository can actually demonstrate

Run them; the numbers below are outputs, not claims.

```bash
python post_training/kl_placement.py      # where the KL term goes
python post_training/anchor_gradient.py   # whether the anchor is a spring at all
```

`kl_placement.py` differentiates both placements of the same three KL estimators on a 2-outcome softmax and
compares the expected gradient with the analytic `-grad KL`. With `k1` in the **loss**, the expected gradient is
exactly `[0, 0]`: `k1 = ref_logp - logp` has derivative 1 w.r.t. `logp`, so `E[d k1/d theta] = grad 1 = 0` and
`beta` multiplies nothing -- the policy is effectively **unconstrained** while the config still says it has a KL
penalty. The same estimator placed in the **reward** matches the analytic gradient.

`anchor_gradient.py` asks the second question the argument above does not answer: does the anchor *pull back*?
It autodiffs the real `kl_penalty()` and reports, per estimator and per divergence, whether one descent step
shrinks `|d|`. `k1` is a straight line with no minimum at the reference -- its step has the *same sign* as `d`,
so it pushes further away. `k2` and `k3` are bowls. That distinction is why this repository's `k1` arms are
reported as diverging while `k3` is the default.

### The PPO fidelity check

`post_training/tests/test_ppo_paper_fidelity.py` pins the objective against Schulman et al. (2017),
arXiv:1707.06347: eq (7) elementwise including the `min()`'s **asymmetry** (for `A < 0` above the clip the
unclipped value wins, so the same ratio does *not* saturate), the sign convention that makes gradient descent
equal gradient ascent on eq (9), and an explicit test that this project's KL penalty is an RLHF-style addition
the paper does not contain -- kept separate so the distinction cannot quietly disappear.

### Reward model

`train_rm.py` is a Bradley-Terry reward model: initialise from an SFT/base model, replace the LM head with a
scalar head, fit `-log sigmoid(r_chosen - r_rejected)`. The padding invariant is *asserted, not assumed* -- the
score is read at the last real token, so padding must be RIGHT. It emits `rm_scores.jsonl` for train pairs as
well as val, because whether the RM's errors are systematic (length bias) rather than noise is a question you
cannot answer from validation accuracy alone.

---

## Quickstart

### Runs here, with nothing but `torch` + `pytest`

```bash
pip install pytest torch

python -m pytest                # 42 tests, CPU only, no model, no data
```

Measured on this repository: **42 passed** -- 31 in `post_training/tests/test_grpo_variants.py` and 11 in
`post_training/tests/test_ppo_paper_fidelity.py`. (The `-q` line is `42 passed`; `--collect-only -q` prints
`42 tests collected`.)

These two files are the independently runnable subset of a larger private test suite. The rest of that suite
tests components -- an agent audit sandbox, a memory module, a retrieval package -- that are **not** in this
repository, so those tests are not here and their counts are not claimed here.

Also runnable with `torch` alone (they print a table and exit):

```bash
python post_training/kl_placement.py
python post_training/anchor_gradient.py
```

`post_training/grpo_min.py` is a whiteboard version of the same objective -- rollout, group baseline, clipped
ratio, KL, `mu` inner iterations -- written to be read and re-derived rather than run. It has no `main()`; import
it, or read it.

`post_training/grpo.py` **imports** with `torch` alone, and its pure-python maths (`group_advantages`, `k3_kl`,
`grpo_token_loss`) is exercised by the tests via that import. Its `main()` -- the step-level trainer -- needs the
audit sandbox described below and raises a clear `ImportError` without it.

### Runs here, needing a model but no other artefacts

```bash
python agent_min/run_eval.py --policies none truncate summarize retrieve --budget 900 --n 24
python agent_min/run_ablations.py            # all five comparisons, shells out to run_eval.py
python agent_min/run_ablations.py --dry-run  # print the commands instead
```

`agent_min/` needs an instruct model and nothing else: the corpus is synthesised locally
(`corpus.build`), scoring is exact match against a synthesised answer, and no judge model is involved. It
downloads `Qwen/Qwen2.5-1.5B-Instruct` by default; `--model` overrides it.

### What needs artefacts you have to supply

**This repository contains no model weights and no datasets.** These three entry points are here because the
training and evaluation logic is the interesting part, but they will not run against a fresh clone:

| file | needs | why it is not here |
|---|---|---|
| `post_training/seq_rm_rl.py` | a trained reward model (`rm_backbone.pt` + `rm_head.pt`) **and** a preference-pair JSONL | RM weights are derived artefacts; the terms they were trained under are not ours to redistribute. The pairs are a third-party dataset |
| `post_training/gsm8k_rlvr.py` | the GSM8K JSONL splits (`--stage fetch` downloads them) | data, not code. It is the original OpenAI release (MIT), ~2 MB |
| `post_training/train_rm.py` | a preference-pair JSONL (the same one) | as above |

All of their paths are environment variables, with defaults that reproduce the layout this code was extracted
from. Point them at your own copies:

| variable | used by | default | exists on the author's machine? |
|---|---|---|---|
| `AUDIT_RM_DIR` | `seq_rm_rl.py` | `<audit-tree>/runs/rm/bt_1p5b_full` | yes (2.9 GB) |
| `AUDIT_PAIRS` | `seq_rm_rl.py`, `train_rm.py` | `<private-tree>/_e2e_run_20260926/eval/one_epoch_sign_vs_dpo/pku_safe_rlhf_pairs.jsonl` | yes (12 MB) |
| `AUDIT_REPO` | `seq_rm_rl.py`, `train_rm.py` | the root of the private tree this repository was extracted from (found by walking up from this file) | yes |
| `GSM8K_DATA` | `gsm8k_rlvr.py` | `<repo>/data/gsm8k` -- deliberately repo-local so `--stage fetch` can populate it without writing into another tree | after `--stage fetch` |
| `AUDIT_LLM`, `GSM8K_MODEL` | policy base model | `Qwen/Qwen2.5-1.5B-Instruct` | downloaded |
| `AUDIT_RM_LLM` | `seq_rm_rl.py` RM backbone | `Qwen/Qwen2.5-1.5B-Instruct` | downloaded |
| `AUDIT_TRAJECTORIES`, `AUDIT_CORPUS`, `AUDIT_SFT_ADAPTER` | `grpo.py` | repo-relative | **no** -- see below |

The split is deliberate. The reward-model weights and the preference pairs **cannot be obtained** from this
repository or from the internet, so their defaults point at where they actually are. GSM8K **can** be fetched,
so its default is repo-local and `--stage fetch` fills it. `grpo.py`'s three constants stay repo-relative rather
than pointing at the private tree's `corpus/`, because that directory holds unrelated personal documents and
naming it in a public default would be wrong even as a fallback.

`post_training/train_rm.py` is what produces the `AUDIT_RM_DIR` contents, so the reward model is reproducible
from preference pairs even though its weights are not distributed.

`post_training/grpo.py` additionally needs the **audit sandbox** the step reward executes actions against
(`agent_audit/` plus its `agent/` toolbox). That is a separate, unpublished project; those imports are deferred
to first use precisely so the objective stays importable and testable without it.

---

## `agent_min/` -- and why failure attribution matters more than the score

A ReAct vs Plan-and-Execute agent over a synthetic `person -> employer -> city -> country` corpus, 24 questions
(12 two-hop, 12 three-hop) plus 24 sets of same-template distractor facts -- 108 documents. Every entity name is
invented, so parameter memory cannot substitute for tool use, and retrieval is a deliberately weak three-line
word-overlap search so that the thing under test is **context management**, not retrieval quality.

Four context policies (`none` / `truncate` / `summarize` / `retrieve`), four loop terminations, two architectures,
two tool sets. Every condition in `run_ablations.py` differs from its partner in **exactly one argument**, and
every condition shells out to `run_eval.py` so there is exactly one implementation of the loop.

The evaluator records **why** each run failed, not just that it did: `max_steps`, repeated-action detection
(the model re-issuing a search it already ran), action-parse failure, budget exhaustion. A drop with the same
failure labels means the change made the model worse at the same thing; a drop with **new** labels means a
different mechanism broke. That is the difference between a number and an explanation, and it is the part this
project is actually about. Failure taxonomy details are in `agent_min/README.md`.

Peak context tokens are logged next to success rate on purpose: if the policies score the same but their peak
token counts differ twofold, the honest conclusion is "this budget was never tight enough for the policy to
matter", not "context management does not help".

---

## Layout

```
post_training/
  grpo_variants.py        6-field config table -> 6 algorithm variants + k1/k2/k3 + clipped surrogate
  grpo.py                 the step-level GRPO trainer, objective written out against an executed reward
  grpo_min.py             whiteboard version, no dependencies beyond torch
  seq_rm_rl.py            GRPO/PPO against a biased neural reward model; k1/k2/k3 compared  [needs artefacts]
  gsm8k_rlvr.py           response-level RLVR on GSM8K: verifiable reward, no reward model     [needs data]
  train_rm.py             Bradley-Terry reward model, hand-written                            [needs data]
  kl_placement.py         KL in the loss vs in the reward: expected-gradient table
  anchor_gradient.py      is the anchor a spring? per-estimator, per-divergence
  io_utils.py             read_jsonl / write_json
  tests/
    test_grpo_variants.py        31 tests: one per difference between family members
    test_ppo_paper_fidelity.py   11 tests: the PPO objective against arXiv:1707.06347
agent_min/
  agent.py  tools.py  memory.py  corpus.py  run_eval.py  run_ablations.py  README.md
```

## Status and honesty notes

- The unit tests and the two KL probes are CPU-only and reproducible on a laptop. Everything that trains is
  single-GPU and was run on one 32 GB card.
- No number in this README is a claim about a private repository. The two that appear (`42 passed`,
  `843 lines`) are printed by commands given above.
- A companion preprint is archived at **DOI 10.5281/zenodo.23300687**.
- Not included, and deliberately so: the agent audit sandbox, the memory/retrieval packages, the SFT and
  preference-model training code, and every `runs/**` artefact (weights, logs).

## License

MIT -- see `LICENSE`.
