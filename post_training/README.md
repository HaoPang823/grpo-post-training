# `post_training/` -- the trainer family and the reward model

Project 1 of this repository. The top-level [`README.md`](../README.md) has the full story; this file is the
orientation for the directory itself.

## What is here

| file | what it is | runs with |
|---|---|---|
| `grpo_variants.py` | The core. A six-field configuration table (advantage estimator, std scaling, length normalisation, clip bounds, dynamic sampling, importance-sampling level) from which six variants are generated: `grpo`, `grpo_token`, `drgrpo`, `rloo`, `dapo`, `gspo`. Plus `k1`/`k2`/`k3` and the clipped surrogate. All CPU-runnable. | `torch` |
| `grpo.py` | The same objective written out longhand against a **verifiable, executed** reward (the proposed tool call is run against a sandbox and scored -- no reward model, no critic). Its pure-python maths is what the tests cross-check `grpo_variants.py` against. | imports with `torch`; `main()` needs the unpublished audit sandbox |
| `grpo_min.py` | Whiteboard version: rollout, group baseline, clipped ratio, KL, `mu` inner iterations. No `main()`; it is meant to be read and re-derived. | `torch` |
| `kl_placement.py` | KL in the loss vs in the reward, differentiated for `k1`/`k2`/`k3` on a 2-outcome softmax and compared with the analytic `-grad KL`. | `torch` |
| `anchor_gradient.py` | Is the anchor a spring? Autodiffs the real `kl_penalty()` and reports, per estimator and per divergence, whether one descent step shrinks `\|d\|`. | `torch` |
| `seq_rm_rl.py` | GRPO and PPO against a **biased neural reward model**, comparing `k1`/`k2`/`k3`. | + RM weights, preference pairs |
| `gsm8k_rlvr.py` | Response-level RLVR on GSM8K (verifiable outcome reward, no reward model, no critic). | + GSM8K JSONL |
| `train_rm.py` | Bradley-Terry reward model: scalar head on an SFT/base backbone, `-log sigmoid(r_chosen - r_rejected)`. | + preference pairs |
| `io_utils.py` | `read_jsonl` / `write_json`. | `-` |
| `pad_probe.py` | Re-runs the GSM8K baseline under each padding side and reports, per batch, what the **longest** (unpadded) row did -- plus a failure taxonomy. Written to settle a misattribution, see below. | + GSM8K JSONL |
| `zero_pass_analysis.py` | Turns the two `pad_probe.py` runs into `REPORT_ZERO_PASS.md`: one knob at a time, so the attribution is causal rather than narrative. | `-` (reads the probe output) |
| `tests/test_grpo_variants.py` | 31 tests -- one per difference between family members, so a variant that silently becomes another variant fails. | `pytest`, `torch` |
| `tests/test_ppo_paper_fidelity.py` | 11 tests -- the PPO objective against Schulman et al. (2017), arXiv:1707.06347, including the `min()`'s asymmetry and the sign convention. | `pytest`, `torch` |

### One corrected claim

This project once read **exactly 0.000** on 200 GSM8K questions and blamed right padding. Re-running the
original configuration separated the three bugs that were live at once: right padding costs **28.0 pp**
(0.3550 → 0.0750), a 320-token cap costs **7.0 pp**, and a `####`-only parser -- the model answers with
`\boxed{n}` -- gives **exactly 0.0000 under left padding too**. So the zero was the parser, not the padding;
fixing the padding first moved nothing, which is the tell. The longest row of each batch has no pad and its
completion is **byte-identical** under either side (25/25 batches), so padding never could have produced the
zero. Numbers, method and the raw failure taxonomy: `REPORT_ZERO_PASS.md`.

## Run it

```bash
python -m pytest                 # from the repository root: 42 passed, CPU only, no model, no data
python post_training/kl_placement.py
python post_training/anchor_gradient.py
```

These run out of the box. `seq_rm_rl.py`, `gsm8k_rlvr.py` and `train_rm.py` also *import* and `--help` out of
the box, but they need artefacts that are not distributed here -- reward-model weights and preference data
(see "What needs artefacts you have to supply" in the top-level README). Their paths are environment variables:

```bash
export AUDIT_RM_DIR=/path/to/runs/rm/bt_1p5b_full     # rm_backbone.pt + rm_head.pt
export AUDIT_PAIRS=/path/to/pku_safe_rlhf_pairs.jsonl # prompt/chosen/rejected JSONL
export GSM8K_DATA=/path/to/data/gsm8k                 # or just: --stage fetch
```

`train_rm.py` is what produces the contents of `AUDIT_RM_DIR`, so the reward model is reproducible from
preference pairs even though its weights are not shipped.

## Imports

Everything in this directory imports its siblings by bare name (`import grpo_variants`), so run the scripts as
scripts -- `python post_training/kl_placement.py` -- which puts this directory on `sys.path` automatically. The
tests add it explicitly, so `python -m pytest` works from the repository root without installing anything.

## License

MIT -- see [`../LICENSE`](../LICENSE).
