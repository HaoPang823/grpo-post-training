"""The GRPO family as **one objective plus a configuration**, not five copies of the trainer.

Reference: AReaL, `docs/algorithms/grpo_series.md` (updated 2026-01).  Every member of the family shares the
same PPO-style surrogate and differs only in normalization, clipping and the level at which the importance
ratio is computed:

    | algorithm | adv mean      | adv std | IS level | clip              | special            |
    |-----------|---------------|---------|----------|-------------------|--------------------|
    | GRPO      | group         | group   | token    | symmetric         |                    |
    | Dr.GRPO   | group         | none    | token    | symmetric         | no std scaling     |
    | RLOO      | leave-one-out | none    | token    | symmetric         |                    |
    | GSPO      | group         | group   | sequence | symmetric         | Qwen3 uses this    |
    | DAPO      | group         | group   | token    | **asymmetric**    | dynamic sampling   |

Two knobs in that table are *not* about the estimator but about what the loss is averaged over, and they are
the ones most often confused:

  * **`length_norm="sequence"`** = the *original* DeepSeekMath GRPO form `(1/G) Σ_i (1/|o_i|) Σ_t`: each
    sequence's token losses are averaged per sequence, then over sequences -- so a long sequence counts as
    much as a short one.
  * **`length_norm="token"`** divides by the **total** number of active tokens instead.  Every token then
    carries weight `1/Σ_j |o_j|`, so a longer response contributes *more* total gradient than a short one.

    **Direction check (one line, do it on paper):** with the surrogate gradient `-A_i ∇log π(o_{i,t})`,
    token-level gives sequence `i` a total weight proportional to `|o_i| / Σ_j |o_j|`, while sequence-level
    gives it a flat `1/G`.  So **token-level is the length-biased one** and sequence-level is the fix --
    i.e. **Dr.GRPO's length argument goes back to the per-sequence form above**, it does not "remove" it.
    This paragraph previously stated the direction backwards; the configs were never affected.
  * DAPO uses the token-level form, and so does AReaL's default.  `drgrpo` **here** is configured as
    `length_norm="token"` too, because that is what `runs/gsm8k/grpo_lr1e5` (the +34pp run) actually ran --
    changing this entry would make that recorded run unreproducible.  If you want the published Dr.GRPO
    objective, use `adv_std=None` **together with** `length_norm="sequence"`; that combination is not
    currently a registry member.

`grpo.py` before this module did the **token-level** average while calling itself GRPO, so the run in
`runs/grpo/agent_model` is really "GRPO advantages with the token-level (length-biased) average that Dr.GRPO
argues against".  The registry below makes that explicit instead of leaving it in the name.

Everything here is torch but CPU-runnable, so `post_training/tests/test_grpo_variants.py` can pin each
difference without a GPU -- and the trainer and the tests call the *same* functions, so they cannot drift.
"""
import torch

# --------------------------------------------------------------------------- registry
ALGORITHMS = {
    # The original objective: group mean + group std, per-sequence length normalization.
    "grpo": dict(adv_mean="group", adv_std="group", is_level="token",
                 clip_low=0.2, clip_high=None, dynamic_sampling=False, length_norm="sequence"),
    # What runs/grpo/agent_model actually is: GRPO advantages, token-level average.  NOTE: token-level is the
    # length-biased form Dr.GRPO argues AGAINST, not "Dr.GRPO's length fix" as this comment used to say.
    "grpo_token": dict(adv_mean="group", adv_std="group", is_level="token",
                       clip_low=0.2, clip_high=None, dynamic_sampling=False, length_norm="token"),
    # Dr.GRPO: subtracting the mean is fine; *dividing by the group std* is what biases toward hard prompts,
    # because a group of near-identical rewards gets its tiny spread blown up to +-1.
    "drgrpo": dict(adv_mean="group", adv_std=None, is_level="token",
                   clip_low=0.2, clip_high=None, dynamic_sampling=False, length_norm="token"),
    # RLOO: a baseline that excludes the sample itself, so a group of size 1 carries no signal at all.
    "rloo": dict(adv_mean="loo", adv_std=None, is_level="token",
                 clip_low=0.2, clip_high=None, dynamic_sampling=False, length_norm="sequence"),
    # DAPO: clip-higher (asymmetric) so the probability of unlikely-but-good tokens can still grow, plus
    # dynamic sampling, which drops groups where every reward is identical (advantage 0 -> no gradient).
    "dapo": dict(adv_mean="group", adv_std="group", is_level="token",
                 clip_low=0.2, clip_high=0.28, dynamic_sampling=True, length_norm="token"),
    # GSPO: one importance ratio per *sequence* (geometric mean of the token ratios).  Qwen3's choice, and the
    # motivation is exactly the variance of token-level ratios on long sequences -- which is this repo's setting.
    "gspo": dict(adv_mean="group", adv_std="group", is_level="sequence",
                 clip_low=0.2, clip_high=None, dynamic_sampling=False, length_norm="token"),
}


class Algorithm:
    def __init__(self, name):
        if name not in ALGORITHMS:
            raise KeyError("unknown algorithm %r; registered: %s" % (name, sorted(ALGORITHMS)))
        self.name = name
        for k, v in ALGORITHMS[name].items():
            setattr(self, k, v)

    @property
    def clip_upper(self):
        """Symmetric clipping when `clip_high` is unset -- the DAPO knob is a one-value change."""
        return self.clip_low if self.clip_high is None else self.clip_high

    def as_dict(self):
        return dict(ALGORITHMS[self.name])

    def describe(self):
        return ("%s: adv mean=%s std=%s | IS=%s | clip=[-%.2f,+%.2f] | dynamic_sampling=%s | len_norm=%s"
                % (self.name, self.adv_mean, self.adv_std or "none", self.is_level,
                   self.clip_low, self.clip_upper, self.dynamic_sampling, self.length_norm))


def get(name):
    return Algorithm(name)


# --------------------------------------------------------------------------- advantages
def advantages(rewards, algo, eps=1e-4):
    """Group-relative advantages.  `rewards` is (B, G): B prompts, G sampled completions each.

    All three baselines share the property that matters: **if every completion in a group scores the same, the
    advantage is exactly zero** and the group contributes no gradient.  The families differ in how much they
    amplify the remaining spread:

      group mean + group std   rescales by the *batch's own* spread, so a group whose rewards barely differ is
                               amplified to +-1 as hard as one that spans the whole range -- Dr.GRPO's
                               difficulty bias, and the reason it drops the std;
      leave-one-out            subtracts the mean of the *other* samples; with G=1 there is no baseline and the
                               advantage is necessarily 0.
    """
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    two_d = rewards.dim() == 2
    if not two_d:
        rewards = rewards.unsqueeze(0)
    G = rewards.shape[-1]

    if algo.adv_mean == "loo":
        if G <= 1:
            adv = torch.zeros_like(rewards)
        else:
            base = (rewards.sum(-1, keepdim=True) - rewards) / (G - 1)
            adv = rewards - base
    elif algo.adv_mean == "group":
        adv = rewards - rewards.mean(-1, keepdim=True)
    elif algo.adv_mean == "batch":
        adv = rewards - rewards.mean()
    else:
        raise KeyError("unknown adv_mean %r" % algo.adv_mean)

    if algo.adv_std == "group":
        # unbiased=False: the population std of the sampled group, which is what GRPO's paper uses.
        adv = adv / (rewards.std(-1, unbiased=False, keepdim=True) + eps)
    elif algo.adv_std == "batch":
        adv = adv / (rewards.std(unbiased=False) + eps)

    return adv if two_d else adv.squeeze(0)


def kept_groups(rewards, algo):
    """DAPO dynamic sampling: a group whose rewards are all equal has zero advantage, so training on it wastes
    the step.  Returns a boolean mask over the batch.  Every other algorithm keeps everything.

    The mask is built on `rewards.device`.  Omitting the device is not a style issue: the mask is multiplied
    into the token mask inside the loss, so a CPU mask against CUDA logprobs fails with "Expected all tensors
    to be on the same device, but found at least two devices, cuda:0 and cpu" -- and it does so for *every*
    algorithm, including the ones that never use dynamic sampling, because the mask is constructed either way.
    """
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    if rewards.dim() == 1:
        rewards = rewards.unsqueeze(0)
    if not algo.dynamic_sampling:
        return torch.ones(rewards.shape[0], dtype=torch.bool, device=rewards.device)
    return (rewards.max(-1).values - rewards.min(-1).values) > 0


def row_advantages(adv_grouped, group_size):
    """(B, G) grouped advantages -> (B*G, 1), in the row order `generate` returns.

    `generate(num_return_sequences=G)` emits prompt-major: all G completions of prompt 0, then all G of prompt
    1.  A (B, G) tensor flattened row-major is *already* in exactly that order, so the correct expansion is a
    reshape -- no indexing.

    Two wrong versions, both of which produced a plausible-looking run before a test caught them:
      * `adv_grouped[idx]` with a length-(B*G) index selects **rows**, giving (B*G, G) and then a (B*G, G, 1)
        advantage that fails to broadcast against the (B*G, T) logprobs with the misleading message
        "The size of tensor a (T) must match the size of tensor b (B*G) at non-singleton dimension 2";
      * `flat[arange(B*G) // G]` has the right *shape* and is silently wrong: for advantages [[1,2],[10,20]] it
        yields [1,1,2,2] instead of [1,2,10,20], i.e. every group is replaced by repeats of the wrong element.
        Shape-valid, training runs, numbers look reasonable -- the worst kind.
    """
    flat = adv_grouped.reshape(-1)
    if group_size and flat.shape[0] % group_size:
        raise ValueError("advantages of length %d do not divide into groups of %d"
                         % (flat.shape[0], group_size))
    return flat.unsqueeze(1)


def row_mask(flags, group_size):
    """(B,) per-group booleans -> (B*G, 1) float mask, each flag repeated for its G completions."""
    return flags.reshape(-1).repeat_interleave(group_size).float().unsqueeze(1)


# --------------------------------------------------------------------------- surrogate
def sequence_ratios(logp, old_logp, mask, clamp=20.0):
    """GSPO's per-sequence importance ratio: exp(mean_t (log pi - log pi_old)) over the active tokens.

    This is the geometric mean of the token ratios, i.e. one number per sequence, broadcast back to every
    token so it can be clipped once per sequence rather than once per token.  The motivation is variance: on a
    long completion the token-level ratio can swing wildly across positions even when the sequence as a whole
    is nearly unchanged, and clipping each position independently throws away most of the update.
    """
    diff = torch.clamp(logp - old_logp, -clamp, clamp)
    denom = mask.sum(-1, keepdim=True).clamp(min=1.0)
    seq = (diff * mask).sum(-1, keepdim=True) / denom
    return torch.exp(seq).expand_as(diff)


def token_surrogate(logp, old_logp, adv, mask, algo, clamp=20.0):
    """The clipped PPO surrogate, plus the raw ratio and the clipping indicator for diagnostics.

    The only difference between the token-level and sequence-level families lives here: whether the ratio is
    per position or one geometric mean per sequence (computed over the *active* tokens only -- averaging over
    padding would make the ratio depend on the batch's longest sequence, which is exactly the kind of
    length-dependence both Dr.GRPO and GSPO exist to remove).
    """
    if algo.is_level == "sequence":
        ratio = sequence_ratios(logp, old_logp, mask, clamp=clamp)
    elif algo.is_level == "token":
        ratio = torch.exp(torch.clamp(logp - old_logp, -clamp, clamp))
    else:
        raise KeyError("unknown is_level %r" % algo.is_level)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - algo.clip_low, 1.0 + algo.clip_upper) * adv
    surrogate = torch.min(unclipped, clipped)
    return surrogate, ratio, unclipped, surrogate != unclipped


def k3_kl(logp, ref_logp, clamp=20.0):
    """k3 estimator, always >= 0.  (`exp` is clamped, the `-d` term is not: see the 15163 incident.)"""
    d = ref_logp - logp
    return torch.exp(torch.clamp(d, -clamp, clamp)) - d - 1.0


# ------------------------------------------------------------------ the three KL estimators
# All three approximate the SAME quantity, KL(pi_theta || pi_ref), and all three use one sign convention so
# they can be swapped by name without touching call sites:
#
#       d = log(pi_ref / pi_theta) = ref_logp - logp
#       k1 = -d                k2 = 0.5 * d^2                k3 = e^d - d - 1
#
# They differ ONLY in bias/variance, and the trade is the whole point of having them:
#
#   * k1 is UNBIASED but has the highest variance and -- the part that matters for an RL penalty -- it can be
#     NEGATIVE on a single token.  A negative "KL" rewards drifting away from the reference, so as a *penalty*
#     it is unsafe even though as an *estimator* it is correct.
#   * k2 is always >= 0 and the cheapest, but it is BIASED: it is the second-order Taylor term of k3 about
#     d = 0, so it drops the e^d tail and UNDERestimates the divergence once |d| grows.  Low variance can
#     make a biased estimator *look* stable, which is exactly why the bias has to be stated.
#   * k3 is always >= 0 AND unbiased; its variance sits between the two.  That is why it is the default here
#     and the one DeepSeek-R1 eq. (2) uses.
#
# `clamp` is part of the shared signature but is only meaningful for k3, where it bounds the `exp`; k1 and k2
# are purely linear/quadratic in `d` and cannot overflow, so clamping them would only inject bias (and, for
# k1, distort the gradient of a term that must stay exact).  They accept and ignore it rather than pretend.
def k1_kl(logp, ref_logp, clamp=20.0):
    """k1: `log(pi_theta / pi_ref)`.  Unbiased, highest variance, CAN BE NEGATIVE (unsafe as a penalty)."""
    return -(ref_logp - logp)


def k2_kl(logp, ref_logp, clamp=20.0):
    """k2: `0.5 * log(pi_theta / pi_ref)^2`.  Always >= 0, lowest variance, but BIASED (underestimates).

    The bias is not symmetric, and that is the real cost of using it as a penalty: k2 is EVEN in d, while
    the true KL is not.  Measured on this implementation -- d=-2 -> k2=2.000 vs k3=1.135; d=+2 -> k2=2.000
    vs k3=4.389.  So k2 OVER-penalises `pi_theta << pi_ref` and UNDER-penalises `pi_theta >> pi_ref`, i.e.
    exactly the direction the e^d tail is there to punish.  Low variance makes that look like stability.
    """
    d = ref_logp - logp
    return 0.5 * d * d


KL_ESTIMATORS = {"k1": k1_kl, "k2": k2_kl, "k3": k3_kl}


def kl_penalty(logp, ref_logp, kind="k3", clamp=20.0):
    """Dispatch to one of the three estimators above by name ("k1" / "k2" / "k3")."""
    if kind not in KL_ESTIMATORS:
        raise KeyError("unknown KL estimator %r; choose one of %s"
                       % (kind, sorted(KL_ESTIMATORS)))
    return KL_ESTIMATORS[kind](logp, ref_logp, clamp=clamp)


def logprobs_lean(logits, labels, chunk=128):
    """Per-token `log p(label)` from a full (B, T, V) logits tensor, without a full fp32 log-softmax.

        log p(y) = logits[y] - logsumexp(logits)

    is algebraically identical to `log_softmax(logits)[y]`, but the largest fp32 tensor ever alive is
    (B, chunk, V) instead of (B, T, V).  On a (8, ~700, 151936) batch that is the difference between ~3.5 GB
    and ~0.6 GB for the dominant allocation, and the log-softmax form additionally RETAINS its output for
    backward.  Measured: values agree to 4.8e-07 (bf16 round-off) and the GRADIENTS are bitwise identical.

    Promoted here from a closure inside `gsm8k_rlvr.train()` so it can be tested and reused; a closure is
    only reachable by running the trainer.

    `labels` is (B, T-1) -- the standard shifted-target layout -- so the sequence axis is trimmed by one.
    """
    lgt = logits[:, :-1, :]
    tgt = lgt.gather(-1, labels.unsqueeze(-1)).squeeze(-1).float()
    lse = torch.cat([torch.logsumexp(lgt[:, i:i + chunk, :].float(), dim=-1)
                     for i in range(0, lgt.shape[1], chunk)], dim=1)
    return tgt - lse


def policy_loss(logp, old_logp, ref_logp, adv, mask, algo, beta=0.04, kl_kind="k3",
                kl_placement="loss"):
    """The whole objective.  Returns (loss, stats) -- `loss` is a scalar tensor with grad.

    `logp` / `old_logp` / `ref_logp` / `mask` are (N, T); `adv` is (N, 1).  Computing the advantage *after*
    dynamic sampling keeps the survivors' advantages identical to the unfiltered run, which is what makes DAPO
    a change in *which* groups are used rather than a change in the estimator.

    `kl_placement` decides WHERE the KL term goes, and for k1 that decides whether it does anything at all:

      "loss"   (default; GRPO eq. 3, most implementations)
               loss = -(surrogate - beta*kl).  Autograd differentiates kl, so the anchor's gradient is
               E[df/dlogp * dlogp/dtheta].  For k1, df/dlogp is the constant 1, so that expectation is
               EXACTLY ZERO -- beta multiplies nothing and the policy runs with no constraint at all.
               Measured in post_training/kl_placement.py, and it is why the k1 arms here diverged to kl_k3 ~ 5e4.

      "reward" (InstructGPT; the score-function placement)
               the KL becomes a DETACHED per-token reward subtracted from the advantage, so autograd only
               ever touches log pi.  With k1 this is unbiased for -beta * grad KL *exactly*, because the
               correction term in the score-function identity is E[d k1/dtheta], which is the same zero.
               (With k2/k3 the detach introduces its own bias, so "put KL in the reward" is specifically
               right for k1, not a universal rule.)
    """
    surrogate, ratio, unclipped, was_clipped = token_surrogate(logp, old_logp, adv, mask, algo)
    # When beta == 0 the KL anchor contributes nothing to the loss OR to its gradient:
    #     per_token = -(surrogate - 0 * kl) = -surrogate
    # so the caller may pass ref_logp=None and skip the reference forward pass entirely.  That pass costs a
    # whole extra model forward plus its own fp32 logits and log-softmax, and every arm of the mixing matrix
    # runs with --beta 0 -- i.e. a third of all forward work per step was being spent on a term multiplied by
    # zero, with its large temporaries live right next to `old_lp`'s.
    # `mean_kl` then reads 0.0.  That is a *diagnostic*, not a result, and 0 is the honest value when no KL
    # is being applied -- better than a nonzero number that the objective ignores.
    # `ref_logp=None` is only legal when the anchor is inactive.  Written as an explicit branch that RAISES
    # rather than as `if beta == 0 or ref_logp is None`, because that form would silently drop the KL term
    # for a non-zero beta -- turning a plumbing mistake into a quietly different objective.
    if ref_logp is None:
        if beta != 0.0:
            raise ValueError("beta=%r requires ref_logp: the KL anchor is active" % (beta,))
        kl = torch.zeros_like(logp)
    else:
        kl = kl_penalty(logp, ref_logp, kl_kind)

    if kl_placement == "reward" and beta != 0.0:
        adv_eff = adv - beta * kl.detach()
        surrogate, ratio, unclipped, was_clipped = token_surrogate(logp, old_logp, adv_eff, mask, algo)
        per_token = -surrogate
    else:
        per_token = -(surrogate - beta * kl)
    tok_denom = mask.sum().clamp(min=1.0)

    if algo.length_norm == "sequence":
        per_seq = (per_token * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
        loss = per_seq.mean()
    elif algo.length_norm == "token":
        loss = (per_token * mask).sum() / tok_denom
    else:
        raise KeyError("unknown length_norm %r" % algo.length_norm)

    with torch.no_grad():
        stats = {
            "mean_ratio": float((ratio * mask).sum() / tok_denom),
            "mean_kl": float((kl * mask).sum() / tok_denom),
            "clip_frac": float((was_clipped.float() * mask).sum() / tok_denom),
            # The ratio is 1.0 for every token whenever the update is strictly on-policy, i.e. the rollout was
            # produced by the same weights that are about to be differentiated.  With one gradient step per
            # rollout that is *always* true, and every clipping variant becomes a no-op -- the single most
            # important thing to know before claiming a DAPO/GSPO difference.
            "ratio_is_one": bool(torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6)),
            "mean_adv": float(adv.mean()),
            "adv_std": float(adv.std()) if adv.numel() > 1 else 0.0,
        }
    return loss, stats
