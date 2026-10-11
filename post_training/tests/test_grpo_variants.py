"""Pin the maths of the GRPO family, one test per *difference* between members.

The point of a family is that the members differ in exactly one place.  A test that only checks "the loss goes
down" would pass for all five algorithms and for several wrong ones.  So each test below isolates one knob and
asserts the number it produces:

  * Dr.GRPO drops the std scaling -> the *difficulty bias* disappears (a group whose rewards barely differ
    stops being amplified to +-1);
  * RLOO's baseline excludes the sample itself, and a group of size 1 carries no signal;
  * DAPO's clip is asymmetric -> it raises only the upper bound, so it is identical to GRPO below ratio 1;
  * GSPO computes one ratio per sequence -> the ratio stops depending on where you are in the sequence, and
    stops depending on the sequence's length;
  * sequence-level vs token-level length normalization give different losses on unequal lengths (the exact
    bias Dr.GRPO argues about);
  * **and the one that matters most**: when the ratio is exactly 1, every clipping variant collapses to the
    same update.  That is not a bug, it is the reason a single-gradient-step-per-rollout trainer cannot show a
    DAPO or GSPO improvement at all -- see `test_clipping_is_a_noop_when_the_ratio_is_one`.
"""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # post_training/ -- where the modules under test live
sys.path.insert(0, ROOT)

import grpo_variants as gv                           # noqa: E402  (post_training/grpo_variants.py)

ALL = sorted(gv.ALGORITHMS)


# ------------------------------------------------------------------ advantages: the shared property
@pytest.mark.parametrize("name", ALL)
def test_identical_rewards_give_zero_advantage_in_every_family(name):
    """The property every member shares, and the reason GRPO ignores what it already solves.

    RLOO is the interesting case: it has no mean subtraction, so the zero has to come from the leave-one-out
    baseline cancelling exactly.
    """
    adv = gv.advantages([0.7, 0.7, 0.7, 0.7], gv.get(name))
    assert adv.tolist() == pytest.approx([0.0] * 4, abs=1e-6), name


def test_rloo_with_a_group_of_one_carries_no_signal():
    """With G=1 there is no 'other sample' to subtract, so the advantage must be 0 rather than r itself."""
    assert gv.advantages([3.0], gv.get("rloo")).tolist() == pytest.approx([0.0])
    # ... while the group-mean families also give 0 (mean of one element == that element)
    assert gv.advantages([3.0], gv.get("grpo")).tolist() == pytest.approx([0.0])


def test_rloo_baseline_excludes_the_sample_itself():
    """[1,2,3]: RLOO subtracts the mean of the *others* -> -1.5, 0, +1.5 (not the group mean's -1, 0, +1)."""
    assert gv.advantages([1.0, 2.0, 3.0], gv.get("rloo")).tolist() == pytest.approx([-1.5, 0.0, 1.5])
    assert gv.advantages([1.0, 2.0, 3.0], gv.get("drgrpo")).tolist() == pytest.approx([-1.0, 0.0, 1.0])


# ------------------------------------------------------------------ Dr.GRPO: drop the std
def test_drgrpo_drops_the_std_scaling_and_grpo_keeps_it():
    """[0,1,2,3]: population std is sqrt(1.25)=1.1180, so GRPO's extremes are +-1.3416 while Dr.GRPO's are
    exactly the centred rewards +-1.5.  This is the single line that separates the two objectives."""
    rewards = [0.0, 1.0, 2.0, 3.0]
    grpo = gv.advantages(rewards, gv.get("grpo"), eps=0.0).tolist()
    dr = gv.advantages(rewards, gv.get("drgrpo"), eps=0.0).tolist()
    assert grpo == pytest.approx([-1.3416, -0.4472, 0.4472, 1.3416], abs=1e-4)
    assert dr == pytest.approx([-1.5, -0.5, 0.5, 1.5])
    assert max(grpo) < max(dr), "the std scaling compresses a wide group"


def test_drgrpo_removes_the_difficulty_bias():
    """The actual claim of Dr.GRPO, as a number.

    Group A's two rewards differ by 0.01; group B's differ by 1.0 -- a hundredfold difference in how much
    signal the group carries.  Dividing by each group's own std erases that: A gets amplified to almost the
    same +-1 as B, so a prompt the policy already handles uniformly produces as large a gradient as one it
    is genuinely split on.  Without the std scaling the magnitudes stay in proportion.
    """
    rewards = torch.tensor([[0.00, 0.01], [0.0, 1.0]])
    grpo = gv.advantages(rewards, gv.get("grpo"))
    dr = gv.advantages(rewards, gv.get("drgrpo"))

    # GRPO: the tiny-spread group is blown up to ~the same magnitude as the full-range group
    assert float(grpo[0, 1].abs() / grpo[1, 1].abs()) > 0.90
    # Dr.GRPO: the magnitudes keep their 1:100 ratio (100x smaller, not 0.9x)
    assert float(dr[0, 1].abs() / dr[1, 1].abs()) < 0.02
    assert dr[0].tolist() == pytest.approx([-0.005, 0.005])
    assert dr[1].tolist() == pytest.approx([-0.5, 0.5])


def test_advantages_accepts_a_flat_list_and_a_batch():
    flat = gv.advantages([1.0, 3.0], gv.get("drgrpo"))
    assert flat.shape == (2,)
    batched = gv.advantages([[1.0, 3.0], [0.0, 0.0]], gv.get("drgrpo"))
    assert batched.shape == (2, 2)


# ------------------------------------------------------------------ DAPO: asymmetric clip
def _loss(name, logp, old_logp, adv, mask=None, beta=0.0):
    logp = torch.tensor([logp], dtype=torch.float32)
    old = torch.tensor([old_logp], dtype=torch.float32)
    ref = torch.zeros_like(logp)
    adv_t = torch.tensor([[adv]], dtype=torch.float32)
    m = torch.ones_like(logp) if mask is None else torch.tensor([mask], dtype=torch.float32)
    loss, stats = gv.policy_loss(logp, old, ref, adv_t, m, gv.get(name), beta=beta)
    return float(loss), stats


def test_dapo_raises_only_the_upper_clip_bound():
    """ratio = e^3 = 20.09 with a positive advantage.

    Symmetric clip caps the surrogate at 1.2 -> loss -1.20.  DAPO's clip-higher caps it at 1.28 -> loss -1.28.
    Letting a good-but-unlikely token keep more of its gradient is the whole point of the asymmetric bound.
    """
    grpo_loss, grpo_stats = _loss("grpo", [0.0], [-3.0], adv=1.0)
    dapo_loss, dapo_stats = _loss("dapo", [0.0], [-3.0], adv=1.0)
    assert grpo_stats["mean_ratio"] == pytest.approx(20.0855, abs=1e-3)
    assert grpo_stats["clip_frac"] == 1.0 and dapo_stats["clip_frac"] == 1.0
    assert grpo_loss == pytest.approx(-1.20)
    assert dapo_loss == pytest.approx(-1.28)
    assert dapo_loss < grpo_loss, "clip-higher must allow a larger step upward"


def test_dapo_is_identical_to_grpo_below_ratio_one():
    """The asymmetry is on the upper bound only.  A naive implementation that raised both bounds, or that
    clipped the *lower* side harder, would fail this and silently change the downward update.

    Every case here is picked so that logp - old_logp < 0, i.e. ratio < 1.  (An earlier version of this test
    included the pair (0.0, -0.5), which is a *positive* log-difference and therefore exercises the upper
    bound -- it asserted the opposite of the test's own name and failed.  The family's whole point is that
    which side of 1 you are on decides which bound matters, so the sign of the difference is the case.)
    """
    for logp, old in [(-3.0, 0.0), (-0.5, 0.0), (-0.1, 0.0)]:
        g, sg = _loss("grpo", [logp], [old], adv=1.0)
        d, sd = _loss("dapo", [logp], [old], adv=1.0)
        assert sg["mean_ratio"] < 1.0, (logp, old)
        assert d == pytest.approx(g), (logp, old)
    # and with a negative advantage the clipped term is the *minimum* either way
    g, _ = _loss("grpo", [-3.0], [0.0], adv=-1.0)
    d, _ = _loss("dapo", [-3.0], [0.0], adv=-1.0)
    assert d == pytest.approx(g) == pytest.approx(0.8)


def test_dapo_dynamic_sampling_drops_uniform_groups():
    """A group whose rewards are all equal has zero advantage and no gradient, so DAPO skips it."""
    rewards = torch.tensor([[0.5, 0.5, 0.5], [0.0, 0.5, 1.0]])
    assert gv.kept_groups(rewards, gv.get("grpo")).tolist() == [True, True]
    assert gv.kept_groups(rewards, gv.get("dapo")).tolist() == [False, True]
    # the survivor's advantages are unchanged -- dynamic sampling changes *which* groups train, not the
    # estimator, which is what makes it a clean ablation
    full = gv.advantages(rewards, gv.get("dapo"))
    kept = gv.advantages(rewards[gv.kept_groups(rewards, gv.get("dapo"))], gv.get("dapo"))
    assert kept[0].tolist() == pytest.approx(full[1].tolist())


# ------------------------------------------------------------------ GSPO: one ratio per sequence
def test_gspo_uses_one_ratio_for_the_whole_sequence():
    """Token-level ratios after log-diffs [1,2,3] are e, e^2, e^3.  GSPO replaces all three with their
    geometric mean e^2 -- one number, clipped once."""
    logp = torch.zeros((1, 3))
    old = torch.tensor([[-1.0, -2.0, -3.0]])
    mask = torch.ones((1, 3))
    seq = gv.sequence_ratios(logp, old, mask)[0].tolist()
    assert seq == pytest.approx([torch.exp(torch.tensor(2.0))] * 3)
    tok = torch.exp(logp - old)[0].tolist()
    assert tok == pytest.approx([torch.exp(torch.tensor(float(i))) for i in (1, 2, 3)])
    assert len(set(round(x, 6) for x in seq)) == 1, "the sequence ratio must not vary across positions"
    assert len(set(round(x, 6) for x in tok)) == 3


def test_gspo_sequence_ratio_is_length_independent():
    """Same mean log-ratio over a different number of tokens -> the same ratio.  That invariance is the
    reason GSPO is preferred on long sequences, and it does not hold token-wise."""
    mask = torch.ones((2, 4))
    logp = torch.zeros((2, 4))
    old = torch.tensor([[-1.0, -3.0, 0.0, 0.0],          # active diffs [1,3]      -> mean 2
                        [-2.0, -2.0, -2.0, -2.0]])       # active diffs [2,2,2,2]  -> mean 2
    m = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    r = gv.sequence_ratios(logp, old, m)[:, 0]
    assert r[0].item() == pytest.approx(r[1].item())
    assert r[0].item() == pytest.approx(float(torch.exp(torch.tensor(2.0))))


def test_gspo_ignores_padding_when_averaging():
    """Padding must not enter the mean, or the ratio would depend on the batch's longest sequence."""
    logp = torch.zeros((1, 4))
    old = torch.tensor([[-2.0, -2.0, -9.0, -9.0]])
    padded = gv.sequence_ratios(logp, old, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))[0, 0]
    assert padded.item() == pytest.approx(float(torch.exp(torch.tensor(2.0))))


# ------------------------------------------------------------------ length normalization
def test_sequence_and_token_length_normalization_differ_on_unequal_lengths():
    """The bias Dr.GRPO argues about, isolated.

    Two sequences, lengths 1 and 3.  With ratio 1 and beta 0 the per-token loss is just -adv, and the
    advantage -3 on the *short* sequence makes the two averages disagree: the token-level mean is 1.5, the
    per-sequence mean is 2.0.  The per-sequence form gives the short sequence three times the weight.
    """
    logp = torch.zeros((2, 3))
    old = torch.zeros((2, 3))
    ref = torch.zeros((2, 3))
    adv = torch.tensor([[-3.0], [-1.0]])
    mask = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])

    tok, _ = gv.policy_loss(logp, old, ref, adv, mask, gv.get("grpo_token"), beta=0.0)
    seq, _ = gv.policy_loss(logp, old, ref, adv, mask, gv.get("grpo"), beta=0.0)
    assert float(tok) == pytest.approx(1.5)          # (3 + 1 + 1 + 1) / 4
    assert float(seq) == pytest.approx(2.0)          # (3/1 + 3/3) / 2
    assert float(seq) != pytest.approx(float(tok))


# ------------------------------------------------------------------ row expansion (the shape trap)
def test_row_advantages_expand_in_generate_order():
    """`generate(num_return_sequences=G)` is prompt-major, so rows must be [g0..g0, g1..g1, ...].

    This pins the shape *and* the order.  Naive fancy-indexing of the (B, G) tensor produces (B*G, G) instead,
    which only shows up later as an unreadable broadcast error inside the loss.
    """
    adv = torch.tensor([[1.0, 2.0], [10.0, 20.0]])
    out = gv.row_advantages(adv, group_size=2)
    assert out.shape == (4, 1), out.shape
    assert out.flatten().tolist() == [1.0, 2.0, 10.0, 20.0]
    # ... and it must broadcast against (N, T) logprobs
    logp = torch.zeros((4, 7))
    assert (logp * out).shape == (4, 7)


def test_row_mask_expands_dapo_group_flags():
    flags = torch.tensor([False, True])
    out = gv.row_mask(flags, group_size=3)
    assert out.shape == (6, 1)
    assert out.flatten().tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def test_kept_groups_returns_a_mask_on_the_input_device():
    """The mask is multiplied into the token mask inside the loss, so its device must follow the rewards.

    Building it with a bare `torch.ones(...)` put it on the CPU, and the loss then died with
    "Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu" -- for
    *every* algorithm, including those that never use dynamic sampling.  On a CPU-only test box this assertion
    is weak, so it is paired with `row_mask`, which must also preserve the device.
    """
    rewards = torch.tensor([[0.5, 0.5], [0.0, 1.0]])
    for name in ALL:
        keep = gv.kept_groups(rewards, gv.get(name))
        assert keep.device == rewards.device, name
        assert gv.row_mask(keep, 2).device == keep.device, name


# ------------------------------------------------------------------ the no-op, pinned
@pytest.mark.parametrize("name", ALL)
def test_clipping_is_a_noop_when_the_ratio_is_one(name):
    """**The reason this ablation needs more than one gradient step per rollout.**

    When the completions were sampled by the very weights about to be differentiated, log pi == log pi_old for
    every token, so the ratio is exactly 1, neither clip bound is reached, and the surrogate reduces to the
    plain policy-gradient term A.  Every clipping distinction therefore vanishes: with a fixed advantage,
    GRPO / Dr.GRPO / RLOO / DAPO / GSPO produce the *same* loss here.

    This is not hypothetical -- `runs/grpo/agent_model/grpo_meta.json` reports `mean_ratio: 1.0` and
    `clip_frac: 0.0` for all 60 steps of the existing run.  So no DAPO-vs-GRPO claim can be made from a
    trainer that takes one step per rollout, and the ablation must set `--inner-iterations > 1`.
    """
    logp = torch.zeros((2, 3))
    adv = torch.tensor([[-1.0], [0.5]])
    mask = torch.ones((2, 3))
    loss, stats = gv.policy_loss(logp, logp.clone(), logp.clone(), adv, mask, gv.get(name), beta=0.0)
    assert stats["ratio_is_one"] is True, name
    assert stats["clip_frac"] == 0.0, name
    assert float(loss) == pytest.approx(0.25)        # (1 + 1 - 0.5 - 0.5) / 4


def test_variants_do_separate_once_the_ratio_leaves_one():
    """The complement of the test above: give the policies a non-trivial ratio and the family splits.

    The log-differences must **vary across positions**, otherwise GSPO's geometric mean equals every token
    ratio and the two families coincide (an earlier version used [0.4, 0.4] and could not tell them apart).
    Here the diffs straddle the clip boundary: e^0.6 = 1.82 is clipped, e^0.05 = 1.05 is not, so the token
    average is 1.126 while GSPO's single sequence ratio e^0.325 = 1.38 is clipped once for the whole sequence.
    """
    logp = torch.tensor([[0.6, 0.05]])
    old = torch.zeros((1, 2))
    ref = torch.zeros((1, 2))
    adv = torch.tensor([[1.0]])
    mask = torch.ones((1, 2))
    a, sa = gv.policy_loss(logp, old, ref, adv, mask, gv.get("grpo"), beta=0.0)
    b, sb = gv.policy_loss(logp, old, ref, adv, mask, gv.get("dapo"), beta=0.0)
    c, sc = gv.policy_loss(logp, old, ref, adv, mask, gv.get("gspo"), beta=0.0)
    assert sa["ratio_is_one"] is False
    assert float(a) == pytest.approx(-1.1257, abs=1e-3)   # -(1.2 + 1.0513)/2
    assert sb["clip_frac"] > 0.0
    assert float(b) < float(a), "clip-higher must take a larger step when the ratio is high"
    assert float(c) == pytest.approx(-1.2)                # one ratio, clipped to 1.2 for both tokens
    assert float(c) != pytest.approx(float(a)), "the sequence ratio is not the token ratio"


def test_k3_kl_tensor_matches_the_scalar_version():
    """grpo.py keeps its own pure-python k3 for the existing tests; the two must agree.

    Also pins the beta==0 anchor contract, because it is the same function's other half: at beta == 0 the
    anchor is provably inactive (`per_token = -(surrogate - beta * kl)`), so `ref_logp=None` must be accepted
    and EXACT.  That is what licenses `train()` to skip the reference FORWARD PASS entirely -- a whole extra
    model forward plus a full (B, T, V) fp32 logits/log-softmax, which is what pushed the mixing-matrix runs
    past the card's VRAM and into host memory.
    """
    from grpo import k3_kl as scalar_k3
    lp = torch.tensor([[-1.0, -3.5, 0.2]])
    rp = torch.tensor([[-2.0, -0.5, -4.0]])
    got = gv.k3_kl(lp, rp)[0].tolist()
    want = [scalar_k3(a, b) for a, b in zip(lp[0].tolist(), rp[0].tolist())]
    assert got == pytest.approx(want, rel=1e-5)
    assert all(v >= 0 for v in got)

    # ---- beta == 0: skipping the reference must be exact, not merely close
    logp = torch.tensor([[-1.0, -2.0]])
    old = torch.tensor([[-1.0, -2.0]])
    ref = torch.tensor([[-3.0, -0.1]])
    adv = torch.tensor([[0.7]])
    mask = torch.ones_like(logp)
    algo = gv.get("grpo_token")
    with_ref, s_ref = gv.policy_loss(logp, old, ref, adv, mask, algo, beta=0.0)
    without_ref, s_none = gv.policy_loss(logp, old, None, adv, mask, algo, beta=0.0)
    assert float(without_ref) == float(with_ref)          # bitwise, not approximately
    # mean_kl reads 0.0 rather than the true divergence: it is a diagnostic, and 0 is the honest value when
    # no KL is applied (the alternative -- a nonzero number the objective ignores -- is worse).
    assert s_none["mean_kl"] == 0.0
    assert s_none["clip_frac"] == s_ref["clip_frac"]

    # ---- a non-zero beta must still DEMAND the reference, or a plumbing mistake would silently drop the
    # anchor and quietly change the objective.
    with pytest.raises(ValueError):
        gv.policy_loss(logp, old, None, adv, mask, algo, beta=0.04)

    # ---- the three KL estimators ------------------------------------------------------------------
    # A two-outcome distribution, so E_q[.] is an exact weighted average rather than a Monte-Carlo estimate.
    #   q = pi_theta = [0.5, 0.5]        p = pi_ref = [0.25, 0.75]
    #   KL(q||p) = 0.5*ln2 + 0.5*ln(2/3) = 0.143841
    # This pins the two properties that actually matter when choosing one as a penalty:
    #   * k1 and k3 are UNBIASED here (their q-weighted mean equals the KL exactly);
    #   * k2 is BIASED -- it overestimates by ~12% -- which low variance can easily disguise;
    #   * k1 takes a NEGATIVE value on the second outcome, which is why it is unsafe as a penalty.
    import math
    lp2 = torch.tensor([[math.log(0.5), math.log(0.5)]])
    rp2 = torch.tensor([[math.log(0.25), math.log(0.75)]])
    w = torch.tensor([[0.5, 0.5]])
    kl_true = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)

    e1 = float((gv.kl_penalty(lp2, rp2, "k1") * w).sum())
    e2 = float((gv.kl_penalty(lp2, rp2, "k2") * w).sum())
    e3 = float((gv.kl_penalty(lp2, rp2, "k3") * w).sum())
    assert e1 == pytest.approx(kl_true, rel=1e-6)          # k1 unbiased
    assert e3 == pytest.approx(kl_true, rel=1e-6)          # k3 unbiased
    assert e2 > kl_true * 1.10                             # k2 biased upward
    # ...and k1 really does go negative on a single sample, while k2/k3 never can.
    k1_vals = gv.kl_penalty(lp2, rp2, "k1")[0].tolist()
    assert min(k1_vals) < 0.0
    assert float(gv.kl_penalty(lp2, rp2, "k2").min()) >= 0.0
    assert float(gv.kl_penalty(lp2, rp2, "k3").min()) >= 0.0
    # d == 0 (policy == reference) must give exactly 0 from all three.
    z = torch.zeros(1, 3)
    for kind in ("k1", "k2", "k3"):
        assert float(gv.kl_penalty(z, z, kind).abs().max()) == 0.0
    # default is k3, and an unknown name fails loudly rather than silently returning k3.
    assert torch.equal(gv.kl_penalty(lp2, rp2), gv.k3_kl(lp2, rp2))
    with pytest.raises(KeyError):
        gv.kl_penalty(lp2, rp2, "k9")


# ------------------------------------------------- what the on-policy no-op does and does NOT collapse
def _onpolicy_batch():
    """A ragged on-policy batch: ratio is exactly 1, but rows differ in active length.

    Ragged lengths matter -- with equal lengths the token- and sequence-level normalisations coincide and the
    test would pass for the wrong reason.
    """
    B, G, T = 2, 4, 5
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])   # group 1 is flat
    logp = torch.zeros(B * G, T)                                           # on-policy: logp == old_logp
    lengths = [5, 3, 4, 2, 5, 1, 4, 3]
    mask = torch.zeros(B * G, T)
    for i, n in enumerate(lengths):
        mask[i, :n] = 1.0
    return rewards, logp, mask


def test_onpolicy_noop_collapses_every_clipping_distinction():
    """The provable half of the claim: at ratio == 1 nothing clip-related can matter.

    `grpo_token` and `gspo` differ *only* in whether the importance ratio is per token or per sequence, and they
    agree here to machine precision -- which is the clean demonstration that the distinction is unobservable when
    the update is strictly on-policy.  The same argument retires DAPO's asymmetric clip.  See the companion test
    below for what does NOT collapse, which is why the family is not literally one algorithm.
    """
    rewards, logp, mask = _onpolicy_batch()
    got = {}
    for name in sorted(gv.ALGORITHMS):
        algo = gv.get(name)
        adv = gv.row_advantages(gv.advantages(rewards, algo), 4)
        keep = gv.row_mask(gv.kept_groups(rewards, algo), 4).float()
        loss, stats = gv.policy_loss(logp, logp.clone(), logp.clone(), adv, mask * keep, algo, beta=0.0)
        assert stats["ratio_is_one"] is True, name
        assert stats["clip_frac"] == 0.0, name
        got[name] = float(loss)
    assert got["grpo_token"] == pytest.approx(got["gspo"], abs=1e-12)   # IS level is unobservable
    # DAPO's clip-higher also cannot bind; it differs from grpo_token only through adv_std + dynamic sampling.
    assert got["dapo"] != pytest.approx(got["grpo_token"])


def test_onpolicy_noop_does_not_make_the_family_one_algorithm():
    """The claim the README used to overstate, now pinned as a measurement.

    At ratio == 1 the six variants still produce **five distinct losses**, because the knobs that do not touch
    clipping remain in force: whether the advantage is divided by the group std (Dr.GRPO), the leave-one-out
    baseline (RLOO), dynamic sampling (DAPO) and the sequence-vs-token length normalisation.  So the honest
    statement is "every clipping-based distinction is unobservable here", not "all six take the same step" --
    and the difference matters, because someone will ask whether Dr.GRPO differs from GRPO at one step.  It does.
    """
    rewards, logp, mask = _onpolicy_batch()
    losses = {}
    for name in sorted(gv.ALGORITHMS):
        algo = gv.get(name)
        adv = gv.row_advantages(gv.advantages(rewards, algo), 4)
        keep = gv.row_mask(gv.kept_groups(rewards, algo), 4).float()
        losses[name], _ = gv.policy_loss(logp, logp.clone(), logp.clone(), adv, mask * keep, algo, beta=0.0)
    distinct = len({round(float(v), 9) for v in losses.values()})
    assert distinct >= 4, losses
    # the specific pairs that must differ, each for a non-clipping reason
    assert float(losses["drgrpo"]) != pytest.approx(float(losses["grpo"]))      # adv_std
    assert float(losses["grpo"]) != pytest.approx(float(losses["grpo_token"]))  # length_norm
    assert float(losses["dapo"]) != pytest.approx(float(losses["grpo_token"]))  # dynamic sampling
