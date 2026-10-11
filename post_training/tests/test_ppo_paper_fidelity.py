"""Fidelity tests for the PPO objective against the ORIGINAL paper.

Schulman, Wolski, Dhariwal, Radford, Klimov (2017), "Proximal Policy Optimization Algorithms",
arXiv:1707.06347.

The paper defines, with r_t(theta) = pi_theta(a_t|s_t) / pi_theta_old(a_t|s_t):

    eq (7)   L^CLIP(theta) = E[ min( r*A,  clip(r, 1-eps, 1+eps) * A ) ]
    eq (9)   L^CLIP+VF+S  = E[ L^CLIP  -  c1 * L^VF  +  c2 * S[pi](s) ]
             where L^VF = ( V_theta(s) - V^targ )^2
    Algorithm 1  "Optimize surrogate L wrt theta, with K epochs and minibatch size M <= NT"

Two things are worth pinning precisely, because both are easy to get subtly wrong and neither shows up
as a crash:

  * the min() has an ASYMMETRY.  For A > 0 and r above 1+eps the surrogate saturates at (1+eps)*A --
    the update is stopped from being rewarded for going further.  For A < 0 min() instead selects the
    UNCLIPPED r*A, so the same ratio does NOT saturate.  That is not a bug; it is what "pessimistic"
    bounding means (never over-estimate the improvement).
  * eq (9) is an objective to MAXIMISE (Algorithm 1 takes gradient ASCENT on L).  A training loop that
    minimises a loss must therefore use  -L^CLIP + c1*L^VF - c2*S.  Getting that sign wrong makes the
    policy move AWAY from good actions while every log line still looks plausible.

Also recorded here: this project's trainer adds a KL-to-reference penalty, which eq (9) does NOT
contain (the paper's third term is an entropy bonus).  That is a deliberate RLHF-style addition, not
part of PPO, and the tests below keep the two separated so the distinction cannot quietly disappear.
"""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # post_training/ -- where the modules under test live
sys.path.insert(0, ROOT)

import grpo_variants as gv                           # noqa: E402  (post_training/grpo_variants.py)


def _clip_surrogate(ratio, adv, eps=0.2):
    """eq (7) written out literally from the paper, to compare against the library version."""
    return torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv)


@pytest.mark.parametrize("ratio,adv", [
    (1.0, 1.0),
    (1.0, -1.0),
    (1.5, 1.0),      # r above 1+eps with A>0  -> saturates
    (1.5, -1.0),     # r above 1+eps with A<0  -> does NOT saturate
    (0.5, 1.0),      # r below 1-eps with A>0  -> does NOT saturate
    (0.5, -1.0),     # r below 1-eps with A<0  -> saturates at the lower bound
    (20.0, 1.0),
    (0.01, -1.0),
])
def test_clipped_surrogate_matches_equation_7(ratio, adv):
    """The library surrogate must equal eq (7) elementwise, including the min()'s asymmetry."""
    logp = torch.tensor([[float(torch.log(torch.tensor(ratio)))]])
    old = torch.zeros_like(logp)                      # logp - old = log(ratio)  =>  exp(...) = ratio
    adv_t = torch.tensor([[adv]])
    mask = torch.ones_like(logp)
    algo = gv.get("grpo_token")
    surrogate, r, _unclipped, _clipped = gv.token_surrogate(logp, old, adv_t, mask, algo, clamp=20.0)
    assert float(r) == pytest.approx(ratio, rel=1e-5)
    assert float(surrogate) == pytest.approx(float(_clip_surrogate(torch.tensor(ratio), torch.tensor(adv))),
                                             rel=1e-5)


def test_the_min_is_asymmetric_exactly_as_the_paper_requires():
    """Spelled out separately because this is the single easiest thing to 'fix' incorrectly."""
    eps = 0.2
    # A > 0, ratio above the upper bound -> reward stops at (1+eps)*A
    assert float(_clip_surrogate(torch.tensor(1.5), torch.tensor(1.0), eps)) == pytest.approx(1.2)
    # A < 0, same ratio -> the UNCLIPPED value wins, so it is 1.5*(-1) = -1.5, NOT -1.2
    assert float(_clip_surrogate(torch.tensor(1.5), torch.tensor(-1.0), eps)) == pytest.approx(-1.5)
    # A < 0, ratio below the lower bound -> now the clipped value wins
    assert float(_clip_surrogate(torch.tensor(0.5), torch.tensor(-1.0), eps)) == pytest.approx(-0.8)
    # A > 0, ratio below the lower bound -> unclipped wins
    assert float(_clip_surrogate(torch.tensor(0.5), torch.tensor(1.0), eps)) == pytest.approx(0.5)


def test_objective_sign_convention_makes_descent_equal_ascent_on_eq_9():
    """`policy_loss` returns something to MINIMISE; eq (9) is to MAXIMISE.

    With ratio == 1 the clipped surrogate is exactly A and the KL is 0, so the policy term must be -A.
    If a sign were flipped, descent would push probability DOWN for positive advantage -- and every log
    line (loss finite, ratio 1.0) would still look healthy.
    """
    logp = torch.zeros(1, 3)
    old = logp.clone()
    ref = logp.clone()
    mask = torch.ones_like(logp)
    algo = gv.get("grpo_token")
    for adv in (0.7, -0.7):
        adv_t = torch.full((1, 1), adv)
        loss, st = gv.policy_loss(logp, old, ref, adv_t, mask, algo, beta=0.0)
        # loss = mean(-surrogate) = -adv
        assert float(loss) == pytest.approx(-adv, abs=1e-6)
        assert st["mean_ratio"] == pytest.approx(1.0)


def test_kl_term_is_an_addition_the_paper_does_not_have():
    """eq (9)'s third term is an ENTROPY bonus c2*S[pi]; this project adds a KL penalty instead.

    Pinned so the distinction stays visible: with beta=0 the objective is exactly PPO-Clip + value, and
    a nonzero beta changes it.  That matters when claiming "this reproduces PPO".
    """
    logp = torch.zeros(1, 3)
    old = logp.clone()
    ref = torch.full_like(logp, -1.0)                 # policy != reference, so KL > 0
    mask = torch.ones_like(logp)
    algo = gv.get("grpo_token")
    adv_t = torch.zeros(1, 1)                         # advantage 0 -> only the anchor is left
    no_kl, _ = gv.policy_loss(logp, old, ref, adv_t, mask, algo, beta=0.0)
    with_kl, st = gv.policy_loss(logp, old, ref, adv_t, mask, algo, beta=0.5)
    assert float(no_kl) == pytest.approx(0.0, abs=1e-9)         # pure PPO term, zero here
    assert float(with_kl) > 0.0                                 # the RLHF addition moves the loss
    assert st["mean_kl"] > 0.0
    # k3 is non-negative per token, so the penalty can never reward drifting away
    assert float(gv.kl_penalty(logp, ref, "k3").min()) >= 0.0
