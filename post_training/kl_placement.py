"""Where the KL term is placed decides whether it constrains anything at all.

Two placements, two different gradients:

  KL-in-LOSS   loss = -surrogate + beta * f(logp)      -> backprop differentiates f
               grad = E_y[ d f / d theta ]             (the integrand's derivative)

  KL-in-REWARD reward = r - beta * f(logp).detach()    -> f is a COEFFICIENT, the gradient only touches logp
               grad = E_y[ (-beta f) * d logp / d theta ]   (the score-function form)

The claim under test is that with f = k1 these differ qualitatively: the loss placement has expected gradient
EXACTLY ZERO, because k1's derivative w.r.t. logp is the constant 1, so

    E_y[ d k1 / d theta ] = E_y[ d logp / d theta ] = sum_y pi(y) grad log pi(y) = grad 1 = 0

That makes beta vacuous -- the policy is effectively running with no KL constraint, so free drift under the
reward shows up as an exploding KL.  With f = k2 or k3 the derivative is not constant, the expectation is not
zero, and the constraint is real.

The reward placement is the score-function estimator and is unbiased for -beta * grad KL for ANY f that
estimates KL in value -- which is why the same k1 estimator works there and fails in the loss.

Brute force over a 2-outcome softmax, weighting each outcome by pi_theta(y).
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# `grpo_variants.py` is a sibling file.  Run this as a script and Python puts the script's own directory at
# the front of sys.path, so the import below needs no path surgery (it used to reach into `agent_train/`).
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from grpo_variants import kl_penalty  # noqa: E402


def placements(kind, z, ref, beta=1.0):
    """Return (loss_grad, reward_grad, true_grad_KL) for a 2-outcome softmax, expected over pi_theta."""
    z = z.clone().detach().requires_grad_(True)
    ls = torch.logsumexp(z, dim=0)
    pi = torch.softmax(z, dim=0)
    loss_grad = torch.zeros_like(z)
    reward_grad = torch.zeros_like(z)
    for y in range(len(z)):
        logp_y = z[y] - ls
        f = kl_penalty(logp_y.reshape(1), torch.tensor([ref[y]], dtype=torch.float64), kind).sum()
        # placement 1: f is differentiated
        (g1,) = torch.autograd.grad(f, z, retain_graph=True)
        # placement 2: f is a detached coefficient, only logp is differentiated
        (g2,) = torch.autograd.grad((f.detach() * logp_y), z, retain_graph=True)
        loss_grad = loss_grad + float(pi[y].detach()) * g1.detach()
        reward_grad = reward_grad + float(pi[y].detach()) * (-beta * g2).detach()
    # reference: analytic gradient of KL(pi || ref) by autograd on the closed form
    z2 = z.clone().detach().requires_grad_(True)
    logpi = torch.log_softmax(z2, dim=0)
    kl_true = (torch.softmax(z2, dim=0) * (logpi - ref)).sum()
    (gt,) = torch.autograd.grad(kl_true, z2)
    return loss_grad.tolist(), reward_grad.tolist(), gt.detach().tolist()


def main():
    z = torch.tensor([0.7, -0.4], dtype=torch.float64)
    ref = torch.tensor([-1.1, -0.9], dtype=torch.float64)      # a fixed reference distribution
    print("pi_theta =", [round(v, 4) for v in torch.softmax(z, dim=0).tolist()])
    print("ref logp =", ref.tolist())
    print()
    print("%-4s %-34s %-34s %s" % ("f", "KL-in-LOSS  E[df/dtheta]", "KL-in-REWARD  E[-beta f dlogp]", "true -grad KL"))
    print("-" * 116)
    for kind in ("k1", "k2", "k3"):
        gl, gr, gt = placements(kind, z, ref)
        fmt = lambda v: "[%+.5f, %+.5f]" % (v[0], v[1])
        print("%-4s %-34s %-34s %s" % (kind, fmt(gl), fmt(gr), fmt([-x for x in gt])))
    print("-" * 116)
    print("Reading it:")
    print("  * k1 row, LOSS column is [0, 0]: the expected gradient is exactly zero, so beta multiplies")
    print("    nothing.  The policy is effectively UNCONSTRAINED and drifts under the reward alone.")
    print("  * k1 row, REWARD column matches 'true -grad KL': the same estimator, placed in the reward,")
    print("    produces the correct constraint.  The estimator was never the problem -- the placement is.")
    print("  * k2/k3 in the LOSS are non-zero, which is why they do constrain; they are still only")
    print("    SURROGATE descent directions (df/dlogp), not the exact -grad KL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
