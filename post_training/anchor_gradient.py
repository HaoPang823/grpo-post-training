"""Does the KL anchor actually PULL the policy back toward the reference? Measure it.

The claim "k1 is unsafe as a penalty" was, until now, an argument: k1 = logp - ref_logp, so its derivative
w.r.t. logp is the constant 1, while k2's is -d and k3's is 1 - e^d.  This script turns that into a
measurement by differentiating the REAL `kl_penalty()` from grpo_variants against the logit of a sampled
token, and asking the only question that matters:

    when the policy sits BELOW the reference (d > 0), does one gradient-descent step on the anchor term
    raise or lower that token's probability?

Setup: two outcomes, logits z, the sampled outcome is index 0.  logp = z0 - logsumexp(z); d = ref - logp.
The anchor enters the MINIMISED loss as `+ beta * kl`, so the descent step is dz0 = -lr * beta * dkl/dz0.
Since dlogp/dz0 = 1 - pi0 > 0, the resulting change in d is

    dd = -(1 - pi0) * dz0 = (1 - pi0) * lr * beta * dkl/dz0

so at d > 0 a restoring anchor needs `dkl/dz0 < 0`.  Sign checked per estimator below.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# `grpo_variants.py` is a sibling file.  Run this as a script and Python puts the script's own directory at
# the front of sys.path, so the import below needs no path surgery (it used to reach into `agent_train/`).
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from grpo_variants import kl_penalty  # noqa: E402


def probe(kind, ref_logp, z0, z1=0.0):
    """Return (d, logp, dkl/dlogp, dkl/dz0, pi0) with dkl/dz0 from autograd."""
    z = torch.tensor([z0, z1], dtype=torch.float64, requires_grad=True)
    logp = z[0] - torch.logsumexp(z, dim=0)
    kl = kl_penalty(logp.reshape(1), torch.tensor([ref_logp], dtype=torch.float64), kind)
    (g,) = torch.autograd.grad(kl.sum(), z)
    d = ref_logp - logp.detach().item()
    pi0 = float(torch.softmax(z.detach(), dim=0)[0])
    return d, float(logp.detach()), g[0].item() / (1.0 - pi0), g[0].item(), pi0


def main():
    ref = -3.0
    # ---------------------------------------------------------------- the shape, before any gradients
    # A penalty must be MINIMISED at the reference (d = 0) -- that is what makes it pull back.  Whether that
    # holds is a property of the FUNCTION, not of the estimator's expectation, and it is visible in one table.
    print("The shape of each penalty as a function of the divergence d = ref_logp - logp")
    print("  %6s %10s %10s %10s" % ("d", "k1 = -d", "k2 = d^2/2", "k3 = e^d-d-1"))
    import math
    for d in (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0):
        print("  %+6.1f %10.3f %10.3f %10.3f" % (d, -d, 0.5 * d * d, math.exp(d) - d - 1))
    print()
    print("  k1 is a STRAIGHT LINE through the origin: it decreases without bound as d grows, so it has no")
    print("  minimum at the reference.  k2 and k3 are >= 0 with a unique minimum at d = 0 -- they are bowls.")
    print("  Gradient descent on a straight line runs downhill forever; on a bowl it stops at the bottom.")
    print()

    print("reference logp = %.2f ; sampled token = index 0 ; lr*beta = 1 in the step column" % ref)
    print()
    for kind in ("k1", "k2", "k3"):
        print("=== %s ===" % kind)
        print("  %8s %8s %10s %10s   %s" % ("d", "logp", "dkl/dlogp", "step on d", "verdict at this d"))
        for z0 in (-6.0, -4.5, -3.0, -2.0, -1.0, 0.0):
            d, logp, dkdl, dkdz, pi0 = probe(kind, ref, z0)
            dd = (1.0 - pi0) * dkdz                      # change in d per unit lr*beta
            if abs(d) < 1e-6:
                verdict = "at the reference"
            elif dd * d < 0:
                verdict = "RESTORING (|d| shrinks)"
            else:
                verdict = "ANTI-restoring (|d| grows)"
            print("  %+8.2f %8.3f %10.3f %+10.3f   %s" % (d, logp, dkdl, dd, verdict))
        print()

    print("Interpretation:")
    print("  d > 0 means the policy is BELOW the reference on this token, so the anchor must RAISE logp.")
    print("  k1's step on d has the SAME sign as d  -> it pushes further away, i.e. it is not a spring.")
    print("  k2's is proportional to -d (linear spring); k3's grows like e^d (exponential spring).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
