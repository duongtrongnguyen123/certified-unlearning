"""Every method of the framework on the same deletion request (sklearn digits, 1500 training samples; runs in ~1 minute).
    python -m cuframe.demo [forget_fraction] [lam]"""
import sys, math, torch
from sklearn.datasets import load_digits
from cuframe import Problem, NoisyFineTune, ObjectivePerturbation, AssumptionFree, FreshNoise, compare, show, rho_for

frac = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
lam = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-2
d = load_digits(); g = torch.Generator().manual_seed(0); perm = torch.randperm(len(d.target), generator=g)
X = torch.tensor(d.data, dtype=torch.float64)[perm] / 16.0; y = torch.tensor(d.target)[perm]
prob = Problem(X[:1500], y[:1500], lam, X[1500:], y[1500:])
k = max(1, int(round(frac * prob.n))); forget = list(range(prob.n - k, prob.n))
print(f"n={prob.n} p={prob.p} lam={lam} forget k={k} ({100 * frac:.1f}%)  rho(eps=1)={rho_for(1.0):.4f}  contraction c={prob.c:.4f}\n")
sig = 0.3 * lam * prob.n * 8.0 / math.sqrt(prob.p)          # objective-perturbation level s_OP ~ 0.3 for |w| ~ 8
methods = [
    FreshNoise(0.1 * 8.0 / math.sqrt(prob.p), "newton"),             # RECOMMENDED: proved for any optimiser (Theorem 10)
    AssumptionFree(post_steps=0),                                   # paper: certificate valid for any training algorithm
    AssumptionFree(post_steps=100),                                 # ... plus its fine-tuning budget
    NoisyFineTune(0.3, "worst"),                                    # paper's mechanism with strong-convexity contraction (Findings 23)
    NoisyFineTune(0.3, "gradient"),                                 # + data-dependent bound (Finding 24)
    NoisyFineTune(0.3, "curvature"),                                # + Theorem 8 (Finding 30)
    NoisyFineTune(0.3, "curvature", batch=64),                      # + minibatches (Theorem 7)
    ObjectivePerturbation(sig, "gd", safety=1.0),                   # Guo-style certificate, restricted to GD, published rule
    ObjectivePerturbation(sig, "lbfgs"),                            # + any optimiser, + sqrt2 safety (Findings 31, 34)
    ObjectivePerturbation(sig, "newton"),
    ObjectivePerturbation(sig, "newton", fixed_reg=True),           # + fixed regulariser (Proposition 4)
    ObjectivePerturbation(sig, "newton", fixed_reg=True, accountant="zcdp"),   # + the same zCDP accountant as the first family
]
show(compare(prob, forget, methods))
