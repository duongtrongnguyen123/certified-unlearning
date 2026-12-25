"""(1) Referee checks: two-sided delta at eps=1 for N(0,(1-a)^2 I_r) vs N(0,I_r) with |A|_F = 0.175, and for a noise scale that differs by a fraction.
(2) Replacement certificate (PROOFS Theorem 10): run ANY optimiser on the unperturbed retain objective until |grad| <= tol, add N(0,s^2 I), s a public constant.
|w - w*| <= tol/lam, so tol = lam*s*mu(eps,delta) gives (eps,delta) by the exact Gaussian mechanism. Digits: passes and accuracy.
"""

import math, sys, torch, statistics as st
from scipy.stats import chi2, norm
from scipy.optimize import brentq


def two_sided(
    c, p, eps=1.0
):  # hockey-stick divergences between N(0,c^2 I_p) and N(0,I_p), exact via chi-square tails
    r = []
    for s1, s2 in ((c, 1.0), (1.0, c)):
        t = (eps + p * math.log(s1 / s2)) / (0.5 * (1 / s2**2 - 1 / s1**2))
        f = chi2.sf if s1 > s2 else chi2.cdf
        r.append(f(t / s1**2, p) - math.exp(eps) * f(t / s2**2, p) if t > 0 or s1 > s2 else 0.0)
    return max(r)


for r in (1, 10, 100, 1000):
    print("rank %4d: delta(eps=1) = %.1e" % (r, two_sided(1 - 0.175 / math.sqrt(r), r)))
for q in (0.002, 0.005, 0.01):
    print("noise scale differs by %.1f%%, p=7850: delta(eps=1) = %.1e" % (100 * q, two_sided(1 + q, 7850)))
mu_of = lambda e, d=1e-5: brentq(
    lambda m: norm.cdf(-e / m + m / 2) - math.exp(e) * norm.cdf(-e / m - m / 2) - d, 1e-3, 10
)
print("mu(1,1e-5) = %.4f" % mu_of(1.0))
from sklearn.datasets import load_digits
from cuframe import Problem

d = load_digits()
g = torch.Generator().manual_seed(0)
q = torch.randperm(len(d.target), generator=g)
X = torch.tensor(d.data, dtype=torch.float64)[q] / 16.0
y = torch.tensor(d.target)[q]
for lam, W0 in ((1e-2, 8.0), (1e-3, 25.0)):
    P = Problem(X[:1500], y[:1500], lam, X[1500:], y[1500:])
    al = torch.ones(1500, dtype=torch.bool)
    wD = P.solve(al, tol=1e-11)
    for k in (15, 150):
        keep = P.keep_mask(list(range(1500 - k, 1500)))
        ws = P.solve(keep, tol=1e-12)
        for rel in (0.3, 0.1, 0.03):
            s = rel * W0 / math.sqrt(P.p)
            tol = lam * s * mu_of(1.0)
            out = []
            for o in ("newton", "lbfgs", "gd"):
                r = []
                for w0 in (wD, None):
                    a = P.passes
                    W = P.solve(keep, W0=w0, tol=tol, optimizer=o)
                    r.append(P.passes - a)
                    e = (W - ws).norm().item()
                    assert e <= tol / lam * (1 + 1e-9)
                out.append("%s %d/%d" % (o, *r))
            ac = st.mean(
                P.acc(W + s * torch.randn(W.shape, dtype=torch.float64, generator=g)) for _ in range(20)
            )
            print(
                f"lam={lam:g} k={k:3d} noise level {rel:4.2f} |",
                "  ".join(out),
                "| acc with noise %.3f, exact retrain %.3f" % (ac, P.acc(ws)),
            )
