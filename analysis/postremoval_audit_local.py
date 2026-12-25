"""Local audit (digits, n=1500, p=650): structure of the residual AFTER a removal to the eps=1 threshold (published rule),
for GD / L-BFGS / Newton, rescaled vs fixed regulariser. u = sum-form retain gradient at the released W; A = du/db by regression.
Proposition 3: true mu^2 ~ |ubar|^2/sigma^2 + 2 |A_s|_F^2  vs naive  E|u|^2/sigma^2 = |ubar|^2/sigma^2 + |A|_F^2.
"""

import math, sys, torch
from sklearn.datasets import load_digits
from cuframe import Problem, gauss_c

torch.set_num_threads(4)
d = load_digits()
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(d.target), generator=g)
X = torch.tensor(d.data, dtype=torch.float64)[perm] / 16.0
y = torch.tensor(d.target)[perm]
R = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
cd = gauss_c()
for lam, sigma in ((1e-2, 1.0), (1e-3, 1.0)):
    prob = Problem(X[:1500], y[:1500], lam)
    n, p = prob.n, prob.p
    allk = torch.ones(n, dtype=torch.bool)
    for k in (15, 150):
        keep = prob.keep_mask(list(range(n - k, n)))
        n2 = n - k
        for opt in ("gd", "lbfgs", "newton"):
            for fixed in (False, True):
                lam_eff = lam * n / n2 if fixed else None
                tol = sigma * 1.0 / (cd * n2)
                gen = torch.Generator().manual_seed(1)
                W = prob.solve(allk, tol=1e-11)
                U, B, P = [], [], []
                for r in range(R):
                    b = sigma * torch.randn(prob.d, prob.C, dtype=torch.float64, generator=gen)
                    W = prob.solve(allk, W0=W, b=b, tol=1e-11)
                    p0 = prob.passes
                    Wu = prob.solve(keep, W0=W, b=b, lam_eff=lam_eff, tol=tol, optimizer=opt)
                    P.append(prob.passes - p0)
                    U.append((prob.grad(Wu, keep, b, lam_eff) * n2).flatten())
                    B.append(b.flatten())
                Um, Bm = torch.stack(U), torch.stack(B)
                ubar = Um.mean(0)
                A = torch.linalg.lstsq(Bm, Um - ubar).solution.T
                As = (A + A.T) / 2
                resid = (
                    (Um - ubar - Bm @ A.T).pow(2).sum(1).mean().sqrt().item()
                )  # part of u not explained by an affine map
                naive = math.sqrt(Um.pow(2).sum(1).mean().item()) / sigma
                corr = math.sqrt(ubar.pow(2).sum().item() / sigma**2 + 2 * As.pow(2).sum().item())
                print(
                    f"lam={lam:g} k={k:3d} {opt:6s} {'fixed   ' if fixed else 'rescaled'} passes {sum(P) / len(P):5.1f} | |u| mean {Um.norm(dim=1).mean():.3f} (thr {tol * n2:.3f}) "
                    f"|ubar| {ubar.norm():.3f} |A|_F {A.norm():.3f} |A_s|_F {As.norm():.3f} unexplained {resid:.3f} | eps naive {cd * naive:.2f} corrected {cd * corr:.2f} (x{corr / naive:.2f})"
                )
