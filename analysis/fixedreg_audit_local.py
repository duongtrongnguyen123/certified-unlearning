"""Local audit (sklearn digits, n=1500, p=650) of the residual's dependence on the perturbation b, with no removal:
rescaled regulariser (lam*n_R after deletion) vs fixed regulariser (stays lam*n; Proposition 4).
u(b) = sum-form retain gradient at w_D(b).  Split into mean ubar and random part; Finding 34 predicts random = (k/n) sigma sqrt(p)
for the rescaled version; Proposition 4 predicts a low-rank, much smaller random part for the fixed version.
Also the full first-order Jacobian A = du/db estimated by regression of u on b (R draws >= p needed: use R = 2000).
"""

import math, sys, torch
from sklearn.datasets import load_digits
from cuframe import Problem

torch.set_num_threads(4)
d = load_digits()
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(d.target), generator=g)
X = torch.tensor(d.data, dtype=torch.float64)[perm] / 16.0
y = torch.tensor(d.target)[perm]
R = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
for lam in (1e-2, 1e-3):
    prob = Problem(X[:1500], y[:1500], lam)
    n, p = prob.n, prob.p
    allk = torch.ones(n, dtype=torch.bool)
    for k in (15, 150):
        keep = prob.keep_mask(list(range(n - k, n)))
        n2 = n - k
        for sigma in (1.0,):
            gen = torch.Generator().manual_seed(1)
            W = prob.solve(allk, tol=1e-11)
            U = {False: [], True: []}
            B = []
            for r in range(R):
                b = sigma * torch.randn(prob.d, prob.C, dtype=torch.float64, generator=gen)
                W = prob.solve(allk, W0=W, b=b, tol=1e-11)
                B.append(b.flatten())
                for fixed in (False, True):
                    U[fixed].append((prob.grad(W, keep, b, lam * n / n2 if fixed else None) * n2).flatten())
            Bm = torch.stack(B)
            for fixed in (False, True):
                Um = torch.stack(U[fixed])
                ubar = Um.mean(0)
                rnd = (Um - ubar).pow(2).sum(1).mean().sqrt().item()
                A = torch.linalg.lstsq(Bm, Um - ubar).solution.T  # u - ubar ~ A b
                sv = torch.linalg.svdvals(A)
                fro = A.norm().item()
                As = (A + A.T) / 2
                mu_naive = math.sqrt(Um.pow(2).sum(1).mean().item()) / sigma
                mu_corr = math.sqrt(ubar.pow(2).sum().item() / sigma**2 + 2 * As.pow(2).sum().item())
                print(
                    f"lam={lam:g} k={k:3d} {'fixed   ' if fixed else 'rescaled'} |ubar| {ubar.norm():7.3f} random part {rnd:6.3f} "
                    f"(pred rescaled {(k / n) * sigma * math.sqrt(p):6.3f}) | A: fro {fro:.4f} top sv {sv[0]:.4f} eff. rank(sv>0.1*top) {int((sv > 0.1 * sv[0]).sum()):3d} "
                    f"(bound k(C-1)={k * (prob.C - 1)}) | mu naive {mu_naive:.3f} corrected {mu_corr:.3f} (x{mu_corr / mu_naive:.2f}) eps0 {4.88 * mu_naive:.1f}"
                )
