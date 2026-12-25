"""Cost vs privacy target eps for the two families (cuframe, sklearn digits n=1500, 10% and 1% deleted, lam=1e-2, delta=1e-5).
Prediction: noisy fine-tune K = ln(1 + Delta^2/(2 s^2 rho(eps))) / (2 ln(1/c)) grows like ln(1/rho) ~ 2 ln(1/eps) / (2 ln(1/c));
objective perturbation + Newton: threshold proportional to eps, quadratic convergence -> nearly flat."""

import math, torch, statistics as st
from sklearn.datasets import load_digits
from cuframe import Problem, NoisyFineTune, ObjectivePerturbation, compare, rho_for

d = load_digits()
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(d.target), generator=g)
X = torch.tensor(d.data, dtype=torch.float64)[perm] / 16.0
y = torch.tensor(d.target)[perm]
lam = 1e-2
prob = Problem(X[:1500], y[:1500], lam, X[1500:], y[1500:])
sig = 0.3 * lam * prob.n * 8.0 / math.sqrt(prob.p)
ms = [
    NoisyFineTune(0.3, "curvature"),
    ObjectivePerturbation(sig, "gd", fixed_reg=True, accountant="zcdp"),
    ObjectivePerturbation(sig, "lbfgs", fixed_reg=True, accountant="zcdp"),
    ObjectivePerturbation(sig, "newton", fixed_reg=True, accountant="zcdp"),
]
print(
    f"n={prob.n} lam={lam} c={prob.c:.4f}; passes unlearn / retrain (mean of 3 seeds); accuracy of the unlearned model"
)
for k in (15, 150):
    forget = list(range(prob.n - k, prob.n))
    print(f"\nk={k}")
    print(f"{'eps':>5s} {'rho':>8s} | " + " | ".join(f"{m.name[:44]:44s}" for m in ms))
    for eps in (0.1, 0.3, 1.0, 3.0, 10.0):
        cells = []
        for i in range(len(ms)):
            rows = [compare(prob, forget, [ms[i]], eps=eps, seed=s)[0] for s in range(3)]
            cells.append(
                f"{st.mean(r['passes'] for r in rows):7.1f} / {st.mean(r['retrain_passes'] for r in rows):6.1f}  acc {st.mean(r['acc'] for r in rows):.3f}   eps {st.mean(r['eps'] for r in rows):5.2f}"
            )
        print(f"{eps:5.1f} {rho_for(eps):8.5f} | " + " | ".join(f"{c:44s}" for c in cells))
