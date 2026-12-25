"""Random search for a counterexample to Lemma 3: u^T A(z+eta) u >= exp(-sqrt2 |eta|) u^T A(z) u, A = diag(p) - p p^T.
Also reports how tight the constant is (largest observed  log(psi0/psi1)/|eta|, which the lemma says is <= sqrt 2).
"""

import numpy as np

rng = np.random.default_rng(0)
worst = 0.0
viol = 0
n = 0


def var(z, u):  # u^T A(z) u = Var_p(u), computed without cancellation
    p = np.exp(z - z.max())
    p /= p.sum()
    return float(p @ (u - p @ u) ** 2)


for C in (2, 3, 5, 10, 100):
    for _ in range(40000):
        z = rng.normal(size=C) * rng.choice([0.3, 1, 3, 10])
        eta = rng.normal(size=C) * rng.choice([0.01, 0.1, 1, 3])
        u = rng.normal(size=C)
        if rng.random() < 0.3:  # adversarial-ish: two-point directions, where max-min = sqrt2 |eta|
            eta = np.zeros(C)
            i, j = rng.choice(C, 2, replace=False)
            a = rng.choice([0.1, 1, 3])
            eta[i], eta[j] = a, -a
            u = np.zeros(C)
            u[i], u[j] = 1, rng.normal()
        p0, p1 = var(z, u), var(z + eta, u)
        if p0 < 1e-280 or p1 < 1e-280:
            continue
        n += 1
        ratio = np.log(p0 / p1) / np.linalg.norm(eta)
        worst = max(worst, ratio)
        if p1 < np.exp(-np.sqrt(2) * np.linalg.norm(eta)) * p0 * (1 - 1e-9):
            viol += 1
print(
    f"tested {n} cases, violations {viol}, largest log-ratio per unit |eta| = {worst:.4f} (lemma: <= {np.sqrt(2):.4f})"
)
