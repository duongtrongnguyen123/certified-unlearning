"""Exact check of Theorem 1 / Proposition 1 in one dimension.
Noisy GD X_{t+1} = T(X_t) + sigma*xi on f(w) = mean_i log(1+exp(-y_i w)) + lam/2 w^2 (x_i = 1, labels +-1; 1/4-smooth data term).
The law of X_K is propagated on a grid (transition kernel matrix), so D_alpha(U_K(w) || U_K(w')) is computed to quadrature
accuracy and compared with  alpha c^{2K} Delta^2 (1-c^2) / (2 sigma^2 (1-c^{2K})).  Also the pure quadratic lam/2 w^2 run with the class step size 2/(L+lam) (Prop. 1: equality).
"""

import numpy as np


def run(frac_pos, lam, sigma, w0, w1, Ks, quad=False, lo=-6, hi=6, m=6001):
    L = 0.25 + lam
    gam = 2 / (L + lam)
    c = (L - lam) / (L + lam)
    g = (
        (lambda w: lam * w)
        if quad
        else (lambda w: -frac_pos / (1 + np.exp(w)) + (1 - frac_pos) / (1 + np.exp(-w)) + lam * w)
    )
    x = np.linspace(lo, hi, m)
    dx = x[1] - x[0]
    Tx = x - gam * g(x)
    Kmat = (
        np.exp(-((x[:, None] - Tx[None, :]) ** 2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi)) * dx
    )  # p_{t+1} = Kmat @ p_t

    def first(w):  # law of X_1 from a point mass at w
        return np.exp(-((x - (w - gam * g(w))) ** 2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

    p, q = first(w0), first(w1)
    out = []
    D = abs(w0 - w1)
    for t in range(1, max(Ks) + 1):
        if t in Ks:
            row = [t]
            for a in (1.0001, 2, 8, 32):
                with np.errstate(divide="ignore", invalid="ignore"):
                    lr_ = np.where((p > 1e-300) & (q > 1e-300), a * np.log(p) - (a - 1) * np.log(q), -np.inf)
                d = (np.log(np.sum(np.exp(lr_ - lr_.max())) * dx) + lr_.max()) / (a - 1)
                b = a * c ** (2 * t) * D**2 * (1 - c**2) / (2 * sigma**2 * (1 - c ** (2 * t)))
                row.append((d, b))
            out.append(row)
        p, q = Kmat @ p, Kmat @ q
    return c, out


for name, kw in [
    (
        "quadratic lam=0.05 (Prop. 1: equality expected)",
        dict(frac_pos=0.5, lam=0.05, sigma=0.3, w0=1.0, w1=0.0, Ks=[1, 2, 5, 10, 20, 40], quad=True),
    ),
    (
        "logistic 70/30 labels, lam=0.05",
        dict(frac_pos=0.7, lam=0.05, sigma=0.3, w0=1.5, w1=0.5, Ks=[1, 2, 5, 10, 20, 40]),
    ),
    (
        "logistic 70/30, lam=0.05, start pair on the flat side",
        dict(frac_pos=0.7, lam=0.05, sigma=0.3, w0=4.0, w1=3.0, Ks=[1, 2, 5, 10, 20, 40]),
    ),
    (
        "logistic 95/5 labels, lam=0.01",
        dict(
            frac_pos=0.95,
            lam=0.01,
            sigma=0.3,
            w0=3.0,
            w1=2.0,
            Ks=[1, 5, 20, 50, 100, 200],
            lo=-8,
            hi=10,
            m=9001,
        ),
    ),
]:
    c, out = run(**kw)
    print(f"\n{name}  c={c:.4f}   (exact D_alpha / bound, ratio)")
    print("   K  " + "".join(f"  alpha={a:<6}            " for a in ("->1", 2, 8, 32)))
    for row in out:
        print(
            f"{row[0]:4d}  "
            + "".join(
                (f"  {d:9.3e}/{b:9.3e} {d/b:5.3f}" if d > 1e-6 else f"  {'<1e-6':>9}/{b:9.3e}   -  ")
                for d, b in row[1:]
            )
        )
