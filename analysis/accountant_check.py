"""Audit of the Gradient-Clipping (PABI) privacy accountant in Koloskova et al. 2025.

Paper Thm A.9 (eq. 21), constant step gamma, reg lambda, clip C0 (init) / C1 (grad), T steps,
constant noise sigma:
    D_q(x_T || x'_T) <= q * rho,
    rho = 0.5 * B^2 / (sigma^2 * S),
    B   = rho_^T * 2C0 + sum_j rho_^j * 2*gamma*C1   (rho_ = 1 - gamma*lambda)
    S   = sum_j rho_^(2j)
i.e. the Renyi curve of a Gaussian mechanism (linear in the order q).

Released code (src/training/trainer.py: unlearn_sigma_t + dp_accountant) instead
 (a) picks sigma so that rho == epsilon_renyi_target (=1) [regularised case], and
 (b) converts to (eps, delta) with eps_q := epsilon_renyi_target CONSTANT in q:
       eps = 1 - (log delta + log q)/(q-1) + log((q-1)/q), minimised over q in [1.001, 1000]
     which -> ~1.0 as q -> inf. Correct conversion must use eps_q = q * rho.
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

DELTA = 1e-5
Q = np.linspace(1.001, 1000, 200000)


def code_sigma(lam, C1, g, C0, T, eps_r=1.0):
    """Verbatim port of trainer.unlearn_sigma_t (constant schedule)."""
    diam = 2 * C0
    if lam:
        r = 1 - g * lam
        cf = r**T
        gct = (2 * C1 / lam) * (1 - cf)
        var = (diam * cf + gct) ** 2
        var *= g * lam * (2 - g * lam) / (2 * eps_r * (1 - cf**2))
    else:
        var = (diam + 2 * C1 * g * T) ** 2 / (4 * eps_r * T)
    return np.sqrt(var)


def code_T(lam, C1, g, C0):
    T = np.ceil(C0 / (C1 * g))
    if lam:
        s = np.ceil(np.log(lam * 2 * C0 / C1) / (g * lam))
        if 0 < s < T:
            T = s
    return int(T)


def rho_thmA9(lam, C1, g, C0, T, sigma):
    r = 1 - g * lam
    j = np.arange(T)
    B = r**T * 2 * C0 + np.sum(r**j * 2 * g * C1)
    S = np.sum(r ** (2 * j))
    return 0.5 * B**2 / (sigma**2 * S)


def code_reported_eps(eps_r=1.0, delta=DELTA):
    return np.min(eps_r - (np.log(delta) + np.log(Q)) / (Q - 1) + np.log((Q - 1) / Q))


def rdp_eps(rho, delta=DELTA):
    """Correct conversion (same Balle'20 formula the code uses) with eps_q = q*rho."""
    return np.min(Q * rho - (np.log(delta) + np.log(Q)) / (Q - 1) + np.log((Q - 1) / Q))


def gdp_eps(rho, delta=DELTA):
    """Optimistic: exact (eps,delta) of a Gaussian mechanism with mu^2 = 2 rho.
    Not implied by the paper's proof (RDP is lossy) -- a floor on what any analysis
    along these lines could certify."""
    mu = np.sqrt(2 * rho)
    f = lambda e: norm.cdf(-e / mu + mu / 2) - np.exp(e) * norm.cdf(-e / mu - mu / 2) - delta
    return brentq(f, 0, 200)


def rho_for_eps1(delta=DELTA):
    return brentq(lambda r: rdp_eps(r, delta) - 1.0, 1e-6, 1.0)


def thm41_reg_sigma(lam, C1, g, C0, T, eps=1.0, delta=DELTA):
    """Paper eq. (6) as printed (needs gamma*lambda in (1/2,1))."""
    return np.sqrt(72 * g * lam * np.log(1 / delta) / eps**2 * (C0 * (1 - g * lam) ** T + C1 / lam) ** 2)


# (table, budget, lam, C1, gamma, C0, steps_reported, sigma_reported)
ROWS = [
    ("T7 CIFAR10 GC", 1, 200, 100, 1e-3, 0.1, 1, 0.254558),
    ("T7 CIFAR10 GC", 4, 50, 10, 1e-2, 1.0, 5, 0.275702),
    ("T7 CIFAR10 GC", 7, 50, 10, 1e-2, 20, 11, 0.256790),
    ("T7 CIFAR10 GC", 10, 50, 100, 1e-4, 0.1, 10, 0.088213),
    ("T7 CIFAR10 GC", 13, 1, 10, 1e-3, 0.1, 10, 0.089197),
    ("T7 CIFAR10 GC", 16, 50, 10, 1e-3, 0.1, 10, 0.077256),
    ("T7 CIFAR10 GC", 34, 50, 1, 1e-3, 1.0, 93, 0.012501),
    ("T7 CIFAR10 GC", 43, 1, 10, 1e-2, 0.1, 1, 0.281429),
    ("T5 MNIST GC", 1, 10, 100, 1e-4, 0.01, 1, 0.028270),
    ("T5 MNIST GC", 2, 750, 10, 1e-4, 0.01, 6, 0.007752),
    ("T12 TL-C10 GC", 4, 100, 10, 1e-4, 0.01, 10, 0.008698),
    ("T12 TL-C10 GC", 16, 10, 10, 1e-3, 0.01, 1, 0.028143),
    ("T13 TL-C100 GC", 10, 10, 0.1, 1e-2, 0.1, 30, 0.008524),
    ("T13 TL-C100 GC", 31, 500, 10, 1e-3, 1, 10, 0.025667),
    ("Fig2 conv", 0, 50, 10, 1e-2, 20, 11, 0.25),
]

if __name__ == "__main__":
    print(f"code-reported eps for epsilon_renyi_target=1, delta=1e-5: {code_reported_eps():.4f}")
    r1 = rho_for_eps1()
    print(f"rho needed for TRUE eps=1 (RDP conv): {r1:.4f}  -> sigma must be x{np.sqrt(1/r1):.2f} larger\n")
    hdr = f"{'table':15s} {'bud':>3s} {'T':>3s}/{'Tc':<3s} {'sig_tab':>8s} {'sig_code':>8s} {'rho':>6s} {'eps_RDP':>7s} {'eps_GDP':>7s} {'sig_eps1':>8s} {'sig_Thm4.1':>10s}"
    print(hdr)
    print("-" * len(hdr))
    for tab, bud, lam, C1, g, C0, T, s_tab in ROWS:
        Tc = code_T(lam, C1, g, C0)
        s_code = code_sigma(lam, C1, g, C0, T)
        rho = rho_thmA9(lam, C1, g, C0, T, s_tab)
        s_eps1 = s_tab * np.sqrt(rho / r1)
        t41 = thm41_reg_sigma(lam, C1, g, C0, T) if 0.5 < g * lam < 1 else float("nan")
        print(
            f"{tab:15s} {bud:3d} {T:3d}/{Tc:<3d} {s_tab:8.5f} {s_code:8.5f} {rho:6.3f} {rdp_eps(rho):7.2f} {gdp_eps(rho):7.2f} {s_eps1:8.4f} {t41:10.4f}"
        )
