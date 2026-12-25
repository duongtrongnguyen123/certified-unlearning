"""cuframe — one interface for certified unlearning of a regularised linear classifier.

Every method is described by the same four choices (see FRAMEWORK.md):

    noise        where the randomness enters            per step  |  once, in the objective  |  once, on the output
    discrepancy  what is bounded between "unlearned"     worst case over models | worst-case ERM sensitivity |
                 and "retrained"                         gradient bound | curvature-aware bound | measured residual
    reduction    what shrinks the discrepancy            nothing | GD contraction | any optimiser
    accountant   how discrepancy/noise becomes (eps, delta)   Gaussian shift | amplification by iteration | + Jacobian factor

All costs are reported in full passes over the retain set (one gradient or one Hessian-vector product = 1 pass).
Model: multinomial logistic regression, rows of X have unit norm (bias column included),
objective  F_S(W) = mean_{i in S} CE_i(W) + lam/2 |W|^2  (+ <b, W>/|S| for objective perturbation).
"""

import math
from dataclasses import dataclass, field
import torch

F64 = torch.float64
G_LIP = math.sqrt(2.0)  # Lemma 1: |grad CE_i| <= sqrt 2 for unit-norm rows


# --------------------------------------------------------------------------------------------- accounting
def zcdp_delta(rho, eps):
    """delta such that rho-zCDP implies (eps, delta)-DP (Canonne, Kamath, Steinke 2020, Prop. 12), minimised over alpha."""
    best = 1.0
    for i in range(1, 4000):
        a = 1.0 + i * 0.05
        e = (a - 1) * (a * rho - eps)
        if e > 50:
            continue
        best = min(best, math.exp(e) / (a - 1) * (1 - 1 / a) ** a)
    return best


def rho_for(eps, delta=1e-5):
    """Largest rho whose zCDP guarantee converts to (eps, delta). rho_for(1) = 0.0306."""
    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if zcdp_delta(mid, eps) <= delta else (lo, mid)
    return lo


def gauss_c(delta=1e-5):
    """Guo et al.: a Gaussian shift of norm e' at noise sigma is (c e'/sigma, delta)-indistinguishable."""
    return math.sqrt(2 * math.log(1.5 / delta))


# --------------------------------------------------------------------------------------------- the problem
class Problem:
    def __init__(self, X, y, lam, Xt=None, yt=None):
        X = torch.as_tensor(X, dtype=F64)
        X = torch.cat([X, torch.ones(len(X), 1, dtype=F64)], 1)
        self.X = X / X.norm(dim=1, keepdim=True)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.n, self.d = self.X.shape
        self.C = int(self.y.max()) + 1
        self.lam = lam
        self.p = self.d * self.C
        self.passes = 0.0
        self.L = 0.5 + lam
        self.gamma = 2.0 / (self.L + lam)
        self.c = (self.L - lam) / (self.L + lam)
        if Xt is not None:
            Xt = torch.as_tensor(Xt, dtype=F64)
            Xt = torch.cat([Xt, torch.ones(len(Xt), 1, dtype=F64)], 1)
            self.Xt = Xt / Xt.norm(dim=1, keepdim=True)
            self.yt = torch.as_tensor(yt, dtype=torch.long)

    def zeros(self):
        return torch.zeros(self.d, self.C, dtype=F64)

    def keep_mask(self, forget):
        keep = torch.ones(self.n, dtype=torch.bool)
        keep[torch.as_tensor(forget)] = False
        return keep

    def acc(self, W):
        return ((self.Xt @ W).argmax(1) == self.yt).double().mean().item()

    # mean-form gradient on the subset `keep`; lam_eff lets the caller keep the sum regulariser fixed (Proposition 4)
    def grad(self, W, keep, b=None, lam_eff=None, batch=None, gen=None):
        X, y = self.X[keep], self.y[keep]
        n = len(y)
        lam = self.lam if lam_eff is None else lam_eff
        if batch is not None and batch < n:
            ix = torch.randint(n, (batch,), generator=gen)
            Xb, yb = X[ix], y[ix]
            self.passes += batch / n
        else:
            Xb, yb = X, y
            self.passes += 1
        P = torch.softmax(Xb @ W, 1)
        P[torch.arange(len(yb)), yb] -= 1
        g = Xb.t() @ P / len(yb) + lam * W
        return g if b is None else g + b / n

    def hvp_fn(self, W, keep, lam_eff=None, phi=1.0):
        X = self.X[keep]
        n = len(X)
        lam = self.lam if lam_eff is None else lam_eff
        P = torch.softmax(X @ W, 1)
        self.passes += 1

        def f(V):
            self.passes += 1
            Z = X @ V
            return phi * (X.t() @ (P * Z - P * (P * Z).sum(1, keepdim=True)) / n) + lam * V

        return f

    def loss(self, W, keep, b=None, lam_eff=None):
        X, y = self.X[keep], self.y[keep]
        lam = self.lam if lam_eff is None else lam_eff
        l = torch.nn.functional.cross_entropy(X @ W, y) + lam / 2 * W.pow(2).sum()
        return l if b is None else l + (b * W).sum() / len(y)

    # ---- optimisers; each returns W and stops when the mean-form gradient norm <= tol (every evaluation is counted)
    def solve(self, keep, W0=None, b=None, lam_eff=None, tol=1e-9, optimizer="newton", cap=5000):
        W = self.zeros() if W0 is None else W0.clone()
        if optimizer == "gd":
            for _ in range(cap):
                g = self.grad(W, keep, b, lam_eff)
                if g.norm().item() <= tol:
                    break
                W = W - self.gamma * g
            return W
        if optimizer == "lbfgs":
            W = W.requires_grad_(True)
            opt = torch.optim.LBFGS(
                [W],
                lr=1.0,
                max_iter=4,
                history_size=30,
                line_search_fn="strong_wolfe",
                tolerance_grad=1e-15,
                tolerance_change=1e-19,
            )

            def cl():
                opt.zero_grad()
                l = self.loss(W, keep, b, lam_eff)
                l.backward()
                self.passes += 1
                return l

            for _ in range(cap // 4):
                if self.grad(W.detach(), keep, b, lam_eff).norm().item() <= tol:
                    break
                before = self.passes
                opt.step(cl)
                if self.passes == before:
                    break
            return W.detach()
        if optimizer == "newton":
            for _ in range(60):
                g = self.grad(W, keep, b, lam_eff)
                gn = g.norm().item()
                if gn <= tol:
                    break
                H = self.hvp_fn(W, keep, lam_eff)
                x = torch.zeros_like(g)
                r = -g.clone()
                pd = r.clone()
                rs = (r * r).sum()
                for _ in range(200):
                    Ap = H(pd)
                    a = rs / (pd * Ap).sum()
                    x = x + a * pd
                    r = r - a * Ap
                    rs2 = (r * r).sum()
                    if rs2.sqrt().item() <= max(0.5 * tol, 0.1 * gn * min(1.0, math.sqrt(gn))):
                        break
                    pd = r + (rs2 / rs) * pd
                    rs = rs2
                W = W + x
            return W
        raise ValueError(optimizer)


# --------------------------------------------------------------------------------------------- discrepancy bounds (on |w_D - w_R*|)
def bound_worst(prob, W, keep):
    """Theorem 2(a): 2 k G / (lam n). Needs nothing but k."""
    k = int((~keep).sum())
    return 2 * k * G_LIP / (prob.lam * prob.n)


def bound_gradient(prob, W, keep):
    """Theorem 2(b): |grad F_R(w)| / lam. One pass."""
    return prob.grad(W, keep).norm().item() / prob.lam


def bound_curvature(prob, W, keep, iters=10):
    """Theorem 8 with a truncated, certified CG solve: lam r^2 <= g^T (lam I + phi(r0) H0)^{-1} g."""
    g = prob.grad(W, keep)
    r0 = g.norm().item() / prob.lam
    if r0 < 1e-14:
        return r0
    phi = (1 - math.exp(-G_LIP * r0)) / (G_LIP * r0)
    M = prob.hvp_fn(W, keep, phi=phi)
    x = torch.zeros_like(g)
    r = g.clone()
    pd = r.clone()
    rs = (r * r).sum()
    for _ in range(iters):
        Ap = M(pd)
        a = rs / (pd * Ap).sum()
        x = x + a * pd
        r = r - a * Ap
        rs2 = (r * r).sum()
        pd = r + (rs2 / rs) * pd
        rs = rs2
    return min(r0, math.sqrt(max((g * x).sum().item() + rs.item() / prob.lam, 0.0) / prob.lam))


BOUNDS = {"worst": bound_worst, "gradient": bound_gradient, "curvature": bound_curvature}


# --------------------------------------------------------------------------------------------- results
@dataclass
class Result:
    name: str
    W: torch.Tensor
    passes: float
    eps: float
    info: dict = field(default_factory=dict)


class Method:
    """train(prob, gen) -> state;  unlearn(prob, state, forget, eps, delta, gen) -> Result;  retrain(...) -> Result (same release rule)."""

    name = "method"


# --------------------------------------------------------------------------------------------- 1. noise per step (the paper's family)
class NoisyFineTune(Method):
    """Noisy GD on the retain objective from w_D (Theorems 1, 4, 7). bound = "worst" | "gradient" | "curvature".
    batch: minibatch size (Theorem 7); step_div m: step gamma/m (contraction 1 - gamma lam / m).
    cap: if given, the fixed-K protocol of Theorem 5 — K is computed from the cap; a request whose bound exceeds it is served by
    the reference itself (retrain, then the same K noisy steps)."""

    def __init__(self, s_rel=0.3, bound="curvature", batch=None, step_div=1, cap=None):
        self.s_rel, self.bound, self.batch, self.m, self.cap = s_rel, bound, batch, step_div, cap
        self.name = (
            f"noisy fine-tune [{bound}{', b=%d' % batch if batch else ''}{', fixed K' if cap else ''}]"
        )

    def train(self, prob, gen):
        return dict(W=prob.solve(torch.ones(prob.n, dtype=torch.bool), tol=1e-10))

    def _steps(self, prob, Delta, s_abs, rho):
        gam = prob.gamma / self.m
        c = prob.c if self.m == 1 else 1 - gam * prob.lam
        thr = 2 * s_abs**2 * rho
        return gam, c, max(1, math.ceil(math.log(thr / (Delta**2 + thr)) / (2 * math.log(c))))

    def _run(self, prob, W, keep, K, gam, c, s_abs, gen):
        sig = s_abs * math.sqrt(1 - c * c)
        for _ in range(K):
            W = (
                W
                - gam * prob.grad(W, keep, batch=self.batch, gen=gen)
                + sig * torch.randn(W.shape, dtype=F64, generator=gen)
            )
        return W

    def unlearn(self, prob, state, forget, eps=1.0, delta=1e-5, gen=None):
        keep = prob.keep_mask(forget)
        W = state["W"]
        p0 = prob.passes
        rho = rho_for(eps, delta)
        s_abs = self.s_rel * W.norm().item() / math.sqrt(prob.p)
        Delta = BOUNDS[self.bound](prob, W, keep)
        fallback = False
        if self.cap is not None:
            fallback = Delta > self.cap
            Delta_used = self.cap
            if fallback:
                W = prob.solve(keep, tol=1e-10)
        else:
            Delta_used = Delta
        gam, c, K = self._steps(prob, Delta_used, s_abs, rho)
        W = self._run(prob, W, keep, K, gam, c, s_abs, gen)
        return Result(
            self.name,
            W,
            prob.passes - p0,
            eps,
            dict(
                Delta=Delta, K=K, fallback=fallback, noise="per step", accountant="amplification by iteration"
            ),
        )

    def retrain(self, prob, state, forget, eps=1.0, delta=1e-5, gen=None, tol_acc=None):
        """Exact retraining by plain GD from zero (eps = 0); stops when the gradient is 1e-3 of its initial value."""
        keep = prob.keep_mask(forget)
        p0 = prob.passes
        g0 = prob.grad(prob.zeros(), keep).norm().item()
        W = prob.solve(keep, tol=1e-3 * g0, optimizer="gd")
        return Result("retrain (GD)", W, prob.passes - p0, 0.0)


# --------------------------------------------------------------------------------------------- 2. noise once, in the objective (Guo et al. family)
class ObjectivePerturbation(Method):
    """HEURISTIC, NOT A PROVED CERTIFICATE for general optimisers (PROOFS.md, status note on Theorem 9) — use FreshNoise.
    Train on  sum CE + lam n/2 |W|^2 + <b, W>, b ~ N(0, sigma^2 I).  Release any W whose sum-form retain gradient is
    <= sigma * eps / (c * safety)  (Theorem 9).  optimizer: "gd" | "lbfgs" | "newton" — free, because only the end point is checked.
    safety = sqrt 2 covers the Jacobian term of Finding 34 / Proposition 3 to second order (safety = 1 is the published rule).
    fixed_reg: keep the sum regulariser at lam*n after deletions (Proposition 4): no b-proportional residual, no sigma-independent floor.
    max_steps = 1 with optimizer "newton" is the one-Newton-step removal of Guo et al. (certified here by the measured residual).
    """

    def __init__(
        self, sigma=10.0, optimizer="newton", safety=math.sqrt(2.0), fixed_reg=False, accountant="classical"
    ):
        # accountant: "classical" = Guo et al.'s c = sqrt(2 ln(1.5/delta));  "zcdp" = the same rho budget as the noisy-fine-tune family
        # (mu <= sqrt(2 rho), i.e. c = eps / sqrt(2 rho(eps, delta)); valid for the Renyi-type bound of Proposition 3)
        self.sigma, self.opt, self.safety, self.fixed, self.acct = (
            sigma,
            optimizer,
            safety,
            fixed_reg,
            accountant,
        )
        self.name = (
            f"objective perturbation [{optimizer}{', fixed reg' if fixed_reg else ''}{'' if safety > 1 else ', published rule'}"
            f"{', zCDP' if accountant == 'zcdp' else ''}]"
        )

    def _c(self, eps, delta):
        return gauss_c(delta) if self.acct == "classical" else eps / math.sqrt(2 * rho_for(eps, delta))

    def train(self, prob, gen):
        b = self.sigma * torch.randn(prob.d, prob.C, dtype=F64, generator=gen)
        return dict(W=prob.solve(torch.ones(prob.n, dtype=torch.bool), b=b, tol=1e-10), b=b)

    def _setup(self, prob, keep, eps, delta):
        n2 = int(keep.sum())
        lam_eff = prob.lam * prob.n / n2 if self.fixed else None
        self._ceff = self._c(eps, delta)
        tol = self.sigma * eps / (self._ceff * self.safety * n2)  # mean-form threshold
        return n2, lam_eff, tol

    def _eps(self, prob, W, keep, b, lam_eff, n2, delta):
        g = prob.grad(W, keep, b, lam_eff).norm().item()
        prob.passes -= 1  # reporting only, not charged
        return (
            self._ceff * self.safety * g * n2 / self.sigma
        )  # linear rescaling of the target; exact at the threshold

    def unlearn(self, prob, state, forget, eps=1.0, delta=1e-5, gen=None):
        keep = prob.keep_mask(forget)
        n2, lam_eff, tol = self._setup(prob, keep, eps, delta)
        p0 = prob.passes
        eps0 = self._eps(prob, state["W"], keep, state["b"], lam_eff, n2, delta)
        W = prob.solve(keep, W0=state["W"], b=state["b"], lam_eff=lam_eff, tol=tol, optimizer=self.opt)
        return Result(
            self.name,
            W,
            prob.passes - p0,
            self._eps(prob, W, keep, state["b"], lam_eff, n2, delta),
            dict(eps_no_removal=eps0, noise="once, in the objective", accountant="Gaussian shift x safety"),
        )

    def retrain(self, prob, state, forget, eps=1.0, delta=1e-5, gen=None):
        keep = prob.keep_mask(forget)
        n2, lam_eff, tol = self._setup(prob, keep, eps, delta)
        p0 = prob.passes
        W = prob.solve(keep, b=state["b"], lam_eff=lam_eff, tol=tol, optimizer=self.opt)
        return Result(
            f"retrain ({self.opt})",
            W,
            prob.passes - p0,
            self._eps(prob, W, keep, state["b"], lam_eff, n2, delta),
        )


# --------------------------------------------------------------------------------------------- 2b. any optimiser + fresh output noise (Theorem 10: fully proved)
def gauss_mu(eps, delta=1e-5):
    """Largest |shift|/noise for which two Gaussians are (eps, delta)-indistinguishable (Balle & Wang 2018, exact)."""
    Phi = lambda x: 0.5 * math.erfc(-x / math.sqrt(2))
    lo, hi = 1e-6, 50.0
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (
            (m, hi) if Phi(-eps / m + m / 2) - math.exp(eps) * Phi(-eps / m - m / 2) <= delta else (lo, m)
        )
    return lo


class FreshNoise(Method):
    """Warm-start any optimiser on F_R until |grad F_R| <= lam * s * mu(eps, delta), release W + N(0, s^2 I).
    s is a PUBLIC constant: it must be fixed before seeing the data (do not compute it from the trained model).
    """

    def __init__(self, s, optimizer="newton"):
        self.s, self.opt = s, optimizer
        self.name = f"any optimiser + fresh noise [{optimizer}]"

    def train(self, prob, gen):
        return dict(W=prob.solve(torch.ones(prob.n, dtype=torch.bool), tol=1e-10))

    def _release(self, prob, W0, forget, eps, delta, gen, name):
        keep = prob.keep_mask(forget)
        p0 = prob.passes
        W = prob.solve(keep, W0=W0, tol=prob.lam * self.s * gauss_mu(eps, delta), optimizer=self.opt)
        return Result(
            name, W + self.s * torch.randn(W.shape, dtype=F64, generator=gen), prob.passes - p0, eps
        )

    def unlearn(self, prob, state, forget, eps=1.0, delta=1e-5, gen=None):
        return self._release(prob, state["W"], forget, eps, delta, gen, self.name)

    def retrain(self, prob, state, forget, eps=1.0, delta=1e-5, gen=None):
        return self._release(prob, None, forget, eps, delta, gen, f"retrain ({self.opt})")


# --------------------------------------------------------------------------------------------- 3. noise once, on the output, worst case over models (the paper's assumption-free certificate)
class AssumptionFree(Method):
    """Clip the model to the ball of radius C0 and add Gaussian noise calibrated to the diameter 2 C0 — the structure of the
    paper's Output Perturbation (and the starting point of GradClip / ModelClip). Valid for ANY training algorithm, and by
    Theorem 6 it keeps at most rho nats of the model. post_steps of plain GD on the retain set afterwards are free
    post-processing (the paper's fine-tuning budget)."""

    def __init__(self, C0=None, post_steps=0):
        self.C0, self.post = C0, post_steps
        self.name = f"assumption-free clip+noise [{post_steps} post steps]"

    def train(self, prob, gen):
        return dict(W=prob.solve(torch.ones(prob.n, dtype=torch.bool), tol=1e-10))

    def unlearn(self, prob, state, forget, eps=1.0, delta=1e-5, gen=None):
        keep = prob.keep_mask(forget)
        W = state["W"]
        p0 = prob.passes
        C0 = self.C0 or W.norm().item()
        W = W * min(1.0, C0 / W.norm().item())
        sigma = 2 * C0 / math.sqrt(2 * rho_for(eps, delta))
        W = W + sigma * torch.randn(W.shape, dtype=F64, generator=gen)
        for _ in range(self.post):
            W = W - prob.gamma * prob.grad(W, keep)
        return Result(
            self.name,
            W,
            prob.passes - p0,
            eps,
            dict(
                snr=C0 / (sigma * math.sqrt(prob.p)),
                noise="once, on the output",
                accountant="Gaussian shift, worst case over models",
            ),
        )

    retrain = NoisyFineTune.retrain


# --------------------------------------------------------------------------------------------- driver
def compare(prob, forget, methods, eps=1.0, delta=1e-5, seed=0):
    """Run every method on the same deletion request; returns rows (method, passes, certified eps, accuracy, retrain passes, retrain acc)."""
    rows = []
    for mth in methods:
        gen = torch.Generator().manual_seed(seed)
        state = mth.train(prob, gen)
        r = mth.unlearn(prob, state, forget, eps, delta, gen)
        q = mth.retrain(prob, state, forget, eps, delta, gen)
        rows.append(
            dict(
                method=r.name,
                passes=r.passes,
                eps=r.eps,
                acc=prob.acc(r.W),
                retrain=q.name,
                retrain_passes=q.passes,
                retrain_acc=prob.acc(q.W),
                **{
                    k: v
                    for k, v in r.info.items()
                    if k in ("K", "Delta", "eps_no_removal", "fallback", "snr")
                },
            )
        )
    return rows


def show(rows):
    print(
        f"{'method':58s} {'passes':>8s} {'eps':>6s} {'acc':>6s} | {'retrain':>16s} {'passes':>7s} {'acc':>6s} | notes"
    )
    for r in rows:
        notes = ", ".join(
            f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in r.items()
            if k in ("K", "Delta", "eps_no_removal", "fallback", "snr")
        )
        print(
            f"{r['method']:58s} {r['passes']:8.1f} {r['eps']:6.2f} {r['acc']:6.3f} | {r['retrain']:>16s} {r['retrain_passes']:7.1f} {r['retrain_acc']:6.3f} | {notes}"
        )
