# A framework for certified unlearning: one scheme for the old methods and the new improvements

> **Corrected 2026-12-20.** The N2 + D4 + R3 rows (objective perturbation with any optimiser, √2 rule, fixed regulariser, `accountant="zcdp"`) rest on a certificate that is false for arbitrary
> optimisers (`PROOFS.md`, status note on Theorem 9). The recommended, proved method is **N3 + D4 + R3 + A1**: any optimiser until the measured retain gradient is ≤ λ·s·μ, then
> fresh output noise N(0, s²) with s public (Theorem 10; `FreshNoise` in `cuframe`). In family N1 the noise scale must also be a constant fixed in advance.

This document organises everything in `FINDINGS.md` (35 findings) and `PROOFS.md` (9 theorems) into one scheme, and
`cuframe/` implements that scheme behind one interface. The aim is that any method — the paper's, the older literature's, or
the improvements found in this study — is a choice of four components, and that improving one component is a local change.

## 1. The common core

Every certified unlearning method releases a model `w̃` and proves that its distribution is close to that of a reference
`A'(D_R)` computed without the forget set. In all of them the proof has the same shape:

```
   distinguishability  μ  =  ( discrepancy between "unlearned" and "reference" at release time )  /  ( noise scale )
   certificate         (ε, δ)  =  accountant(μ)
```

and the cost of unlearning is the cost of making the discrepancy small enough. The methods differ only in four choices.

| component | question | options seen in this study |
|---|---|---|
| **N — noise** | where does the randomness enter? | **N1** at every unlearning step · **N2** once, in the training objective · **N3** once, on the released output |
| **D — discrepancy** | what quantity is bounded, and how? | **D0** diameter of the model set (worst case over *models*) · **D1** worst-case ERM sensitivity `2kG/(λn)` · **D2** gradient bound `‖∇F_R(w)‖/λ` · **D3** curvature-aware bound (Theorem 8) · **D4** the measured retain gradient at release |
| **R — reduction** | what shrinks the discrepancy? | **R0** nothing · **R1** clipping-induced contraction · **R2** gradient descent on a strongly convex objective (factor `c` per step) · **R3** any optimiser |
| **A — accountant** | how does μ become (ε, δ)? | **A1** Gaussian shift · **A2** privacy amplification by iteration (shift + contraction, Theorem 1) · **A3** Gaussian shift + Jacobian correction (Proposition 3) |

Two structural facts follow from the scheme, and they explain most of the findings:

1. **N and R are coupled.** With noise at every step (N1) the proof needs every step to be a contraction, so the reduction is
   restricted to (stochastic) gradient descent with a fixed step: R1 or R2. With noise in the objective (N2) the proof looks only at
   the end point (D4), so the reduction is free (R3). This is why the second family is 9–100× cheaper (Finding 31): Newton and
   L-BFGS are allowed.
2. **D0 cannot keep the model.** A discrepancy bound that holds for every pair of models (D0) certifies a channel through which
   at most ρ ≈ 0.03 nats of the model pass (Theorem 6). Every method that keeps the model uses D1–D4, i.e. an assumption about how
   far the *training algorithm* moves when data are removed — which is available for strongly convex problems and, as measured,
   not for the paper's networks (Finding 33).

## 2. Where each method sits

| method | N | D | R | A | status |
|---|---|---|---|---|---|
| Paper: Output Perturbation | N3 | D0 | R0 | A1 | valid for any model, destroys it (Findings 2, 6) |
| Paper: Gradient Clipping / Model Clipping | N1 | D0 | R1 | A2 | same; released accountant gives ε≈7, not 1 (Finding 1) |
| Descent-to-delete style output perturbation (convex) | N3 | D1 | R2 | A1 | prior work; the convex control of Finding 14 |
| Noisy fine-tuning, worst-case sensitivity (Finding 23) | N1 | D1 | R2 | A2 | keeps the model; 2–6× GD retraining for k ≥ 54 |
| + gradient bound (Finding 24) | N1 | **D2** | R2 | A2 | bound 1.4–2.4× the true shift (was 10–700×) |
| + curvature-aware bound (Finding 30, Theorem 8) | N1 | **D3** | R2 | A2 | bound ≈ 1.25× the true shift; −8…35% steps |
| + minibatches (Finding 27, Theorem 7) | N1 | D2/D3 | **R2, stochastic** | A2 | same K at any batch size; cost falls by n/b until minibatch noise bites |
| + fixed-K protocol (Finding 25, Theorem 5) | N1 | D2/D3 **with a cap** | R2 | A2 | reference independent of the request; fallback = retrain |
| Guo et al.: one Newton step, bounded residual (Findings 19–20) | N2 | D4 (bounded) | R3 (1 step) | A1 | prior work; hundreds of deletions at ε≈1 |
| Final-gradient certificate, any optimiser (Finding 31, Theorem 9) | N2 | **D4 (measured)** | **R3** | A1 | 10% deleted in 5–15 passes |
| + Jacobian correction (Finding 34, Proposition 3) | N2 | D4 | R3 | **A3** | published rule understates ε by ≤ √2; +0–2 passes |
| + fixed regulariser (Proposition 4) | N2 | D4, **Λ fixed** | R3 | A3 | removes the b-proportional residual (correction factor ≤ 1.002 at λ=1e-2, ~halved at λ=1e-3) and the σ-independent floor |
| Retraining (baseline) | – | – | R3 from zero | – | 9–50 passes with L-BFGS / Newton; ~500 GD steps |

Bold = the component that the improvement changes. Each improvement is local: it replaces one cell and leaves the proof of the
others untouched (e.g. Theorem 8 is a drop-in replacement for the discrepancy bound in Theorems 4, 5 and 7).

## 3. The formulas, side by side

Notation: `k` deletions out of `n`, `p` parameters, strong convexity `λ`, smoothness `L = ½ + λ`, contraction `c = (L−λ)/(L+λ)`
per GD step, `m₂` = mean squared per-sample gradient norm, `ρ` = zCDP budget (0.0306 for ε=1, δ=1e-5), `c_δ = √(2 ln(1.5/δ))`.

**Family N1 (noise per step).** Stationary noise `s` per coordinate, `K` steps:

```
   μ² = c^{2K} Δ² / ( s² (1 − c^{2K}) )            need μ² ≤ 2ρ        ⇒      K = ln(1 + Δ²/(2 s² ρ)) / (2 ln(1/c))
```

`Δ` is where D1–D3 plug in:

```
   D1   Δ = 2kG/(λn)                                              (Theorem 2a)   linear in k
   D2   Δ = ‖∇F_R(w_D)‖/λ   ≈ √(k m₂)/(λn) for random sets         (Theorems 2b, 3)   √k: forget gradients cancel
   D3   λΔ² = gᵀ(λI + φ(r)H₀)⁻¹g                                   (Theorem 8)   uses real curvature in steep directions
```

The bound is tight (equality for quadratics, Proposition 1; measured leakage 43–107% of it, Finding 28), so the only levers are
`Δ`, `s` and `c`. Cost per ×10 in `k`: +289 steps (random sets) or +577 (worst case / one class) at λ=1e-3.

**Family N2 (noise in the objective).** Perturbation `b ~ N(0, σ²I)`, release when the sum-form retain gradient `u` is small:

```
   μ² = ‖ū‖²/σ² + 2‖A‖_F²   where u(b) = ū + A b            (Proposition 3)        safe rule:  μ ≤ √2 ‖u‖/σ
   ε  = c_δ · μ
   with no removal:   ε₀ ≈ c_δ √( k m₂/σ² + k² p / n² )       (rescaled regulariser; floor c_δ (k/n) √p)
                      ε₀ ≈ (c_δ/σ) √( k m₂ + k² λ² ‖w‖² )     (fixed regulariser, Proposition 4; no floor)
```

The reduction is any optimiser run until `‖u‖ ≤ σ ε / (√2 c_δ)`; its cost is the optimiser's convergence rate from a warm start:
`ln(·)/ln(1/c)` steps for GD (hundreds — the same order as family N1), a handful of passes for Newton or L-BFGS.

**Common accountant.** Both families end in a Gaussian-type Rényi bound `D_α ≤ α μ²/2`, so both can use the same zCDP budget:
`μ ≤ √(2ρ) = 0.247` for (1, 1e-5). The classical constant `c_δ = 4.88` used by Guo et al. corresponds to `μ ≤ 0.205`; with the √2
safety factor and the zCDP budget the release rule is `‖u‖/σ ≤ 0.175` (`accountant="zcdp"` in `cuframe`).

**Common noise scale.** Both families tolerate about the same *relative* noise: `s ≲ 0.3–1` for N1, and
`s_OP = σ√p/(λ n ‖w‖) ≲ 0.6` for N2 (Theorem 9, Remark 5). So "how much noise" is one knob with one scale.

**Family N3 / D0.** `μ = 2C₀/σ` whatever the model: signal-to-noise ≤ √(ρ/2p) and nothing of the model survives (Theorem 6).

## 4. What each improvement buys (measured)

MNIST logistic regression, random 10% forget set, ε=1, λ=1e-3 (accuracy 0.881), cost in full passes over the retain data.

| configuration | passes | relative to GD retraining (505) | relative to L-BFGS retraining (≈45) |
|---|---|---|---|
| paper's certificate (D0) | – | model destroyed | – |
| N1 + D1 (worst case), s=0.03 | 2962 | 5.9× | 66× |
| N1 + D1, s=0.3 | 2385 | 4.7× | 53× |
| N1 + D2 (gradient bound), s=0.3 | 886 | 1.75× | 20× |
| N1 + D3 (Theorem 8), s=0.3 | 813 | 1.6× | 18× |
| N1 + D3, minibatch 64 | ≈ 1.1 (epochs) | SGD retraining: ≈ 0.5 epochs | – |
| N2 + D4 restricted to GD | 932 | 1.8× | 21× |
| N2 + D4 + L-BFGS | 25 | 0.05× | 0.6× |
| N2 + D4 + Newton, √2 safety | 15 | 0.03× | 0.33× |
| N2 + D4 + Newton, √2 safety, fixed regulariser (recommended; 6 seeds) | 20 | 0.04× | 0.42× |

For small requests the ordering is the same but the gaps close: at k=10, N1+D3 needs 94 + ~11 passes, N2+Newton 5.

## 5. Choosing a method

```
is the model a strongly convex problem on fixed (public) features?
├── no  → none of D1–D4 is available (Finding 33). Only D0 is provable, and it discards the model (Theorem 6):
│         retrain — with a tuned learning rate and init scale it is also faster than the paper's method (Findings 5, 21, 22).
└── yes → can noise be added at training time (objective perturbation)?
          ├── yes → N2 + D4 + Newton/L-BFGS with the √2 safety factor; fixed regulariser if requests are large.
          │         Small requests may need no work at all (ε₀ ≤ ε); sequential requests cost the same each time (Finding 31).
          └── no (model already trained without perturbation)
                  → N1 + D3 (D2 if a Hessian-vector product is too expensive), largest noise the accuracy tolerates (s ≈ 0.3–1),
                    minibatches as small as accuracy allows; fixed-K protocol if the reference must not depend on the request.
                    Expect to beat GD retraining only for ≲ 1% random deletions; adversarial or one-class requests cost more
                    (Finding 29) — fall back to retraining with L-BFGS, which is cheap for these models.
```

## 6. Code: `cuframe`

`cuframe/core.py` implements the scheme for multinomial logistic regression. A method is an object with `train`, `unlearn` and
`retrain`; the components are constructor arguments, so the table of Section 2 is literally the list of configurations:

```python
from cuframe import Problem, NoisyFineTune, ObjectivePerturbation, AssumptionFree, compare, show

prob = Problem(X_train, y_train, lam=1e-2, Xt=X_test, yt=y_test)      # rows are normalised, bias added
methods = [
    AssumptionFree(post_steps=100),                         # N3 · D0        the paper's assumption-free certificate
    NoisyFineTune(0.3, bound="worst"),                      # N1 · D1 · R2   Finding 23
    NoisyFineTune(0.3, bound="gradient"),                   # N1 · D2        Finding 24
    NoisyFineTune(0.3, bound="curvature", batch=64),        # N1 · D3 · minibatch   Findings 30, 27
    NoisyFineTune(0.3, bound="curvature", cap=0.5),         # fixed-K protocol       Finding 25
    ObjectivePerturbation(sigma, "gd", safety=1.0),         # N2 · D4 · R2   published rule, GD only
    ObjectivePerturbation(sigma, "newton"),                 # N2 · D4 · R3 · A3      Findings 31, 34
    ObjectivePerturbation(sigma, "newton", fixed_reg=True), # + Proposition 4
]
show(compare(prob, forget_indices, methods, eps=1.0))
```

`python -m cuframe.demo [forget_fraction] [lam]` runs this on scikit-learn's digits (1,500 training samples, 650 parameters).
Output for a 10% deletion at λ=1e-2 (one seed; a small problem, so the numbers illustrate the ordering, not the paper-scale costs):

| method | passes | certified ε | accuracy | retraining with the same rule (passes, accuracy) |
|---|---|---|---|---|
| assumption-free clip + noise | 0 | 1.00 | 0.027 | GD: 138, 0.896 |
| … + 100 fine-tuning steps | 100 | 1.00 | 0.488 | |
| noisy fine-tune, worst-case bound | 181 | 1.00 | 0.889 | |
| noisy fine-tune, gradient bound | 92 | 1.00 | 0.902 | |
| noisy fine-tune, curvature bound | 88 | 1.00 | 0.899 | |
| noisy fine-tune, curvature bound, batch 64 | 15.6 | 1.00 | 0.822 | |
| objective perturbation, GD, published rule | 71 | 0.97 | 0.896 | GD: 131, 0.892 |
| objective perturbation, L-BFGS, √2 safety | 13 | 0.77 | 0.896 | L-BFGS: 26, 0.896 |
| objective perturbation, Newton, √2 safety | 8 | 0.61 | 0.896 | Newton: 16, 0.896 |
| objective perturbation, Newton, fixed regulariser | 8 | 0.65 | 0.892 | Newton: 16, 0.892 |

The toy run reproduces the study's ordering end to end: the assumption-free certificate destroys the model; each better
discrepancy bound shortens the noisy fine-tune (181 → 92 → 88); minibatching cuts the cost but, at this step size, costs accuracy
on a small problem; and the final-gradient certificate with a second-order optimiser is an order of magnitude cheaper, at about
half the cost of retraining with the same optimiser.

Adding a method means adding one of: a function in `BOUNDS` (a new discrepancy bound), an optimiser in `Problem.solve` (a new
reduction), or a `Method` subclass (a new noise placement / accountant).

## 7. Limits of the framework

- It is a framework for strongly convex models on fixed features. For networks trained from scratch the only provable component
  is D0, and the scheme then says the model is lost; Finding 33 measured that the contraction R2 needs does not hold there.
- A3 is exact only to second order for residuals affine in the noise; a general bound on the Jacobian term for an arbitrary
  optimiser path is open (Finding 34).
- All guarantees are per request against a reference that sees the retained data; none covers an observer of the whole sequence
  of releases, or requests chosen adaptively from earlier outputs.
- `cuframe` is a research implementation (float64, full-batch by default, dense features); the experiments behind the numbers in
  Sections 2–4 are the Kaggle runs listed in `FINDINGS.md`, not the demo.
