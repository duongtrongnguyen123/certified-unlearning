# Proofs for the convex-case results (Findings 23–25)

Each theorem is followed by the experiment that checks its prediction. Section 8 collects the numerical checks.

## 0. Setting and notation

- Data $D=\{(x_i,y_i)\}_{i=1}^n$, $\|x_i\|=1$ (bias column included, rows normalised), $C$ classes.
- Parameters $W\in\mathbb R^{d\times C}$, Frobenius norm $\|\cdot\|$. Per-sample loss $\ell_i(W)=\mathrm{CE}(W^\top x_i,y_i)$.
- For a subset $S$: $F_S(W)=\frac1{|S|}\sum_{i\in S}\ell_i(W)+\frac\lambda2\|W\|^2$.
- Forget set $D_f\subset D$, $|D_f|=k$; retain set $D_R=D\setminus D_f$. Minimisers $w_D^*=\arg\min F_D$, $w_R^*=\arg\min F_{D_R}$.
- $v_i(W)=\nabla\ell_i(W)+\lambda W$ (regularised per-sample gradient), $\bar v_S=\frac1{|S|}\sum_{i\in S}v_i$. Note $\nabla F_S=\bar v_S$.
- Noisy GD on the retain objective: $X_{t+1}=T(X_t)+\sigma\xi_t$, $T(w)=w-\gamma\nabla F_{D_R}(w)$, $\xi_t\sim N(0,I)$ i.i.d.
- $U_K(w)$ denotes the law of $X_K$ started at $X_0=w$.

## 1. Lemma 1 — the loss is convex, ½-smooth, √2-Lipschitz

**Claim.** $\nabla\ell_i(W)=x_i(p_i-e_{y_i})^\top$ with $p_i=\mathrm{softmax}(W^\top x_i)$, so $\|\nabla\ell_i\|=\|p_i-e_{y_i}\|\le\sqrt2=:G$.
$\nabla^2\ell_i=x_ix_i^\top\otimes(\mathrm{diag}(p_i)-p_ip_i^\top)$ and $0\preceq\nabla^2\ell_i\preceq\frac12 I$.
Hence $F_S$ is $\lambda$-strongly convex and $L$-smooth with $L=\frac12+\lambda$.

**Proof.** The gradient formula is the standard softmax derivative; $\|x_i u^\top\|=\|x_i\|\|u\|=\|u\|$.
$\|p-e_y\|^2=\sum_{c\ne y}p_c^2+(1-p_y)^2\le(1-p_y)^2+(1-p_y)^2\le2$.
For a unit vector $u\in\mathbb R^C$: $u^\top(\mathrm{diag}(p)-pp^\top)u=\mathrm{Var}_{c\sim p}(u_c)\ge0$, and by Popoviciu's inequality
$\mathrm{Var}\le\frac14(\max_cu_c-\min_cu_c)^2\le\frac14\cdot2=\frac12$, because $(a-b)^2\le2(a^2+b^2)\le2$.
The Kronecker factor $x_ix_i^\top$ has norm 1. Adding $\frac\lambda2\|W\|^2$ shifts the spectrum by $\lambda$. ∎

## 2. Lemma 2 — one GD step is a contraction

**Claim.** If $f$ is $\lambda$-strongly convex and $L$-smooth and $\gamma=\frac2{L+\lambda}$, then $T(w)=w-\gamma\nabla f(w)$ satisfies
$\|T(w)-T(w')\|\le c\,\|w-w'\|$ with $c=\frac{L-\lambda}{L+\lambda}$.

**Proof.** Write $\delta=w-w'$, $g=\nabla f(w)-\nabla f(w')$. For such $f$ (Nesterov, *Introductory Lectures*, Thm 2.1.12):
$\langle g,\delta\rangle\ge\frac{\lambda L}{\lambda+L}\|\delta\|^2+\frac1{\lambda+L}\|g\|^2$. Then
$$\|\delta-\gamma g\|^2=\|\delta\|^2-2\gamma\langle g,\delta\rangle+\gamma^2\|g\|^2\le\Big(1-\tfrac{2\gamma\lambda L}{\lambda+L}\Big)\|\delta\|^2+\gamma\Big(\gamma-\tfrac2{\lambda+L}\Big)\|g\|^2 .$$
With $\gamma=\frac2{L+\lambda}$ the last term vanishes and $1-\frac{4\lambda L}{(L+\lambda)^2}=\frac{(L-\lambda)^2}{(L+\lambda)^2}=c^2$. ∎

*Experiment:* `job_proof` runs noiseless GD from $w_D$ and from $w_R$ and records $\max_t\|T^t(w_D)-T^t(w_R)\|/(c^t\|w_D-w_R\|)$; the lemma says this is ≤ 1.

## 3. Theorem 1 — privacy amplification by iteration, with the optimal shift schedule

**Claim.** Let $T$ be a $c$-contraction, $c<1$, and $\|w-w'\|\le\Delta$. For every $\alpha>1$ and $K\ge1$,
$$D_\alpha\big(U_K(w)\,\|\,U_K(w')\big)\;\le\;\frac{\alpha\,c^{2K}\Delta^2}{2\sigma^2}\cdot\frac{1-c^2}{1-c^{2K}} .$$

**Proof.** Use the shifted Rényi divergence of Feldman, Mironov, Talwar, Thakurta (FOCS 2018):
$D^{(z)}_\alpha(\mu\|\nu)=\inf\{D_\alpha(\mu'\|\nu):W_\infty(\mu,\mu')\le z\}$. Two facts from that paper:

1. (Contraction, their Lemma 21) if $T$ is $c$-Lipschitz, $D^{(cz)}_\alpha(T_\#\mu\|T_\#\nu)\le D^{(z)}_\alpha(\mu\|\nu)$.
2. (Shift reduction, their Lemma 20) for any $a\ge0$:
   $D^{(z)}_\alpha(\mu*N(0,\sigma^2I)\,\|\,\nu*N(0,\sigma^2I))\le D^{(z+a)}_\alpha(\mu\|\nu)+\frac{\alpha a^2}{2\sigma^2}$.

Let $\mu_t,\nu_t$ be the laws of $X_t$ from $w,w'$. $D^{(\Delta)}_\alpha(\mu_0\|\nu_0)=0$ since the point masses are within $\Delta$.
Choose shifts $a_1,\dots,a_K\ge0$ and define $z_0=\Delta$, $z_t=c\,z_{t-1}-a_t$. If all $z_t\ge0$, applying fact 1 then fact 2 at each step gives
$D^{(z_t)}_\alpha(\mu_t\|\nu_t)\le D^{(z_{t-1})}_\alpha(\mu_{t-1}\|\nu_{t-1})+\frac{\alpha a_t^2}{2\sigma^2}$, so if $z_K=0$,
$$D_\alpha(\mu_K\|\nu_K)\le\frac{\alpha}{2\sigma^2}\sum_{t=1}^Ka_t^2 .$$
$z_K=0$ is the linear constraint $\sum_{t=1}^Kc^{K-t}a_t=c^K\Delta$. By Cauchy–Schwarz the minimum of $\sum a_t^2$ under it is
$c^{2K}\Delta^2/S_K$ with $S_K=\sum_{j=0}^{K-1}c^{2j}=\frac{1-c^{2K}}{1-c^2}$, attained at $a_t=c^K\Delta\,c^{K-t}/S_K$.
Feasibility: with $S_t=\sum_{j<t}c^{2j}$, $z_t=c^t\Delta-\sum_{s\le t}c^{t-s}a_s=c^t\Delta\,\big(1-c^{2(K-t)}S_t/S_K\big)\ge0$ because
$S_K=S_{K-t}+c^{2(K-t)}S_t$. ∎

**Proposition 1 (the bound is tight).** For $f(w)=\frac\lambda2\|w\|^2$ embedded in the class ($\lambda$-strongly convex, $L$-smooth), $T(w)=cw$ and
$X_K\sim N(c^Kw,\sigma^2S_KI)$, so $D_\alpha(U_K(w)\|U_K(w'))=\frac{\alpha c^{2K}\|w-w'\|^2}{2\sigma^2S_K}$ — equality in Theorem 1.
So no Rényi analysis that uses only ($\lambda$, $L$, $\Delta$) can certify fewer steps (the exact Gaussian conversion would save about 20 steps at λ=1e-3). Any improvement must use the direction of $w-w'$.

*Experiment:* the same run reports how fast $\|T^t(w_D)-T^t(w_R)\|$ really decays. If it decays faster than $c^t$, a direction-aware (local-quadratic)
analysis would need between $K_{lo}$ and $K_{hi}$ steps (Section 7); we compare with the certified $K$.

## 4. Theorem 2 — sensitivity bounds

**Claim.**
(a) (worst case) $\|w_D^*-w_R^*\|\le\frac{2kG}{\lambda n}$.
(b) (data-dependent) for every $w$: $\|w-w_R^*\|\le\frac{\|\nabla F_{D_R}(w)\|}{\lambda}$.
(c) (identity) for every $w$: $\nabla F_{D_R}(w)=\frac{n\,\nabla F_D(w)-k\,\bar v_{D_f}(w)}{n-k}$.
In particular at an exact minimiser $w=w_D^*$: $\|w_D^*-w_R^*\|\le\frac{k}{(n-k)\lambda}\|\bar v_{D_f}(w_D^*)\|$.

**Proof.** (c) $n\nabla F_D=\sum_{i\in D}v_i$ and $(n-k)\nabla F_{D_R}=\sum_{i\in D_R}v_i=\sum_Dv_i-\sum_{D_f}v_i$.
(b) Strong convexity and $\nabla F_{D_R}(w_R^*)=0$: $\lambda\|w-w_R^*\|^2\le\langle\nabla F_{D_R}(w),w-w_R^*\rangle\le\|\nabla F_{D_R}(w)\|\|w-w_R^*\|$.
(a) Apply (b) to $F_D$ at $w_R^*$. By (c) with the roles swapped, $n\nabla F_D(w_R^*)=(n-k)\nabla F_{D_R}(w_R^*)+k\bar v_{D_f}(w_R^*)=k\bar v_{D_f}(w_R^*)$.
$\|\bar v_{D_f}(w_R^*)\|\le G+\lambda\|w_R^*\|$, and $\lambda w_R^*=-\frac1{n-k}\sum_{D_R}\nabla\ell_i(w_R^*)$ gives $\lambda\|w_R^*\|\le G$. ∎

*Experiment:* `ident_err` = norm of the difference of the two sides of (c) (should be at float64 round-off); `sc_ratio` = $\|w_D-w_R\|\big/\tfrac{\|\nabla F_{D_R}(w_D)\|}{\lambda}$ (should be ≤ 1).

## 4b. Theorem 8 — a curvature-aware sensitivity bound (uses the real Hessian in steep directions)

Theorem 2(b) divides the whole gradient by $\lambda$, as if every direction were as flat as the regulariser. Finding 29 shows this step holds most of the
remaining slack. The softmax loss allows a better certified bound.

**Lemma 3 (the softmax Hessian shrinks at most exponentially).** For all $W,W'$ and every sample: $\nabla^2\ell_i(W')\succeq e^{-\sqrt2\|W'-W\|}\,\nabla^2\ell_i(W)$.

**Proof.** $\nabla^2\ell_i=x_ix_i^\top\otimes A(z)$ with $z=W^\top x_i$, $A(z)=\mathrm{diag}(p)-pp^\top$, $p=\mathrm{softmax}(z)$. Fix $u,\eta\in\mathbb R^C$ and let
$\psi(t)=u^\top A(z+t\eta)u=\mathrm{Var}_{p_t}(u)$. Since $\dot p_c=p_c(\eta_c-\bar\eta)$, for any $h$: $\frac{d}{dt}\mathbb E_{p_t}[h]=\mathrm{Cov}_{p_t}(h,\eta)$. Hence
$\psi'=\mathrm{Cov}(u^2,\eta)-2\bar u\,\mathrm{Cov}(u,\eta)=\mathbb E_{p_t}\big[(u-\bar u)^2(\eta-\bar\eta)\big]$, so
$|\psi'|\le\max_c|\eta_c-\bar\eta|\cdot\psi\le(\max\eta-\min\eta)\,\psi\le\sqrt2\|\eta\|\,\psi$. By Grönwall, $\psi(1)\ge e^{-\sqrt2\|\eta\|}\psi(0)$, i.e.
$A(z+\eta)\succeq e^{-\sqrt2\|\eta\|}A(z)$. Take $\eta=(W'-W)^\top x_i$, $\|\eta\|\le\|W'-W\|$; the Kronecker product with $x_ix_i^\top\succeq0$ preserves the order. ∎

**Theorem 8.** Let $g=\nabla F_{D_R}(w)$, $H_0=\frac1{|D_R|}\sum_{i\in D_R}\nabla^2\ell_i(w)$ (data Hessian at the current model), $r=\|w-w_R^*\|$ and
$\phi(r)=\frac{1-e^{-\sqrt2r}}{\sqrt2r}$. Then
$$\lambda\,r^2\;\le\;g^\top\big(\lambda I+\phi(r)H_0\big)^{-1}g .$$
Since $\phi$ is decreasing, any valid bound $r\le r_j$ gives the new valid bound $r_{j+1}=\sqrt{g^\top(\lambda I+\phi(r_j)H_0)^{-1}g/\lambda}\le r_j$; start from
$r_0=\|g\|/\lambda$ (Theorem 2(b)).

**Proof.** Let $\delta=w-w_R^*$. $g=\nabla F_{D_R}(w)-\nabla F_{D_R}(w_R^*)=\bar H\delta$ with $\bar H=\int_0^1\nabla^2F_{D_R}(w_R^*+t\delta)\,dt$.
The point $w_R^*+t\delta$ is at distance $(1-t)r$ from $w$, so by Lemma 3 $\nabla^2F_{D_R}(w_R^*+t\delta)\succeq\lambda I+e^{-\sqrt2(1-t)r}H_0$, and integrating,
$\bar H\succeq\lambda I+\phi(r)H_0=:M\succeq\lambda I$. Therefore
$\lambda r^2\le\delta^\top M\delta\le\delta^\top\bar H\delta=g^\top\bar H^{-1}g\le g^\top M^{-1}g$ (matrix inversion reverses the order on positive definite matrices).
$\phi(r)=\int_0^1e^{-\sqrt2rs}ds$ is decreasing in $r$, so replacing $r$ by an upper bound $r_j$ only decreases $M$ and increases the right side. ∎

**What to expect.** If $g$ splits into a part $g_f$ in directions of curvature $\approx\lambda$ and a part $g_c$ in directions of curvature $h\gg\lambda$, the true shift is
$\approx\|g_f\|/\lambda$ while Theorem 2(b) gives $\sqrt{\|g_f\|^2+\|g_c\|^2}/\lambda$; Theorem 8 gives $\sqrt{\|g_f\|^2/\lambda^2+\|g_c\|^2/(\lambda h\phi)}$, which removes most of the $g_c$ term.
The discount $\phi(r_j)$ is close to 1 only for small shifts ($\sqrt2r\lesssim1$); for large (adversarial, 10%) requests it decays and the bound returns to Theorem 2(b).
The bound costs a few conjugate-gradient solves (Hessian-vector products), no retraining. Used in Theorem 4/5 in place of $\|g\|/\lambda$ it needs no other change.

**Corollary (subsampled Hessian).** Let $S\subseteq D_R$ and $H_S=\frac1{|D_R|}\sum_{i\in S}\nabla^2\ell_i(w)$. Then $H_S\preceq H_0$ (the dropped terms are positive
semidefinite), so $\lambda I+\phi H_S\preceq\lambda I+\phi H_0\preceq\bar H$ and Theorem 8 holds with $H_S$ in place of $H_0$. Each Hessian-vector product then costs
$|S|/|D_R|$ of a full pass. (The bound gets looser as $S$ shrinks; $S=\emptyset$ gives back Theorem 2(b).)

**Corollary (truncated solve).** Let $x_j$ be the $j$-th conjugate-gradient iterate for $Mx=g$ (started at 0) and $r_j=g-Mx_j$. Then
$g^\top M^{-1}g=g^\top x_j+x_j^\top r_j+r_j^\top M^{-1}r_j\le g^\top x_j+\|r_j\|^2/\lambda$, because $x_j^\top r_j=0$ for CG iterates (the residual is orthogonal to
the Krylov space containing $x_j$) and $M\succeq\lambda I$. So stopping CG early still gives a certified bound; the plain value $g^\top x_j$ alone would
*under*-estimate and is not valid. Experiment: `job_sc2` (`cu-sc2-mnist`), bound vs iterations and subsample size.

**Cost.** One evaluation of the bound is a conjugate-gradient solve: measured 30–45 Hessian-vector products at λ=1e-3 and 13–20 at λ=1e-2 on MNIST
(full $H_0$, tolerance $10^{-11}$). This must be added to the noisy steps when comparing with retraining — see the correction in Finding 30.

*Experiment:* `job_sc` (`cu-sc-mnist`): $\Delta_{sc}$ vs the true shift, Theorem 2(b), and the worst case; resulting step counts.

## 5. Theorem 3 — random forget gradients cancel like 1/√k; one-class gradients do not

**Claim.** Let $S$ be a uniformly random $k$-subset of $\{1..n\}$, $\bar v=\frac1n\sum_iv_i$, $m_2=\frac1n\sum_i\|v_i\|^2$. Then
$$\mathbb E\|\bar v_S\|^2=\|\bar v\|^2+\frac{n-k}{k(n-1)}\big(m_2-\|\bar v\|^2\big).$$
At an exact minimiser $\bar v=\nabla F_D(w_D^*)=0$, so with Theorem 2(c):
$$\mathbb E\|\nabla F_{D_R}(w_D^*)\|^2=\frac{k\,m_2}{(n-k)(n-1)},\qquad \text{RMS sensitivity bound}\;\Delta_{dd}\approx\frac{\sqrt{k\,m_2}}{\lambda n}\quad\text{vs. worst case}\quad\frac{2\sqrt2\,k}{\lambda n}.$$
If instead $S$ is drawn from one class $c$ with $n_c$ samples, class mean $\mu_c=\bar v_{\{y_i=c\}}$ and second moment $m_{2,c}$:
$\mathbb E\|\bar v_S\|^2=\|\mu_c\|^2+\frac{n_c-k}{k(n_c-1)}(m_{2,c}-\|\mu_c\|^2)\to\|\mu_c\|^2$, so $\|\nabla F_{D_R}(w_D^*)\|\approx\frac{k}{n-k}\|\mu_c\|$ grows linearly in $k$.

**Proof.** Sampling without replacement: for $i\ne j$, $\Pr[i,j\in S]=\frac{k(k-1)}{n(n-1)}$ and $\Pr[i\in S]=\frac kn$. Hence
$\mathbb E\|\sum_{i\in S}v_i\|^2=\frac kn\sum_i\|v_i\|^2+\frac{k(k-1)}{n(n-1)}\sum_{i\ne j}\langle v_i,v_j\rangle$ and
$\sum_{i\ne j}\langle v_i,v_j\rangle=n^2\|\bar v\|^2-nm_2$. Dividing by $k^2$ and collecting terms gives the formula.
The class case is the same statement on the sub-population. ∎

**Consequence.** The data-dependent certificate is smaller than the worst case by the factor $2\sqrt{2k/m_2}$ for random deletions — this is the whole
gain of Finding 24 — and by only the constant $2\sqrt2/\|\mu_c\|$ for one-class deletions. It also explains Finding 25: a cap on per-sample norms $\|v_i\|$
(which are not small: $\sqrt{m_2}\approx0.5$–$1$) cannot see the cancellation; a cap on $\|\bar v_{D_f}\|$ can.

**Remark (adversarial sets).** Nothing forces cancellation: $\max_{|S|=k}\|\bar v_S\|\ge\max_{\|u\|=1}\frac1k\sum_{i\in\text{top-}k}\langle v_i,u\rangle$, and the
upper bound is $\max_i\|v_i\|\le G+\lambda\|w\|$. On MNIST (Finding 29) alternating maximisation finds sets with $\|\bar v_S\|=0.86$ ($k=54$), $0.61$ ($k=540$)
against the upper bound 1.44 and the random-set RMS 0.072, 0.023. So the three regimes are: random $\propto k^{-1/2}$, one class $\to\|\mu_c\|$,
adversarial $\to$ a constant fraction of the worst case.

*Experiment:* 1000 random forget sets per $k$, compare the empirical $\mathbb E\|\bar v_S\|^2$ with the formula, for random and one-class sets.

## 6. Theorem 4 — the unlearning certificate, and Theorem 5 — fixing K in advance

**Definition.** A (randomised) unlearning procedure $\mathcal U(D,D_f)$ is $(\varepsilon,\delta)$-certified with reference $\mathcal A'$ if for all $D$, $D_f$ and measurable $E$:
$\Pr[\mathcal U(D,D_f)\in E]\le e^\varepsilon\Pr[\mathcal A'(D_R)\in E]+\delta$ and the same with the two sides exchanged. $\mathcal A'$ may depend on $D_R$ only.

**Theorem 4.** Let $\hat w_D,\hat w_R$ be the trained models with $\|\nabla F_D(\hat w_D)\|\le g_D$, $\|\nabla F_{D_R}(\hat w_R)\|\le g_R$, and let
$$\Delta=\frac{\|\nabla F_{D_R}(\hat w_D)\|+g_R}{\lambda}\quad\Big(\text{or the worst case }\tfrac{2kG}{\lambda n}+\tfrac{g_D+g_R}{\lambda}\Big).$$
Write the noise as $\sigma^2=s^2(1-c^2)$ ($s$ = stationary std per coordinate). If
$$c^{2K}\le\frac{2s^2\rho}{\Delta^2+2s^2\rho},\qquad\text{i.e.}\qquad K\ge K(\Delta):=\Big\lceil\frac{\ln\big(1+\Delta^2/(2s^2\rho)\big)}{2\ln(1/c)}\Big\rceil ,$$
then $D_\alpha(U_K(\hat w_D)\|U_K(\hat w_R))\le\alpha\rho$ and $D_\alpha(U_K(\hat w_R)\|U_K(\hat w_D))\le\alpha\rho$ for all $\alpha>1$ ($\rho$-zCDP in both directions).
With $\rho=0.030596$ this is $(1,10^{-5})$ by the zCDP→DP conversion of Canonne, Kamath, Steinke (2020) (value computed in `analysis/theory/accountant_check.py`).

**Proof.** $\|\hat w_D-\hat w_R\|\le\|\hat w_D-w_R^*\|+\|w_R^*-\hat w_R\|\le\Delta$ by Theorem 2(b) applied twice (the worst-case form uses 2(a) and
$\|\hat w_D-w_D^*\|\le g_D/\lambda$). Lemma 1 and Lemma 2 make $T$ a $c$-contraction, so Theorem 1 applies; its bound is symmetric in $(w,w')$.
With $\sigma^2=s^2(1-c^2)$ the bound reads $\frac{\alpha c^{2K}\Delta^2}{2s^2(1-c^{2K})}\le\alpha\rho\iff c^{2K}(\Delta^2+2s^2\rho)\le2s^2\rho$. ∎

**Remark (what Finding 24 does and does not prove).** In Theorem 4 with the data-dependent $\Delta$, $K=K(\Delta)$ depends on $D_f$, so the reference
"$U_K$ from $\hat w_R$" is not a function of $D_R$ alone. Theorem 5 removes this.

**Theorem 5 (protocol of Finding 25).** Fix, before any request, a request size $k$, a cap $\tau$, and
$K=K(\Delta_\tau)$ with $\Delta_\tau=\frac{k\tau+n\,g_D}{(n-k)\lambda}+\frac{g_R}\lambda$. Define
$$\mathcal U(D,D_f)=\begin{cases}U_K(\hat w_D)&\text{if }\|\bar v_{D_f}(\hat w_D)\|\le\tau\\[2pt]U_K(\hat w_R)&\text{otherwise (retrain, then }K\text{ noisy steps)}\end{cases}\qquad\mathcal A'(D_R)=U_K(\hat w_R).$$
Then $\mathcal U$ is $(\varepsilon,\delta)$-certified with reference $\mathcal A'$, which depends on $D_R$ only (given the public $k,\tau,K$).

**Condition that was missing:** $s$ (hence $\sigma$) must also be a constant declared in advance. The experiments set $s\propto\|\hat w_D\|$, which depends on $D_f$ and is visible in the
output: at $p=7850$ a 0.5% difference in scale alone gives δ=0.024 at ε=1, 1% gives 0.22. For random deletions $\|w\|$ changed by 0.02–0.12% in a digits test (δ below
$10^{-5}$), for a whole class by 1–3% (not acceptable). Replacing $\|\hat w_D\|$ by a fixed constant of the same size leaves the step counts unchanged. The same applies to Theorem 4.

**Proof.** Fix $(D,D_f)$; the branch is a deterministic function of it. In the second branch the two laws coincide. In the first, Theorem 2(c) gives
$\|\nabla F_{D_R}(\hat w_D)\|\le\frac{n\,g_D+k\tau}{n-k}$, hence $\|\hat w_D-\hat w_R\|\le\Delta_\tau$ and Theorem 4 applies with this $K$. ∎

The same proof works with the weaker per-sample cap $\frac1k\sum_{i\in D_f}\|v_i\|\le\tau$ (triangle inequality), which is variant (a) of Finding 25.

**Corollary (cap on any certified bound).** The proof only uses that the branch condition implies $\|\hat w_D-\hat w_R\|\le\Delta_{cap}$. So the protocol is
valid with any computable certified bound $B(D,D_f)\ge\|\hat w_D-w_R^*\|$ and the condition $B(D,D_f)+g_R/\lambda\le\Delta_{cap}$, with $K=K(\Delta_{cap})$ fixed in advance —
in particular with $B=\Delta_{sc}$ of Theorem 8 (experiment: `cu-scdist-mnist`).

Expected cost per request: $K(\Delta_\tau)+\Pr[\text{cap violated}]\cdot K_{\text{retrain}}$.

## 7. Corollary — how the certified step count scales, and when it can beat retraining

From Theorem 4, for $\Delta\gg s\sqrt{2\rho}$: $K(\Delta)\approx\frac{\ln\big(\Delta/(s\sqrt{2\rho})\big)}{\ln(1/c)}$, and $\ln(1/c)\approx\frac{2\lambda}{L}=\frac{4\lambda}{1+2\lambda}$.

- Random deletions (Theorem 3, $\Delta\propto\sqrt k$): each ×10 in $k$ adds $\frac{\ln10}{2\ln(1/c)}$ steps. For $\lambda=10^{-3}$ ($\ln(1/c)=0.003992$) that is **289 steps**.
  Measured (Finding 24, MNIST, $s=0.03$): $k=54\to540\to5400$: 877 → 1186 → 1475, i.e. +309, +289.
- Worst case or one class ($\Delta\propto k$): each ×10 in $k$ adds $\frac{\ln10}{\ln(1/c)}=$ **577 steps**. Measured worst case: 1808 → 2385 → 2962, i.e. +577, +577.
- Retraining from zero to distance $tol$ needs at most $\frac{\ln(\|w_R^*\|/tol)}{\ln(1/c)}$ steps (Lemma 2 with fixed point $w_R^*$).
  So the certificate is cheaper than this bound iff $\frac{\Delta}{s\sqrt{2\rho}}<\frac{\|w_R^*\|}{tol}$: the certificate must shrink $\Delta$ to the noise scale
  $s\sqrt{2\rho}\approx0.25\,s$, retraining must shrink $\|w^*\|$ to its tolerance. Larger noise helps only logarithmically.
  (This compares with an upper bound on retraining; the measured comparison is Finding 25.)

**Local-quadratic diagnostic (not a certificate).** If $F_{D_R}$ were exactly quadratic near the solution, $U_K(w)$ and $U_K(w')$ would be Gaussians with the
same covariance $\Sigma_K=\sigma^2\sum_{j<K}M^{2j}$, $M=I-\gamma H$, and $D_\alpha=\frac\alpha2u_K^\top\Sigma_K^{-1}u_K$ with $u_K=M^K(w-w')$.
Since $\sigma^2I\preceq\Sigma_K\preceq\sigma^2S_KI$: $\;\frac{\alpha\|u_K\|^2}{2\sigma^2S_K}\le D_\alpha\le\frac{\alpha\|u_K\|^2}{2\sigma^2}$.
`job_proof` measures $\|u_t\|$ on the true (non-quadratic) objective and reports the first $t$ meeting each side: $K_{lo}\le K_{quad}\le K_{hi}$.
If $K_{lo}\approx K_{oracle}$, the contraction analysis has no slack beyond the sensitivity bound.

**Proposition 2 (what the Monte-Carlo audit measures).** For any fixed unit vector $\hat u$ and laws $P,Q$ on parameter space,
$D_\alpha(P\|Q)\ge D_\alpha(\langle\hat u,P\rangle\|\langle\hat u,Q\rangle)$. If the two projected laws are Gaussian with common variance $v$ and means $m_P,m_Q$,
the right side equals $\frac{\alpha(m_P-m_Q)^2}{2v}=\alpha\cdot\frac{\mu^2}{2}$ with $\mu=|m_P-m_Q|/\sqrt v$.

**Proof.** $w\mapsto\langle\hat u,w\rangle$ is a deterministic map, and Rényi divergence cannot increase under it (data-processing inequality).
The Gaussian formula is the standard one for equal variances. ∎

So $\hat\rho=\hat\mu^2/2$, estimated from samples of $U_K(w_D)$ and $U_K(w_R)$ projected on the noiseless gap direction, is a *lower* bound on the true
Rényi rate (up to sampling error and Gaussianity of the projection, which is checked via skewness and kurtosis). Together with Theorem 1:
$\hat\rho\lesssim\rho_{true}\le\rho_{bound}$; a ratio $\hat\rho/\rho_{bound}$ close to 1 certifies that the bound is nearly attained on that instance.
Experiment: `job_lvaudit` (`cu-lvaudit-a/b`), Finding 28.

## 7b. Theorem 7 — minibatches: the certified step count does not depend on the batch size

**Claim.** Replace the full-batch step by $X_{t+1}=X_t-\gamma\nabla F_{B_t}(X_t)+\sigma\xi_t$, where the batches $B_1,\dots,B_K\subset D_R$ are drawn by any
rule that does not look at the iterates or the noise (e.g. i.i.d. uniform indices, or a fixed shuffle), and the same rule is used from both start
points. Then the bound of Theorem 1 holds unchanged, hence so do Theorems 4 and 5 with the same $K$.

**Proof.** Condition on the batch sequence $\mathbf B=(B_1,..,B_K)$. Lemma 1 holds for every subset, so each $F_{B_t}$ is $\lambda$-strongly convex and
$L$-smooth and each $T_{B_t}$ is a $c$-contraction (Lemma 2). The proof of Theorem 1 never used that the contraction is the same at every step, so
$D_\alpha(P_{\mathbf B}\|Q_{\mathbf B})\le$ the bound, for every $\mathbf B$. The two output laws are mixtures $\sum_{\mathbf B}\pi(\mathbf B)P_{\mathbf B}$ and
$\sum_{\mathbf B}\pi(\mathbf B)Q_{\mathbf B}$ with the same weights, and Rényi divergence is jointly quasi-convex
(van Erven & Harremoës 2014, Thm 13): $D_\alpha(\sum\pi P_{\mathbf B}\|\sum\pi Q_{\mathbf B})\le\max_{\mathbf B}D_\alpha(P_{\mathbf B}\|Q_{\mathbf B})$. ∎

**Consequence.** The certificate costs $K\cdot b$ gradient evaluations, i.e. $Kb/n$ epochs: for MNIST, $K=1475$ full-batch steps (1475 epochs) become
1.7 epochs at $b=64$ — with exactly the same $(\varepsilon,\delta)$. What the theorem does not say is what accuracy the output has (minibatch noise adds to
the Gaussian noise) or how fast SGD retraining is at the same batch size; those are measured in `cu-sgd-mnist` / `cu-sgd-tl` (Finding 27).

**Remark (smaller steps).** For any $0<\gamma\le\frac2{L+\lambda}$ the map $T(w)=w-\gamma\nabla f(w)$ is a contraction with factor $1-\gamma\lambda$ (from the same inequality
as in Lemma 2: $\|\delta-\gamma g\|^2\le(1-\tfrac{2\gamma\lambda L}{\lambda+L})\|\delta\|^2-\gamma(\tfrac2{\lambda+L}-\gamma)\|g\|^2$ and $\|g\|\ge\lambda\|\delta\|$).
So Theorems 1, 4, 5, 7 hold with $c$ replaced by $1-\gamma\lambda$: halving the step size roughly doubles $K$. This is the knob that trades minibatch noise
against step count; `cu-sgd-tl` shows it is needed on harder problems (at $\gamma=\frac2{L+\lambda}$, CIFAR-100 features lose accuracy already at $b=512$,
while MNIST is fine at $b=64$).

## 7b'. Theorem 10 — a provable certificate for any optimiser (replaces Theorem 9; added 2026-12-20 after an adversarial review)

**Setting.** $F=F_{D_R}$ is $\lambda$-strongly convex with minimiser $w_R^*$. Fix in advance, independently of the data, a noise scale $s$ and let $\tau=\lambda s\mu$, where
$\mu=\mu(\varepsilon,\delta)$ solves $\Phi(-\frac\varepsilon\mu+\frac\mu2)-e^\varepsilon\Phi(-\frac\varepsilon\mu-\frac\mu2)=\delta$ ($\mu=0.2681$ for $(1,10^{-5})$).
**Procedure.** From any start (e.g. $w_D$) run any optimiser on $F$ until $\|\nabla F(\tilde w)\|\le\tau$; release $\tilde w+sZ$, $Z\sim N(0,I)$ drawn fresh and independent of everything before.
**Reference.** $\mathcal A'(D_R)=w_R^*+sZ$: exact retraining plus the same noise.

**Theorem 10.** The release is $(\varepsilon,\delta)$-indistinguishable from $\mathcal A'(D_R)$, for every $D,D_f$, optimiser, start point and internal randomness.
**Proof.** Condition on $\tilde w$. Theorem 2(b) gives $\|\tilde w-w_R^*\|\le\tau/\lambda=s\mu$. Two Gaussians $N(\cdot,s^2I)$ whose means differ by at most $s\mu$ are $(\varepsilon,\delta)$-indistinguishable
in both directions by the definition of $\mu$ (exact Gaussian mechanism, Balle & Wang 2018). Average over $\tilde w$: the inequality is linear in the law of the release. ∎

- The residual may depend on anything: the noise is added *after* the optimiser stops, so there is no Jacobian term. It holds for every $\varepsilon>0$.
- Sequential requests: apply it to each $D_R^{(j)}$ with fresh noise, starting from the un-noised iterate, which must be kept private. Each release is certified on its own;
  a joint statement about several releases needs composition.
- The idea is known for gradient descent (Neel et al. 2021, *Descent-to-Delete*); only the remark that the optimiser is free is used here.
- What is compared is the released model. The un-noised $\tilde w$ kept by the server is close to $w_R^*$ but has no certificate.

## 7c. Theorem 9 — a certificate that checks only the final gradient (objective perturbation; Guo et al. 2020, Thm 3, restated)

**Setting.** Draw $b\sim N(0,\sigma^2I)$ once. Sum-form objective $L_b(w;S)=\sum_{i\in S}\ell_i(w)+\frac{\lambda|S|}2\|w\|^2+\langle b,w\rangle$.
Training returns $w_D=\arg\min L_b(\cdot;D)$. A removal procedure $M$ may do anything with $(w_D,D,D_f,b)$ as long as its output $\tilde w$ satisfies
$\|\nabla L_b(\tilde w;D_R)\|\le\varepsilon'$, where $\varepsilon'$ is a constant fixed in advance (the stopping threshold). Reference: $\mathcal A'(D_R)=\arg\min L_b(\cdot;D_R)$.

> **Status (2026-12-20): the Claim below is FALSE for arbitrary procedures.** Counterexample (adversarial review): let $M$ return the $\tilde w$ whose $\hat b=-\nabla G(\tilde w)$ is $b$ rounded to a
> fine grid. The residual is below the threshold, yet $\hat b$ lies in a countable set that the reference hits with probability 0. It is proved only for residuals $u$ that do not
> depend on $b$ (and $\varepsilon\le1$). Guo et al. state it for their Newton update, not for arbitrary procedures. Use Theorem 10. The $\sqrt2$ rule and the zCDP remark below are
> heuristics: for affine residuals with $\|A\|_F=0.175$ the true δ at ε=1 is 7.1e-3 / 5.2e-4 / 3.6e-5 / 7.0e-6 at rank 1 / 10 / 100 / 1000, i.e. the rule fails when $A$ has low rank —
> exactly what Proposition 4 produces. "Between 1 and √2" is also wrong as a lower limit (antisymmetric $A$ contributes nothing at second order).

**Claim.** $M$ is $(\varepsilon,\delta)$-certified with $\varepsilon=c\,\varepsilon'/\sigma$, $c=\sqrt{2\ln(1.5/\delta)}$.

**Proof sketch (following Guo et al.).** Let $G(w)=\sum_{i\in D_R}\ell_i(w)+\frac{\lambda|D_R|}2\|w\|^2$; it is strongly convex and smooth, so $w\mapsto-\nabla G(w)$ is a
bijection of $\mathbb R^p$ with Jacobian $-\nabla^2G(w)$. The reference output $w^*$ satisfies $b=-\nabla G(w^*)$, so its density is
$f_{\mathcal A'}(w)=\nu(-\nabla G(w))\,|\det\nabla^2G(w)|$ with $\nu$ the $N(0,\sigma^2I)$ density. The removal output satisfies $\nabla G(\tilde w)+b=u$ with $\|u\|\le\varepsilon'$,
i.e. $\tilde w$ is the exact minimiser for the shifted vector $b-u$: $b-u=-\nabla G(\tilde w)$. Hence the density of $\tilde w$ is the same expression with $\nu$
replaced by the density of $b-u$, and the ratio of the two output densities equals the ratio of the densities of $b-u$ and $b$ at the same point. A Gaussian
shifted by at most $\varepsilon'$ is $(c\varepsilon'/\sigma,\delta)$-indistinguishable from the unshifted one (Gaussian mechanism). ∎

**Remarks.**
1. Nothing in the argument uses the form of the loss beyond strict convexity and differentiability, so it applies to the softmax objective used here
   (Guo et al. state it for binary logistic regression and use one-vs-rest for multiclass). The step that needs care — in the original too — is that $u$
   depends on $b$; the argument is the standard objective-perturbation one (Chaudhuri et al. 2011) and we take it as given rather than re-deriving it.
2. The certificate constrains only where the procedure *ends*. The optimiser is free: gradient descent, L-BFGS, Newton-CG, any warm start. This is the structural
   difference from Theorems 1–8, where every step must be a noisy contraction, which restricts the mechanism to (stochastic) gradient descent with a fixed step.
3. Cost model: passes until $\|\nabla L_b(\tilde w;D_R)\|\le\sigma\varepsilon/c$. With no removal at all the certified value is $\varepsilon_0=c\,\|\nabla L_b(w_D;D_R)\|/\sigma$, and
   since $\nabla L_b(w_D;D)=0$: $\nabla L_b(w_D;D_R)=-\sum_{i\in D_f}v_i$ with $v_i=\nabla\ell_i(w_D)+\lambda w_D$ (Theorem 2(c)). Here the population mean is not zero:
   $\sum_{i\in D}v_i=-b$, so $\bar v=-b/n$ and Theorem 3 gives, for a random forget set,
   $\mathbb E\|\sum_{D_f}v_i\|^2=\frac{k^2}{n^2}\|b\|^2+\frac{k(n-k)}{n-1}\big(m_2-\tfrac{\|b\|^2}{n^2}\big)\approx k\,m_2+\frac{k^2}{n^2}\sigma^2p$ ($p$ = number of parameters). Hence
   $$\varepsilon_0\approx c\sqrt{\frac{k\,m_2}{\sigma^2}+\frac{k^2p}{n^2}} .$$
   The second term does not depend on $\sigma$: deleting a fraction $k/n$ of the data leaves a residual $\varepsilon_0\ge c\,(k/n)\sqrt p$ however large the perturbation,
   because the perturbation term $\langle b,w\rangle$ is not rescaled with the data. Check (MNIST, λ=1e-2, σ=10, $p=7850$, $m_2=0.64$): predicted 1.24 / 2.9 / 10.1 / 51 for
   $k=10/54/540/5400$; measured 1.23 / 2.71 / 11 / 51.9.
4. The honest baseline is retraining from zero with the same optimiser to the same threshold.
5. Size of the perturbation. With $w_b$ and $w_0$ the minimisers with and without $b$ (mean form, strong convexity $\lambda$):
   $\|w_b-w_0\|\le\frac{\|b\|}{\lambda n}\approx\frac{\sigma\sqrt p}{\lambda n}$ (apply Theorem 2(b) to the perturbed objective at $w_0$, where its gradient is $b/n$).
   The bound is nearly attained because a random $b$ lies almost entirely in flat directions: measured / bound = 15.95 / 16.4 (MNIST, λ=1e-3, σ=10),
   15.6 / 15.9 (CIFAR-10 features), 50.1 / 50.3 (CIFAR-100 features), 1.62 / 1.64 (MNIST, λ=1e-2).
   So the perturbation acts like a relative noise level $s_{OP}=\frac{\sigma\sqrt p}{\lambda n\|w_0\|}$, directly comparable to the $s$ of Theorems 4–8:
   $s_{OP}=0.66$ (MNIST), $0.60$ (CIFAR-10), $1.9$ (CIFAR-100) at σ=10, λ=1e-3. Accuracy is unaffected up to $s_{OP}\approx0.6$ and collapses beyond ~2 —
   which is why CIFAR-100, with ten times more parameters per sample, needs σ=1 ($s_{OP}=0.19$).

**Correction (found by the audit of Finding 34): the residual must not depend on $b$, or a Jacobian term is missing.**
The proof sketch above says the law of $\hat b:=-\nabla G(\tilde w)=b-u$ is the law of $b$ shifted by $u$. That is true only if $u$ is the same for every $b$.
In general $\hat b=T(b)$ with $T(b)=b-u(b)$, and the density of $\hat b$ is $\nu(T^{-1}x)\,|\det DT^{-1}(x)|$: besides the shift there is a change of volume.
This is the Jacobian-ratio term of the classical objective-perturbation analysis (Chaudhuri et al. 2011), which the shift argument drops.

*Example — no removal at all* ($\tilde w=w_D(b)$). Then $u(b)=-\sum_{i\in D_f}v_i(w_D(b))$ and, since $\partial w_D/\partial b=-H_D^{-1}$ ($H_S$ = Hessian of the sum objective on $S$),
$\partial u/\partial b=H_{D_f}H_D^{-1}$ and $DT=I-H_{D_f}H_D^{-1}=H_{D_R}H_D^{-1}$. In directions where the data curvature is negligible (most of them, Finding 26)
$H_{D_f}H_D^{-1}\approx\frac kn I$: the residual has a component $\approx\frac kn b$ of norm $\frac kn\sigma\sqrt p$, and $\hat b\approx(1-\frac kn)b-\bar u$ is a *rescaled* Gaussian.

**Proposition 3 (affine residual).** If $u(b)=\bar u+Ab$ with $\|A\|_{op}<1$, then $\hat b\sim N(-\bar u,\sigma^2(I-A)(I-A)^\top)$ and, to second order in $\bar u/\sigma$ and $A$
(symmetric part $A_s$),
$$D_\alpha\big(\hat b\,\|\,N(0,\sigma^2I)\big)\approx\frac\alpha2\Big(\frac{\|\bar u\|^2}{\sigma^2}+2\|A_s\|_F^2\Big),\qquad\text{while}\qquad\frac{\mathbb E\|u\|^2}{\sigma^2}=\frac{\|\bar u\|^2}{\sigma^2}+\|A\|_F^2 .$$
So the naive value $\mu^2=\|u\|^2/\sigma^2$ counts the $b$-dependent part of the residual once where it should be counted twice: the true $\mu$ is between 1 and $\sqrt2$ times the
naive one, the upper end when the residual is entirely $b$-dependent.

**Proof.** $\hat b=(I-A)b-\bar u$ is Gaussian with the stated mean and covariance. For one coordinate, $D_\alpha(N(0,(1-a)^2)\|N(0,1))=\alpha a^2+O(a^3)$ and
$D_\alpha(N(m,1)\|N(0,1))=\alpha m^2/2$; summing over an eigenbasis of $A_s$ and adding the mean term gives the expansion (cross terms are of third order).
$\mathbb E\|\bar u+Ab\|^2=\|\bar u\|^2+\sigma^2\|A\|_F^2$. ∎

**Safe rule.** Certify with $\varepsilon=c\sqrt2\,\varepsilon'/\sigma$, i.e. stop at a threshold $\sqrt2$ smaller. This is exact to second order for affine residuals; for a general
(nonlinear) optimiser path the statement needs a bound on $\log|\det(I-\partial u/\partial b)|$, which we do not have — the theorem as restated above is therefore proved only
for $b$-independent residuals, and Finding 31 is certified up to this factor.

**Remark (one accountant for both families).** Proposition 3 is a Rényi bound of Gaussian type, $D_\alpha\le\alpha\mu^2/2$ for all $\alpha$ with
$\mu^2=\|\bar u\|^2/\sigma^2+2\|A_s\|_F^2$, i.e. $\rho$-zCDP with $\rho=\mu^2/2$ — the same currency as Theorem 1. So the objective-perturbation family can use
the same conversion as the noisy-fine-tune family instead of the classical constant $c=\sqrt{2\ln(1.5/\delta)}$. Largest admissible $\mu$ for $(1,10^{-5})$:

| accountant | max $\mu$ |
|---|---|
| classical Gaussian rule, $1/c$ (Guo et al.) | 0.2048 |
| zCDP, $\sqrt{2\rho}$ with $\rho=0.0306$ | 0.2472 |
| exact Gaussian mechanism (Balle & Wang 2018; valid for a pure shift only) | 0.2681 |

With the $\sqrt2$ safety factor the stopping rule becomes $\|u\|/\sigma\le0.2472/\sqrt2=0.175$, against the published 0.205: the corrected certificate needs a
threshold only 15% tighter than the published one, not 29%. (Implemented as `accountant="zcdp"` in `cuframe`.)

**Proposition 4 (fixed regulariser).** Use the reference $\mathcal A'(D_R)=\arg\min\sum_{i\in D_R}\ell_i(w)+\frac\Lambda2\|w\|^2+\langle b,w\rangle$ with $\Lambda=\lambda n$ fixed
(not rescaled to $\lambda|D_R|$). Then with no removal $u(b)=-\sum_{i\in D_f}\nabla\ell_i(w_D(b))$ and
$$\frac{\partial u}{\partial b}=\Big(\sum_{i\in D_f}\nabla^2\ell_i\Big)H_D^{-1},\qquad\mathrm{rank}\le k(C-1),\qquad\Big\|\frac{\partial u}{\partial b}\Big\|_{op}\le\frac{k}{2\Lambda},$$
and its range lies in the span of the forget samples' features (corrected: it need not vanish on directions orthogonal to them, because $H_D^{-1}$ mixes directions). The $\frac knI$ term of the rescaled version — the source of the Jacobian gap — is absent.

**Proof.** $\nabla L_b(w_D;D_R)=\nabla L_b(w_D;D)-\sum_{D_f}\nabla\ell_i=-\sum_{D_f}\nabla\ell_i$ since the regulariser and $b$ are the same in both objectives.
Differentiate using $\partial w_D/\partial b=-H_D^{-1}$. Each $\nabla^2\ell_i=x_ix_i^\top\otimes A_i$ has rank $\le C-1$ (Lemma 1: $A_i\mathbf 1=0$) and norm $\le\frac12$;
$H_D\succeq\Lambda I$. ∎

**Price.** The retrained model now has a stronger effective regulariser ($\Lambda/|D_R|>\lambda$), so the two models differ more:
$\sum_{D}\nabla\ell_i(w_D)=-(b+\Lambda w_D)$, the forget gradients have mean $\approx-\lambda w$ instead of $-b/n$, and for a random forget set
$$\varepsilon_0\approx\frac c\sigma\sqrt{k\,m_2^\ell+k^2\lambda^2\|w\|^2}\qquad(m_2^\ell=\tfrac1n\textstyle\sum\|\nabla\ell_i\|^2).$$
Unlike Remark 3 there is no $\sigma$-independent floor ($\varepsilon_0\propto1/\sigma$), but the second term is larger at small σ.
Check (`cu-op-fix-mnist`, σ=10, $k=5400$): predicted 68 (λ=1e-3) and 216 (λ=1e-2); measured 68.4 and 216. At σ=30, λ=1e-3: 23.4 against 43.8 with the
rescaled regulariser. Newton passes to $\varepsilon=1$: 3 / 8 / 11 / 19 (λ=1e-3) and 5 / 5 / 7 / 11 (λ=1e-2) for $k=10/54/540/5400$ — at most 4 more than before.
Jacobian check (`analysis/theory/fixedreg_audit_local.py`; digits, $n=1500$, $p=650$, $A=\partial u/\partial b$ by regression over 2000 draws):

| λ, k | rescaled: $\|A\|_F$ (prediction $\frac kn\sqrt p$) | significant singular values | fixed: $\|A\|_F$ | significant singular values (bound $k(C-1)$) |
|---|---|---|---|---|
| 1e-2, 15 | 0.258 (0.255) | 650 | 0.050 | 48 (135) |
| 1e-2, 150 | 2.551 (2.550) | 650 | 0.330 | 68 (1350) |
| 1e-3, 15 | 0.339 (0.255) | 66 | 0.229 | 28 (135) |
| 1e-3, 150 | 2.625 (2.550) | 650 | 0.847 | 111 (1350) |

The $\frac knI$ term is present with the rescaled regulariser and absent with the fixed one, as the proposition says. MNIST scale (`cu-opaudit5-mnist`, $n=6000$, $p=7850$): random part of the residual with no removal 0.26 / 0.67 (fixed) against 4.44 / 14.78 (rescaled) for $k=30/100$ at λ=1e-2, and 1.29 against 4.61 at λ=1e-3 ($k=30$).

*(Inherits the status of Theorem 9; the valid version is the sequential remark under Theorem 10.)*
**Corollary (sequential requests).** Let requests $D_f^{(1)},D_f^{(2)},\dots$ arrive one after another, with $D_R^{(j)}$ the data remaining after the $j$-th, and let the
procedure output $\tilde w_j$ with $\|\nabla L_b(\tilde w_j;D_R^{(j)})\|\le\varepsilon'$ (measured on the current retain set), using any warm start. Then for every $j$,
$\tilde w_j$ is $(c\varepsilon'/\sigma,\delta)$-indistinguishable from $\arg\min L_b(\cdot;D_R^{(j)})$.

**Proof.** Theorem 9 uses only the final condition on the current retain set; how $\tilde w_j$ was reached (including through $\tilde w_{j-1}$) is irrelevant. ∎

So measuring the gradient, rather than bounding it as in Guo et al.'s Newton-step analysis, means no residual budget accumulates and no forced retraining is
needed; the price is one extra pass per request. What the corollary does not give is a joint guarantee for an observer who sees the whole sequence
$\tilde w_1,\tilde w_2,\dots$ and for requests chosen adaptively from earlier outputs — the same limitation as every certificate in this document.

*Experiment:* `job_op` (`cu-op-mnist`, `cu-op-tl`), Finding 31; sequential: `job_opseq` (`cu-opseq-mnist`).

## 7d. Corollary — how both certificates scale with the dataset size $n$

Fix the model class, $\lambda$, and a forget fraction $f=k/n$; assume $m_2$ and $\|w\|$ are roughly stable in $n$ (they are properties of the population).

**Paper-style certificate (Theorems 3–4).** $\Delta_{dd}\approx\frac{\sqrt{k\,m_2}}{\lambda n}=\frac1\lambda\sqrt{\frac{f\,m_2}{n}}$, so
$K\approx\frac{\ln(\Delta/(s\sqrt{2\rho}))}{\ln(1/c)}$ falls by $\frac{\ln 2}{2\ln(1/c)}$ steps per doubling of $n$ at fixed $f$ (87 steps at λ=1e-3, 9 at λ=1e-2), and by twice that
at a fixed number of deletions $k$ ($\Delta\propto\sqrt k/n$). GD retraining does not get cheaper in steps with $n$, so the ratio certificate/retraining improves slowly
(logarithmically) with more data.

**Final-gradient certificate (Theorem 9).** At a fixed relative perturbation $s_{OP}=\frac{\sigma\sqrt p}{\lambda n\|w\|}$ the absolute level is $\sigma=s_{OP}\lambda n\|w\|/\sqrt p\propto n$.
Remark 3 then gives $\varepsilon_0\approx c\sqrt{\frac{k\,m_2\,p}{s_{OP}^2\lambda^2n^2\|w\|^2}+\frac{k^2p}{n^2}}=c\,\frac{\sqrt p}{n}\sqrt{\frac{k\,m_2}{s_{OP}^2\lambda^2\|w\|^2}+k^2}$:
- fixed $k$: $\varepsilon_0\propto1/n$ — with enough data a fixed-size request needs no removal at all;
- fixed fraction $f$: the second term $c\,f\sqrt p$ is independent of $n$ and the first is $\propto1/\sqrt n$, so $\varepsilon_0\to c\,f\sqrt p$ (43 for $f=10\%$, $p=7850$): large
  fractions always need work, whatever $n$.

*Experiment:* `job_nscale` (`cu-nscale-mnist`, `cu-nscale-tl`): subsets $n=3000\ldots54000$, $s=s_{OP}=0.3$.

## 9b. Proposition 5 — chance accuracy is not erasure: what clipping hides and what noise removes

**(a) Clipping alone hides, it does not erase.** Let $x\ne0$ be the trained weights and $\hat x=\min(1,C_0/\|x\|)\,x$. Then $\hat x=\gamma x$ with $\gamma>0$, so
$x=\gamma^{-1}\hat x$: an attacker who knows (or searches over) the single scalar $\gamma$ recovers the model exactly. The released network can nevertheless
be at chance, because with biases a multi-layer network is not homogeneous: for $f(h)=W_2\,\mathrm{relu}(W_1h+b_1)+b_2$, scaling all parameters by $\gamma$ gives
$\gamma^2W_2\,\mathrm{relu}(W_1h+b_1)+\gamma b_2$, and as $\gamma\to0$ the argmax is that of the constant $b_2$.

**(b) With noise, every attack on the weights is bounded.** Let the certificate hold for all start points with budget $\rho$ (condition $(*)$ of Theorem 6), and divide
the noise by $\kappa\ge1$. Every Gaussian term of the bound scales as $1/\sigma^2$, so the budget becomes $\rho_\kappa=\kappa^2\rho$. For any attack $\phi$ with values in $[0,1]$
that acts on the released weights — rescaling, probing hidden activations, relearning, with any auxiliary data independent of the noise —
$$\big|\mathbb E\phi(U_\kappa(x_1))-\mathbb E\phi(U_\kappa(x_2))\big|\le\min\!\big(1,\kappa\sqrt{\rho/2}\big).$$
**Proof.** Post-processing plus Pinsker, as in Theorem 6(3), with $\rho$ replaced by $\kappa^2\rho$. ∎

So the guarantee limits hidden information, not just visible accuracy; but at the paper's implemented $\rho=1$ the bound is already 0.71, and it is vacuous from
$\kappa\ge\sqrt2$. Beyond that only measurement can say whether something is hidden.
*Check of (a)* (`analysis/theory/scale_bias_local.py`; digits, 64-64-10 ReLU net, 5 seeds): accuracy at $\gamma=1/0.1/0.01/0.001$ is 0.973 / 0.964 / 0.584 / 0.163 with biases and
0.973 at every $\gamma$ for a network trained without biases, as the formula says ($b_1=b_2=0$: scores scale by $\gamma^2$, the argmax is unchanged).

**Proposition 6 (how much of the model is left: the cosine law).** GradClip with weight decay: $w_{t+1}=aw_t-\gamma g_t+\sigma\xi_t$, $a=1-\gamma\lambda$, $\|g_t\|\le C_1$,
$\|w_0\|=C_0$. Then $w_T=a^Tw_0+Z-R$ with $Z\sim N(0,\sigma^2S\,I_p)$, $S=\sum_{j<T}a^{2j}$, $\|R\|\le\gamma C_1\sum_{j<T}a^j$. Neglecting $R$, with
$s=\frac{a^TC_0}{\sigma\sqrt{pS}}$,
$$\cos(w_T,w_0)=\frac{s}{\sqrt{1+s^2}}+O(p^{-1/2}).$$
**Proof.** Unroll the recursion. $\langle w_T,w_0\rangle=a^TC_0^2+\langle Z,w_0\rangle$, the last term $N(0,\sigma^2SC_0^2)$; $\|w_T\|^2=a^{2T}C_0^2+2a^T\langle Z,w_0\rangle+\|Z\|^2$ and
$\|Z\|^2=\sigma^2Sp(1+O(p^{-1/2}))$. Divide. ∎ (The noise is added after the gradient is computed, so $R$ depends on earlier noise; only its norm is used.)
**Corollary (no hyper-parameters keep the model).** Let GradClip be certified by shift reduction with budget $\rho$, i.e. $\rho=\frac{B^2}{2\sigma^2S}$ with
$B=2a^TC_0+2\gamma C_1\sum_{j<T}a^j$ (the accountant of the released code). Then, for every $T,\gamma,\lambda,C_0,C_1$,
$$s=\frac{a^TC_0}{\sigma\sqrt{pS}}\le\sqrt{\frac{\rho}{2p}} .$$
*Proof.* $B\ge2a^TC_0$ gives $a^TC_0/(\sigma\sqrt S)\le\sqrt{\rho/2}$; divide by $\sqrt p$. ∎
So tuning can lower the noise *per step* but not the accumulated noise relative to what is left of the model. For $\lambda=0$ this reads: total noise
$\sigma\sqrt T=\frac{2C_0+2\gamma C_1T}{\sqrt{2\rho}}$, which is smallest for the fewest steps — the paper's optimum $T^*=C_0/(\gamma C_1)$ minimises $\sigma$ per step and doubles
the total. Values at ρ=1, bound / actual $s_0$: 784-5-10: 0.0112 / 0.0056–0.0062; 784-100-10: 0.0025 / 0.0013–0.0014; CIFAR-10 features: 0.0053 / 0.0026–0.0027.
At a true ε=1 (ρ=0.0306) the bounds are 5.7× smaller.

Dividing the noise by $\kappa$ multiplies $s$ by $\kappa$. This is an approximation when $R$ is not small against the other terms; here it is checked numerically.

*Experiment:* `job_hidden` (`cu-hidden-mnist`, `cu-hidden-tl`): forget set = a whole class, GradClip with noise divided by $\kappa\in\{1,\dots,10^4,\infty\}$, three attacks.

## 9c. Proposition 7 — last-layer unlearning is only as good as the features

A released model is $(\phi,h)$: features $\phi$ and head $h$. Let $\phi_D$ be trained on $D$ and kept, and let the head be unlearned by a procedure that is
$(\varepsilon,\delta)$-certified *for fixed features* against head retraining on $D_R$. Let $(\phi_R,h_R)$ be full retraining on $D_R$.
**(a)** If the law of $\phi$ does not depend on $D_f$ (public pre-training), the released pair is $(\varepsilon,\delta)$-certified against full retraining with the same $\phi$.
**(b)** Otherwise, for any certificate $(\varepsilon',\delta')$ of the released pair against full retraining and any test $E$ on the features,
$\Pr[\phi_D\in E]\le e^{\varepsilon'}\Pr[\phi_R\in E]+\delta'$: the pair can be no better certified than the features alone, however the head is treated.
**Proof.** (a) The head guarantee holds for every fixed $\phi$; integrate it over the common law of $\phi$. (b) Apply the definition to $E\times\{\text{all heads}\}$. ∎

So even a perfect head ($h$ retrained exactly, $\varepsilon=0$) gives no guarantee if the features saw $D_f$. How large the leak is in practice is an empirical question:
**Corollary (any kept block).** The same argument applies to any subset $B$ of the layers that is released unchanged: the certificate of the whole model is no better
than that of $B$ alone. So a certified method must touch (retrain or add noise to) every layer that was trained on $D_f$.

*Experiment:* `job_lira` with `head` (`cu-lirahead-tl`, `cu-lirahead-mnist`). Result (Finding 40): 90–120% of the attack's
excess AUC survives a perfectly retrained head on four networks. Redoing the first layer removes
all of it on CIFAR-10 features and about 60% on CIFAR-100 (`cu-liralayer-tl`); a head kept from training on $D_f$ still leaks on CIFAR-100, as the corollary allows.

## 8. Numerical checks

### Theorem 6 (trained vs untrained start), from existing runs
The experiments used the paper's implemented noise, i.e. $\rho=1$, so the applicable bound on any accuracy gap is $\sqrt{1/2}=0.71$.

| quantity | measured \|trained − untrained\| | bound |
|---|---|---|
| validation accuracy right after $U$ (`cu-noise-sweep`, `cu-noise-sweep-tl`; CIFAR-10, MNIST, CIFAR-100 feats; 3 seeds) | ≤ 0.012 (both at chance) | 0.71 |
| final test accuracy after the full budget (Finding 4, all methods and datasets) | ≤ 0.062 (MNIST B=1), otherwise ≤ 0.023 | 0.71 |

The theorem holds with a large margin: the model is destroyed far more thoroughly than the certificate requires. The same sweep explains why —
shrinking the noise by up to 10⁴ (certified $\rho$ up to 10⁸, bound vacuous) still leaves the after-$U$ accuracy at chance and the gap ≤ 0.017:
the $C_0$ clip alone drives the outputs to chance (Finding 8). Corrected by Finding 37: at low noise the model is *hidden*, not erased — undoing the
scale recovers it. So chance accuracy at reduced noise is no evidence for erasure; Theorem 6 covers the weights, and only at the certified noise.

### Theorem 1 and Proposition 1, exact in one dimension (`analysis/theory/thm1_exact_1d.py`)
In 1-D the law of $X_K$ can be propagated on a grid (6001 points), so $D_\alpha$ is computed to quadrature accuracy — no sampling.
Ratio = exact $D_\alpha$ / bound of Theorem 1, at $\alpha\to1$ / 2 / 8.

| objective ($\sigma=0.3$, $\Delta=1$) | K=1 | K=2 | K=5 | K=10 |
|---|---|---|---|---|
| quadratic $\frac\lambda2w^2$, $\lambda=0.05$ (Prop. 1) | 1.000 / 1.000 / 0.999 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| logistic, 70/30 labels, $\lambda=0.05$, start pair near the optimum | 0.315 / 0.315 / 0.315 | 0.238 / 0.259 / 0.285 | 0.037 / 0.037 / 0.034 | 0.001 / 0.001 / 0.001 |
| same, start pair on the flat side ($w=4,3$) | 0.584 / 0.584 / 0.584 | 0.233 / 0.205 / 0.127 | 0.043 / 0.043 / 0.044 | 0.002 / 0.002 / 0.002 |
| logistic, 95/5 labels, $\lambda=0.01$ | 0.181 / 0.181 / 0.181 | – | 0.001 / 0.001 / 0.002 | – |

- The bound is never violated, and it is attained (ratio 1.000) by the quadratic: Proposition 1.
- For the logistic loss the true divergence falls much faster than the bound, because the curvature along the direction of $w-w'$ is
  $\lambda+p(1-p)\gg\lambda$, so the real contraction factor is far below $c$. Theorem 1 is tight only for directions whose curvature is $\approx\lambda$.
  Whether $w_D-w_R$ lies in such directions for real data is what `cu-proof-*` measures ($K_{lo}$, $K_{hi}$ vs $K_{oracle}$).

### Theorems 1–5 (`cu-proof-all`, `cu-proof-mnist`)
MNIST (`cu-proof-mnist`, 3 seeds × 2 λ × 2 noise levels × 5 forget sizes × random / one-class forget sets; 0 errors):

| statement | prediction | measured |
|---|---|---|
| Thm 2(c) identity for $\nabla F_{D_R}(w_D)$ | exact | max error $5.5\times10^{-17}$ (float64 round-off) |
| Thm 2(b) $\|w_D-w_R\|\le\|\nabla F_{D_R}(w_D)\|/\lambda$ | ratio ≤ 1 | 0.49–0.83 (random), 0.12–0.69 (one class); never above 1 |
| Thm 3, random sets: $\mathbb E\|\bar v_S\|^2$ over 1000 draws, $k=1..5400$ | formula | empirical / formula = 0.994–1.009 |
| Thm 3, one-class sets, $k=1..540$ | formula | 0.974–1.015; tends to $\|\mu_c\|^2$ (0.042 at λ=1e-3, 0.226 at λ=1e-2) instead of 0 |
| Lemma 2: $\max_t\|T^t(w_D)-T^t(w_R)\|/(c^t\|w_D-w_R\|)$ | ≤ 1 | 0.944–0.9985 |

Second moments: $m_2=0.283$ (λ=1e-3), 0.641 (λ=1e-2); so RMS $\Delta_{dd}=\sqrt{k\,m_2}/(\lambda n)=0.0099\sqrt k$ at λ=1e-3 — Finding 24 measured 0.0092, 0.069, 0.236, 0.75
for $k=1,54,540,5400$ (prediction 0.0099, 0.072, 0.230, 0.76).

**How tight is Theorem 1 on real data?** Noiseless decay of the gap, $\|T^t(w_D)-T^t(w_R)\|/\|w_D-w_R\|$, λ=1e-3, random forget sets:

| t | 10 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|
| measured | 0.944 | 0.760 | 0.588 | 0.362 | 0.093 | 0.0107 |
| $c^t$ (Lemma 2) | 0.961 | 0.819 | 0.671 | 0.450 | 0.136 | 0.0185 |

The gap decays at almost the worst-case rate: after an initial transient, the per-step factor is 0.9957 against $c=0.9960$. So $w_D-w_R$ lies almost
entirely in directions of curvature $\approx\lambda$ (as expected from $w_D-w_R\approx H^{-1}\nabla F_{D_R}(w_D)$: $H^{-1}$ amplifies flat directions).
Consequently the lower end of the local-quadratic interval is close to the certified count: $K_{lo}/K_{oracle}=0.82$–$0.95$ for random sets
(e.g. 1164 vs 1311 at 10%), 0.63–0.85 for one-class sets. **Theorem 1 loses at most ~5–20% of the steps on real data (up to 37% for one-class sets); the cost of the
certificate is not an artefact of the analysis.**

CIFAR-10 / CIFAR-100 ResNet-18 features (`cu-proof-all`, 3 seeds, 0 errors) — the same checks:

| statement | CIFAR-10 feats | CIFAR-100 feats |
|---|---|---|
| Thm 2(c) identity, max error | $5.4\times10^{-17}$ | $1.8\times10^{-17}$ |
| Thm 2(b) ratio (≤ 1), random / one class | 0.42–0.58 / 0.06–0.55 | 0.56–0.79 / 0.41–0.82 |
| Thm 3 empirical / formula, random sets | 0.992–1.011 | 1.000–1.002 |
| Thm 3, one-class sets | 0.987–1.000 | 1.000 |
| Lemma 2 contraction ratio (≤ 1) | 0.925–0.9990 | 0.987–0.9990 |
| $m_2$ (λ=1e-3 / 1e-2) | 0.446 / 0.790 | 0.966 / 0.987 |
| gap decay at $t=500$ vs $c^{500}=0.136$ (λ=1e-3, random) | 0.105 | 0.121 |
| $K_{lo}/K_{oracle}$, random sets | 0.88–1.00 | 0.84–0.96 |

Same picture as MNIST: no statement is violated, the cancellation formula is exact to 1%, and the gap decays at nearly the worst-case rate, so the
contraction analysis loses at most ~5–16% of the steps for random forget sets. (On CIFAR-100 the per-sample gradients are almost all of norm ≈ 1,
$m_2=0.97$, because a 48%-accurate linear head is far from fitting any sample.)

### Lemma 3, random counterexample search (`analysis/theory/lemma3_check.py`)
200,000 random $(z,\eta,u)$ with $C\in\{2,3,5,10,100\}$, logit scales 0.3–10, step sizes 0.01–3, including two-coordinate directions: **0 violations**.
The largest observed $\ln(\psi(0)/\psi(1))/\|\eta\|$ is 1.4142, so the constant $\sqrt2$ in the lemma is attained and cannot be improved.
(A first run that formed $u^\top(\mathrm{diag}(p)-pp^\top)u$ directly showed 192 spurious "violations" from cancellation when $p$ is nearly one-hot; computing
it as $\mathrm{Var}_p(u)=\sum_cp_c(u_c-\bar u)^2$ removes them.)

### Theorem 8 (curvature-aware bound), `cu-sc-mnist`, 3 seeds × 4 settings × 9 forget sets
**0 violations** ($\|w_D-w_R\|\le\Delta_{sc}$ in all cases: 54 forget sets at two noise levels). Ratio true shift / bound:

| forget set | Theorem 8 | Theorem 2(b) | $\phi$ at the final iterate | iterations |
|---|---|---|---|---|
| random, $k=1..5400$, λ=1e-3 | 0.78–0.81 | 0.46–0.53 | 1.00–0.72 | 2–3 |
| random, λ=1e-2 | 0.87–0.89 | 0.66–0.72 | 1.00–0.94 | 1–2 |
| one class, $k=1..540$, λ=1e-3 | 0.77–0.35 | 0.42–0.12 | 1.00–0.64 | 2–6 |
| one class, λ=1e-2 | 0.85–0.61 | 0.65–0.37 | 1.00–0.82 | 1–3 |

As predicted after the theorem: the gain is largest when the gradient has weight in steep directions (one-class sets, bound 2.6–3.3× smaller for $k=10$–$54$)
and fades when the shift is large enough for $\phi$ to decay. Step counts: Finding 30.

### Corollaries to Theorem 8 (truncated solve, subsampled Hessian), `cu-sc2-mnist`
0 violations in 341 evaluations (3 seeds × 2 λ × 4 forget sizes × 4 subsample fractions × up to 7 truncation points). Bound / true shift, λ=1e-3:

| CG iterations (full Hessian) | 2 | 5 | 10 | converged (~43) |
|---|---|---|---|---|
| $k=54$ | 1.84 | 1.28 | 1.23 | 1.23 |
| $k=5400$ | 1.63 | 1.32 | 1.31 | 1.31 |

Subsample fraction 1 / 0.1 / 0.02 / 0.005 (converged): 1.23 / 1.60 / 1.76 / 1.82 at $k=54$ (Theorem 2(b): 1.85). In these runs (not in general) the truncated bound decreases monotonically to the
converged value and is valid at every iteration; the subsampled bound interpolates between Theorem 8 and Theorem 2(b), as the corollary says.

### Theorem 1 / Proposition 2, Monte-Carlo audit on real data (`cu-lvaudit-a`, 3 seeds, 2000 + 2000 runs per setting)
Measured $\hat\rho/\rho_{bound}$ at $K/K_{cert}=\tfrac14,\tfrac12,\tfrac34,1$ (MNIST subset $n=6000$, λ=1e-2): 0.86 / 0.76 / 0.75 / 0.65 ($k=1$, $s=0.03$);
0.74 / 0.62 / 0.54 / 0.43 ($k=60$, $s=0.03$); 0.83 / 0.77 / 0.69 / 0.68 ($k=60$, $s=0.3$); 0.83 / 0.74 / 0.68 / 0.50 ($k=600$, $s=0.3$).
Never above 1 (standard error of $\hat\mu$: 0.032); projections Gaussian (skewness within ±0.05, kurtosis 2.89–3.03). Details: Finding 28.

### Theorem 9 (final-gradient certificate), `cu-op-mnist`, 3 seeds
Passes to $\varepsilon=1$ at σ=10, 10% deleted: GD 932 / 98, L-BFGS 25 / 14, Newton-CG 15 / 7 (λ=1e-3 / 1e-2); retraining from zero with the same optimiser:
1504 / 163, 42 / 19, 48 / 17. Every run ends with the certified gradient norm below the threshold and the retrained model's accuracy.
Remark 3 ($\varepsilon_0$ with no removal): predicted 1.24 / 2.9 / 10.0 / 51, measured 1.21 / 2.84 / 10.7 / 50.7. Details: Finding 31.

### Lemma 2 outside its hypotheses: non-convex networks (`cu-local-mnist`)
Lemma 2 needs strong convexity. On the paper's 784-5-10 network trained with weight decay 5e-4, the measured gap ratio after 3000 GD steps is
1.32 [0.66, 2.11] ($k=1$), 1.21 ($k=54$), 0.95 ($k=5400$) against the convex prediction 0.86; on a 784-100-10 network 1.75, 1.67, 1.14. So the
contraction hypothesis of Theorems 1–8 fails there and they do not apply. Details: Finding 33.

### Corollary to Theorem 9 (sequential requests), `cu-opseq-mnist`, 2 seeds per setting
40 successive requests (54 random, 54 one-class, or 540 random samples each): passes per request 13.0 / 13.0 / 20.1 (λ=1e-3) and 7.1 / 7.7 / 9.6 (λ=1e-2),
with no upward trend; measured $\varepsilon$ after every request ≤ 0.99; accuracy equal to the retrained model's to 4 decimals after 2,160 and 21,600 deletions.

### Corollary 7d (scaling with $n$), `cu-nscale-mnist`, 3 seeds
| quantity ($n$: 3,000 → 54,000, λ=1e-3) | prediction | measured |
|---|---|---|
| $\Delta_{dd}$ at fixed 10% | ×$1/\sqrt{18}=0.236$ | 3.11 → 0.70 (×0.226) |
| $\Delta_{dd}$ at fixed $k=54$ | ×$1/18=0.056$ | 1.26 → 0.072 (×0.057) |
| $K$ per doubling of $n$, fixed 10% | −87 | −86, −80, −99, (−106 over the last ×2.25) |
| $K$ per doubling, fixed $k=54$ | −174 | −147, −203, −156 |
| $\varepsilon_0$ at fixed $k=54$ | ×$1/18$: 72 → 4.0 | 72 → 4.2 |
| $\varepsilon_0$ at fixed 10% | → floor $c f\sqrt p=43$ | 167, 123, 95, 70, 57 |
| GD retraining steps | independent of $n$ | 515, 480, 472, 470, 508 |

### Theorem 9, Monte-Carlo audit in $b$-space (`cu-opaudit-mnist`, `cu-opaudit2-mnist`; 1500 draws of $b$ per run, 51 runs)
No removal, MNIST subset $n=6000$, $p=7850$. "Random part" $=\sqrt{\mathbb E\|u\|^2-\|\bar u\|^2}$; prediction $\frac kn\sigma\sqrt p$ (correction above).

| λ, σ, k | $\|\bar u\|$ | random part: measured / predicted | naive $\mu=\|u\|/\sigma$ | corrected $\mu$ (Prop. 3) | measured $\hat\mu$ along $\bar u$ (shift only) |
|---|---|---|---|---|---|
| 1e-2, 3, 10 | 2.61 | 0.446 / 0.443 | 0.883 | 0.896 | 0.870 |
| 1e-2, 10, 10 | 2.61 | 1.485 / 1.477 | 0.300 | 0.335 | 0.268 |
| 1e-2, 10, 30 | 4.87 | 4.437 / 4.430 | 0.659 | 0.794 | 0.465 |
| 1e-2, 10, 100 | 8.40 | 14.777 / 14.767 | 1.700 | 2.252 | 0.808 |
| 1e-3, 10, 30 | 2.97 | 4.609 / 4.430 | 0.549 | 0.717 | 0.286 |
| 1e-3, 30, 30 | 3.51 | 13.63 / 13.29 | 0.469 | 0.653 | 0.110 |

The $b$-proportional component is there, with the predicted size to 3 digits at λ=1e-2. The shift along $\bar u$ alone ($\hat\mu$) is well below the naive value — a
one-dimensional mean test cannot see the rescaling — so the empirical lower bounds on $\varepsilon$ (0.09–1.66 against naive claims 1.4–8.6) are consistent with either
accounting; it is the measured structure of $u$, not the threshold test, that shows the naive value is not an upper bound.

### Proposition 5 (hidden information), `cu-hidden-mnist`, 3 seeds × 3 noise draws
(a) Clip only: accuracy 0.10 as released, 0.895 after multiplying by one constant (trained model: 0.895); wide network 0.11 → 0.976 (0.977).
(b) κ=1: largest gap between starts over all attacks 0.004 (overall accuracy), 0.03 (class-0 recall); bound 0.71. Gaps become clear at κ ≥ 30 and reach
0.78 (rescaled accuracy, trained vs untrained) at κ=1000, where the bound is vacuous.

### Proposition 6 (cosine law), `cu-hidden-mnist`, `cu-hidden-tl`
Six configurations × 8 noise levels, no fitted parameter: largest |measured − predicted| = 0.008. Example (784-5-10, B=1, $s_0=0.0056$), κ = 10 / 30 / 100 / 300 / 1000:
measured 0.057 / 0.167 / 0.488 / 0.859 / 0.984, predicted 0.056 / 0.166 / 0.488 / 0.859 / 0.984.

### Theorem 10 (any optimiser + fresh output noise), `cu-fresh-mnist`, `analysis/theory/fresh_noise_local.py`
Digits: $\|\tilde w-w_R^*\|\le\tau/\lambda$ asserted in all 72 solves (3 optimisers, warm and cold starts), never violated. MNIST, 10% deleted, noise level 0.1: Newton 17 / 7 passes
(λ=1e-3 / 1e-2), accuracy 0.8803 / 0.8078 with noise against 0.8806 / 0.8078 without.

### Theorem 7 (minibatch), `cu-sgd-mnist`, 3 seeds
The theorem fixes $K$ independently of $b$; the experiment checks what it leaves open (accuracy, and the retraining baseline at the same $b$).
MNIST, λ=1e-3, $s=0.03$, 10% deleted, $K=1475$ for every $b$:

| b | full | 4096 | 512 | 64 | 8 |
|---|---|---|---|---|---|
| accuracy after $K$ noisy steps (retrained: 0.881) | 0.881 | 0.880 | 0.880 | 0.880 | 0.863 |
| cost of the certificate, epochs ($Kb/n$) | 1475 | 124 | 15.5 | 1.9 | 0.24 |
| SGD retraining from zero, steps to the same accuracy | 506 | 513 | 483 | 499 | 278 |

Accuracy is unaffected down to $b=64$; retraining needs the same number of steps at every $b\ge64$, so both costs scale by $b/n$ and the ratio
$K/K_{retrain}\approx2.9$ is the same as in the full-batch case. Full table: Finding 27.

## 9. Theorem 6 — an assumption-free certificate cannot keep the model (Findings 2, 2b, 4, 17)

This is the non-convex side: it formalises why the paper's unlearning step behaves like a re-initialisation.

**Setting.** $U$ is any randomised map that takes a model $\hat x$ in a set $B$ (the paper: the $C_0$-ball after model clipping) and the retain data,
and outputs a model. Suppose its certificate is *assumption-free*: it is proved for every training algorithm, i.e. for every pair of start points,
$$D_\alpha\big(U(x_1)\,\|\,U(x_2)\big)\le\alpha\rho\qquad\forall x_1,x_2\in B,\ \forall\alpha>1.\tag{$*$}$$
(This is what both of the paper's proofs establish: the supremum over $x_1,x_2$ in their Thm 4.2 and the $2C_0$ starting shift in Thm A.9.
It is also necessary: take $\mathcal A(D)=x_1$ if a fixed record $z^*\in D$, else $x_2$; certifying this $\mathcal A$ is exactly $(*)$ for the pair $x_1,x_2$.)

**Claim.** Let $\hat X$ be any random model in $B$ (any prior, e.g. the trained model over training randomness) and $Y=U(\hat X)$. Then
1. $I(\hat X;Y)\le\rho$ nats.
2. For any $x_1,x_2\in B$: $\mathrm{TV}(U(x_1),U(x_2))\le\sqrt{\rho/2}$.
3. For any statistic $\phi$ of the output with values in $[0,1]$ (test accuracy, accuracy after any further training on retain data, a membership test, …):
   $\big|\mathbb E\,\phi(U(x_{\text{trained}}))-\mathbb E\,\phi(U(x_0))\big|\le\sqrt{\rho/2}$ for **every** $x_0\in B$ — in particular for an untrained network clipped to $B$.

**Proof.** Letting $\alpha\to1$ in $(*)$ gives $\mathrm{KL}(U(x_1)\|U(x_2))\le\rho$. Let $P_x$ be the law of $U(x)$ and $\bar P=\mathbb E_{x'\sim\hat X}P_{x'}$ the marginal of $Y$.
$I(\hat X;Y)=\mathbb E_x\,\mathrm{KL}(P_x\|\bar P)\le\mathbb E_x\mathbb E_{x'}\mathrm{KL}(P_x\|P_{x'})\le\rho$, by convexity of KL in its second argument (Jensen).
(2) is Pinsker's inequality. (3): $|\mathbb E_P\phi-\mathbb E_Q\phi|\le\mathrm{TV}(P,Q)$ for $\phi\in[0,1]$; further training on the retain data is
post-processing that does not depend on $\hat x$, so it can be absorbed into $\phi$ (data-processing inequality). ∎

**Numbers** (for certificates obtained through $\rho$-zCDP as in $(*)$; $(1,10^{-5})$-DP alone does not imply $\rho=0.0306$)**.** At a true $(1,10^{-5})$ certificate, $\rho=0.0306$: at most **0.03 nats (0.044 bits)** of the trained model survive, and the expected test
accuracy after unlearning — at every compute budget — is within **0.124** of what the same procedure gives from an untrained start.
At the paper's implemented $\rho=1$: 1 nat, and the bound in (3) is 0.71.

**Scope and tightness.** "Assumption-free" means exactly $(*)$: the bound holds for every pair of start points in $B$, equivalently for every training algorithm with outputs in $B$ (a worst case over
algorithms, for a fixed retain set; nothing is assumed about the data distribution). "Erased" means $I(\hat X;Y)\le\rho$ for every prior on the trained model. Order of magnitude is attained: for the
Gaussian mechanism on a ball of radius $C_0$, $\rho=2C_0^2/\sigma^2$, and a start uniform on the sphere gives $I\to C_0^2/2\sigma^2=\rho/4$ as $p\to\infty$. So the bound is tight up to a factor
of at most 4; the constant is not claimed to be optimal. The inequality $I\le\rho$ is a one-line consequence of zCDP (Bun & Steinke 2016 for records; here the "record" is the whole model); what
is specific here is reading the paper's certificate as local privacy of the model, and its consequence (3). **Prior work:** Dolgova & Stich (arXiv 2601.05134, Jan 2026, §3.2) already observe that
the worst-case certificate "enforces indistinguishability across all possible initializations, even completely random ones" and derive failure probabilities from it (their Prop. 3.2); they prove no
information bound and run no untrained-start experiment (as far as a summary reading shows). Numerical check of ρ/4: 0.0077 / 0.249 nats at ρ = 0.0306 / 1, p = 50; 0.0073 / 0.247 at p = 4000.

**Consequences.**
- "The unlearned model retains useful information from training" is impossible at the claimed privacy level, for any hyperparameters: the bound does not
  involve the dimension, the clip radius, or the number of steps.
- The only way to keep the model is to replace $(*)$ by a bound on the *actual* distance $\|\mathcal A(D)-\mathcal A(D_R)\|$ — an algorithmic stability
  assumption. Sections 1–7 are the case where such a bound is provable (strong convexity); Findings 7, 13–16, 18 measure why it is not available
  for the paper's non-convex recipe.

*Experiment (already run):* Finding 4 and Finding 17 — the accuracy-vs-budget curves from the trained model, from an untrained start, and from a plain
Gaussian init coincide; Finding 2 — validation accuracy right after $U$ is at chance. Section 8 lists the measured gaps against the 0.124 / 0.71 bounds.

## Check of eq. (11) of Koloskova et al. (Theorem 4.2, Model Clipping), 2026-12-21
Eq. (11) as printed: sigma^2 = 8 C2^2 ln(1.25) / eps^2 * [1 + (1/T)(ln(1.25/delta) - sigma0^2 eps^2 / (8 C0^2))].
Derivation from condition (10) with the classical Gaussian bound theta_eps(Delta/sigma) <= 1.25 exp(-eps^2 sigma^2 / (2 Delta^2)) (valid for eps < 1), Delta = 2C2 per step and 2C0 for the first step:
T (eps^2 sigma^2 / (8 C2^2) - ln 1.25) >= ln(1/delta) + ln 1.25 - eps^2 sigma0^2 / (8 C0^2), i.e.
**sigma^2 >= 8 C2^2 / eps^2 * [ln(1.25) + (1/T)(ln(1.25/delta) - sigma0^2 eps^2 / (8 C0^2))]**.
The printed version multiplies the second term by ln(1.25) = 0.223 as well, so it asks for less noise. Numerical check with the exact theta of (9), C0 = C2 = 1: the printed sigma does not satisfy (10) for T = 1 in all 36
settings tried (eps 0.1–0.99, sigma0 0.01–4, delta = 1e-5; achieved delta up to 1.9e-3), for T = 2 in 21 and T = 3 in 8; from T = 4 on it does (the classical bound is loose). For T = 1 and small sigma0 the release is a single
Gaussian step, so 1.9e-3 is the true delta, not just a bound. The derived version satisfies (10) in every setting tried. Most likely a typesetting slip; it matters only for T <= 3, and the paper's experiments use (10) through the
code, whose Model Clipping accountant we found correct (Finding 2). Check against the newest version of the paper before reporting it.
Addendum: the paper repeats the same expression in its discussion of Model clipping (8 C2^2 ln1.25/eps^2 + 8 C2^2 ln1.25/(T eps^2) [ln(1.25/delta) - sigma0^2 eps^2/(8 C0^2)]), so the extra ln(1.25) on the 1/T term is
consistent in the text, more likely a derivation slip than a typesetting one. Its conclusion (14), minimum noise sigma^2 = 8 C2^2 ln(1.25)/eps^2 as T grows, is unaffected and agrees with the derived form.

## Check of the epsilon range in Theorem 4.1 (Gradient clipping), 2026-12-21
Part 1 (lambda = 0) is stated for eps in (0, 3 log(1/delta)). Counterexample family: T = 1 and gamma C1 -> 0, two starting models at opposite ends of the C0-ball; the release is one Gaussian step with distance 2C0 and sigma from (5),
so distance/sigma = 2 eps / (3 sqrt(log(1/delta))) and the exact Gaussian delta applies. It exceeds the target from eps = 11.0 (delta = 1e-5; 0.95 log(1/delta)), 8.9 (1e-3; 1.29 log), 13.6 (1e-8; 0.74 log); at eps = 20, delta = 1e-5 the
true delta is 4.7e-4. So the range must be about (0, 0.7 log(1/delta)) or smaller; our own proof (section on this formula) covers eps <= log(1/delta)/4. Part 2 (lambda > 0, constant 72) passed every check we ran up to eps = 30.
No effect on the paper's experiments (eps = 1) beyond the separate factor-alpha bug in their accountant.

## Proposition 8 (membership AUC and epsilon), 2026-12-22
Let U be (eps, 0)-unlearning, with any reference algorithm that does not use D_f, and let the forgotten points and the never-seen points be drawn from the same distribution. For any score computed from the released model and a point,
let AUC be the probability that a forgotten point scores above a never-seen one (ties 1/2), over all randomness. Then  AUC <= e^eps / (1 + e^eps), and conversely any measured AUC a > 1/2 forces eps >= ln(a / (1 - a)).
**Proof.** Fix a threshold c. F(c) = P(never-seen point scores above c), T(c) = P(forgotten point does), both under the unlearned model. Under the reference model forgotten and never-seen points are exchangeable (it used neither), so both
events have one common probability G(c). Applying the definition to the event {score(model, x) > c} for each x and averaging gives T <= e^eps G and G <= e^eps F, which would only give e^(2 eps); to get the stated constant compare on one side only:
never-seen points are not in the training set of either model, so take as reference the same procedure applied to a data set in which the forgotten point x is replaced by a never-seen point x'. Swapping x and x' turns "forgotten scores above
never-seen" into its reverse, and the two data sets differ in the forgotten part only, so p = P(s(x) > s(x')) satisfies p <= e^eps (1 - p) (ties split). Hence p <= e^eps/(1+e^eps). QED
**What it needs.** The guarantee must hold between two runs that differ in the forgotten point (both forget it). From the definition with a common reference this costs a factor 2: AUC <= e^(2 eps)/(1 + e^(2 eps)) in general; for clip-and-noise methods the
bound between any two starting models holds directly with eps, so the sharper form applies. With delta: p <= (e^eps + delta)/(1 + e^eps).
Area check of the closed form: 0.62246, 0.73106, 0.88080, 0.99916 at eps = 0.5, 1, 2, 7.08.

## Proposition 9 (price of keeping the old model, for any split of the noise), 2026-12-23
Let the weights be split into orthogonal blocks j = 1..m of sizes p_j. Let d_j bound the distance between the two starting points (original and retrained) in block j, let block j receive N(0, s_j^2 I) in total, in one step or one block after another, and suppose the certificate is the sum
rho = sum_j d_j^2 / (2 s_j^2), D_q <= q rho (Gaussian Renyi divergence, additive over blocks). Let M_j be the distance the block travelled during training. Call block j *kept at level k* if its noise norm satisfies s_j sqrt(p_j) <= k M_j. If all blocks are kept at level k then
$$\rho \;\ge\; \frac{1}{2k^2}\sum_j p_j\Big(\frac{d_j}{M_j}\Big)^2 \;\ge\; \frac{p}{2k^2}\,\min_j\Big(\frac{d_j}{M_j}\Big)^2 .$$
*Proof.* s_j^2 <= k^2 M_j^2 / p_j, insert in rho. ∎
Consequences. (a) Clipping only: two clipped starts can differ by d_j = 2 M_j, so rho >= 2p/k^2; at k = 3 one single weight already costs 0.22 > 0.0306 (the rho of eps = 1). (b) Layer-wise clipping, layer-wise noise and block-by-block injection cannot avoid it: they only move the terms of the sum.
(c) Measured distance (2601.05134): eps = 1 is compatible with a kept model only if d/M <= k sqrt(2*0.0306/p) = 0.74/sqrt(p) (k = 3). (d) The public starting point replaces 0 everywhere (translation), so for a fine-tuned model M and d are measured from the public model.
What is proved is the inequality; "a model kept at level k > 3 is worth no more than an untrained one" is the empirical part (Finding 46), and the statement is about this accounting (noise covering a distance), not about every possible certificate.

## Remark (decay of a low-rank adapter)
W = W_pub + A B. Weight decay with total exponent u = sum_t lr_t wd multiplies A and B by e^{-u} when no gradient acts, so it multiplies the private part A B by e^{-2u}: the adapter goes back to the *public* model, twice as fast as an ordinary weight goes to zero. Decaying only B gives e^{-u}. Tested in round 2a.

## Proposition 10 (a split-blind certificate forgets the kept people too), 2026-12-23
Setting. D = {x_1..x_n}. The first stage of the unlearning method turns the trained model into M = g(w_D, noise) by a rule that does not look at *which* points are to be deleted (clip + noise, shrink + noise, noise on the difference to a public model). It is certified: for every deletion set F of the allowed size, M is (eps, delta)-indistinguishable, one-sided, from M_F, the same rule applied to the model trained without F: P(M in E) <= e^eps P(M_F in E) + delta for every event E.
Let "M knows j" be any event that depends on M and on x_j (for example: the greedy answer to a question about person j is right), and let q_j be its probability for a model trained without j (and without the rest of some allowed F containing j).
**Then for every j, kept or deleted: P(M knows j) <= e^eps q_j + delta.**
*Proof.* Fix j, also a kept one. Choose an allowed F' that contains j. The law of M does not depend on the actual request, so the certificate for F' applies to it. Take E = "knows j". ∎
Reading. With facts drawn at random out of 10 values and a retrained model that can only guess, q_j = 0.1, so at eps = 1 at most 27.2% of the facts about ANY person, kept ones included, survive the first stage; at eps = 0.1, 11.1%. Whatever is known about individuals afterwards was learned again in the second stage. Only knowledge that a model trained without j has as well (q_j large: rules, format) may survive.
So "saving training time on individual facts" and "certified by a split-blind first stage" exclude each other; this is the exact version of what the experiments show (Findings 50b, 62, 63, 67). It does not apply to: (i) a first stage that uses the deletion set or the kept data (gradient steps on the kept data, one Newton step, exact sharding), (ii) uncertified methods, for which only the exchangeability remark holds.
**Remark (no certificate, exchangeable people).** If the people are exchangeable, training treats them symmetrically and g is split-blind, then for a random deletion set the score of a deleted and of a kept person have the same distribution under M. So right after a split-blind cleaning (shrinking) the memory of kept facts, the only possible head start on them, equals the trace of the deleted ones. Check: only-shrink rows of Finding 52 (deleted / kept recall 89/90, 45/41, 21/19, 10/10, 7/9) and Finding 66 (43/43, 9/10, 5/7, 4/6, 4/5).
Related: the argument that worst-case certificates cannot beat retraining in steps (2601.05134, Prop. 3.2) is about training time; the statement here is about knowledge of each single data point. The inequality itself is the usual one behind "differential privacy prevents memorisation"; new is only its use on the *kept* points.
Search note (23 Dec, one web search, abstracts only): no statement of Prop. 10 found. Closest: retain sensitivity (2603.03172) argues that unlearning need not protect the kept data and calibrates noise to the kept set; such a mechanism looks at the split, so it is outside Prop. 10, which explains why that freedom matters. A full literature check is still needed before calling it new.

## Proposition 11 (a memory on public features deletes exactly), 2026-12-24
Let phi be a feature map fixed without the private data (public model, public practice, scaling from public or never-stored people), and let the memory be any function M = S({(phi(x_i), y_i) : i stored}) that does not depend on the order of the rows (ridge regression, kernel ridge with a kernel fixed by the stored rows, nearest neighbours). Let deletion remove the rows of F and apply S again (or any short cut with the same result).
Then the memory after deletion equals the memory that would have been built without F: (0,0)-unlearning, for every F, also for F chosen after seeing the memory. *Proof.* phi(x_i) does not depend on the other rows, so the remaining rows are the same in both cases, and S gets the same set. ∎
Not covered: (i) hyperparameters chosen with the deleted people still in (layer, lambda) unless chosen again; in F77-F84 they were fixed beforehand and the kernel width is recomputed from the stored rows; (ii) what was already released: comparing the versions before and after shows who was deleted; (iii) the base model must never have seen the private data. The fact itself is standard (statistical-query style deletion, Cao & Yang 2015); it is written down to make the conditions explicit.
Literature note (24 Dec) on Prop. 10: Huang and Canonne, "Tight Bounds for Machine Unlearning via Differential Privacy" (2309.00886), study unlearning algorithms that keep no side information about the training set and show that for them unlearning and differential privacy go hand in hand, with tight limits on how many points can be deleted (convex losses); Sekhari et al. (2103.03279) separate the two notions when side information is allowed. Prop. 10 is in the same spirit: a stage that ignores the request behaves like a private one. It should be presented as a simple consequence that explains our experiments (the kept people are forgotten too), citing these papers, not as a new theorem. Read so far: introduction only.

### Correction to Proposition 10 (25 Dec 2026, after review)
1. **Scope.** The premise "the certified stage does not look at the deletion request" holds for clip + noise applied to the weights (one-shot, shrink + noise), NOT for the paper's main algorithm Gradient Clipping: there every noisy step uses the gradient on the remaining data D_r, so the stage depends on the request. For Gradient Clipping the correct statement is the any-two-starts one: for a fixed D_r and any two starting models x, x' in the ball of radius C0 (an untrained one included), P(M_x in E) <= e^eps P(M_x' in E) + delta for every event E. So the old model is worth at most a factor e^eps over an untrained start on any criterion; knowledge about kept people after the stage is what T noisy steps on D_r teach. This is the remark of Dolgova & Stich already cited in the report (Section 4.1.2).
2. **Sharper number for a blind stage.** If the stage is blind and the guarantee holds between any two starts (clip + noise), let the fact of person j be uniform over m values and p the probability that the model's answer is right. Comparing the worlds "value v" and "value v'" (both contain j; the stage cannot tell them apart beyond e^eps), P_v(answer v) <= e^eps P_v'(answer v) + delta for each of the m-1 other v'. Summing over v' and averaging over v: (m-1) p <= e^eps (1-p) + (m-1) delta, hence
   p <= (e^eps + (m-1) delta) / (e^eps + m - 1).
   For m = 10: 10.9% (eps = 0.1), 23.2% (eps = 1), 45.1% (eps = 2). The earlier 27.2% = e^eps/m + delta is the valid but looser bound obtained from the retrained reference alone (it does not use that the answers' probabilities sum to 1). Same structure as Proposition 8 (m = 2 gives e^eps/(1+e^eps)).
