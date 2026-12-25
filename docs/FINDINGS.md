# Certified Unlearning for Neural Networks (Koloskova, Allouah, Jha, Guerraoui, Koyejo — ICML 2025) — audit & reproduction

Paper: arXiv 2506.06985 / OpenReview 3rWQlV3s1I. Code: stair-lab/certified-unlearning-neural-networks-icml-2025 (copied to `ref/official-code`).
Our reproduction: `image/paper_algorithms_and_baselines.py` (PyTorch port, flax-matched inits, GPU-resident data, same splits/hparams as App. B/C).

## What the paper claims
Noisy fine-tuning on the retain set = stochastic post-processing of the trained model. Two variants:
- **Gradient Clipping (GC, eq. 3)**: clip model to C0, then T steps of `x ← x − γ(clip_C1(g) + λx) + N(0,σ²I)`;
  certified by privacy amplification by iteration (Thm 4.1 / A.9), no smoothness/convexity needed.
- **Model Clipping (MC, eq. 4)**: `x ← clip_C2(x − γ(g + λx)) + N(0,σ²I)`; certified by contraction of the hockey-stick divergence.
Headline: (1, 1e-5)-unlearning with up to 50% compute saving vs retraining (Table 2), better than output perturbation and DP-SGD.

## Finding 1 — the GC accountant in the released code certifies ε≈7, not ε=1  (`analysis/theory/accountant_check.py`)
Thm A.9 gives `D_q(x_T‖x'_T) ≤ q·ρ` (linear in the Rényi order q). The code
(`trainer.unlearn_sigma_t` + `dp_accountant`) sets σ so that ρ = `epsilon_renyi_target` = 1 and then converts to (ε,δ)
using ε_q = 1 **for every q**, minimising over q ∈ [1.001, 1000] → reported ε = 1.004.
Correct conversion with ε_q = q·ρ:

| ρ (= paper's "ε") | reported ε | true ε (RDP→DP, same Balle'20 formula) | optimistic floor (exact Gaussian μ=√(2ρ)) |
|---|---|---|---|
| 0.1 | 0.1 | 1.91 | 1.76 |
| 1   | 1.0 | **7.08** | 6.57 |
| 10  | 10  | 30.1 | 28.4 |

- Every σ in Tables 5/7/12/13 is reproduced *exactly* by the code formula and every one has ρ = 1.000 → true ε ≈ 7.1.
- For a real ε=1 the per-step σ must be **×5.72** larger.
- The printed Thm 4.1(2) requires γλ ∈ (½,1); *no* table row satisfies it (γλ ∈ {0.001 … 0.5}), so the tables rest on Thm A.9 alone.
- Unregularised branch (λ=0) of the code has a further factor-2 error (σ² = Δ²/(4ρT) gives ρ_actual = 2ρ). Unused in the paper's tables.
- MC accountant: uses Balle et al.'s ε' = log(1+(e^ε−1)/δ) form — tighter than the paper's Lemma A.2 and, as far as we can tell, correct.
  Our port reproduces every MC step count in Tables 6/8 exactly.
- Consequence for §5.3: "ours ε=1 vs DP-SGD ε=50" is really ~ε=7 vs ε=50.

## Finding 2 — the unlearning step is a re-initialisation  (`analysis/summary/signal_to_noise.py`, C0 sweep)
Bound on the x̂-component surviving vs norm of injected noise, every paper config: **SNR ≤ 9e-3** (GC/OP/MC, all datasets).
Measured (CIFAR-10, Fig-2 config λ=50, γ=0.01, C1=10):

| C0 | T | val acc right after U (trained start / untrained start) | cos(x_T, x̂) |
|---|---|---|---|
| 0.1 | 1 | 0.09 / 0.06–0.08 | ≈0 |
| 20 | 11 | 0.10 / 0.06–0.12 | ≈0 |
| 1000 (no clipping) | 19 | 0.12 / 0.11–0.12 | ≈0 |

Chance level everywhere, independent of C0: γλ=0.5 halves the weights each step (2^-T), so the *regulariser* — not the
clipping — erases the model. Final accuracy after fine-tuning from a trained vs an untrained start differs by ±0.02 with no
consistent sign (1 seed; 3-seed version in wave2).

## Finding 2b — why erasure is forced: an assumption-free certificate is local DP on the whole model
Not a tuning accident. The theorems hold for *every* training algorithm A, and U only sees (x̂, retain data). Take
A(D) = x₁ if some record z* ∈ D, else x₂ (x₁, x₂ arbitrary). Certifying this A means U(x₁) and U(x₂) are
(ε,δ)-indistinguishable — for all x₁, x₂ in the C0-ball. That is exactly what both proofs establish (the sup over
x₁,x₂ in Thm 4.2; the 2C0 starting shift in Thm A.9). So x̂ ↦ U(x̂) is a *locally private channel whose single
"record" is the entire trained model*, and the Rényi bound at order→1 gives

    I(x̂ ; U(x̂)) ≤ max KL(U(x₁) ‖ U(x₂)) ≤ ρ   (= 1 nat ≈ 1.4 bits at the paper's setting; ≤ ~0.03 nat at a true ε=1)

About one bit of a 20,000-parameter model can survive, whatever the hyperparameters. The paper's reading of Fig. 2
("does not completely erase all prior training … recover the useful information stored in it") cannot be right, and
the untrained-start controls (Finding 4) are the empirical face of this bound. Retaining the model requires what the
paper set out to avoid: an assumption that bounds the *actual* distance ‖A(D) − A(D∖Df)‖ (stability of A) — measured
in Finding 7.

## Finding 3 — empirical audit: real leakage ≈ 0, ~30× slack in the shift bound  (`job_audit`, R=300/side)
Runs of U started from A(D) vs A(D∖Df) (Df = 10% = 4,500 images); best threshold test on the projection onto
(x̂_D − x̂_R), forget-set loss and forget-set accuracy; ε_lb from 95% Clopper–Pearson.

| config | σ | ε_lb (best stat) | coupled shift ‖x_T − x'_T‖ | analysis' worst-case shift |
|---|---|---|---|---|
| GC B=7 (C0=20, T=11) | 0.257 (paper) | 0.00 | 0.0137 | ≈0.42 |
| GC B=7, σ/30 (positive control) | 0.0086 | **2.11** | 0.0137 | |
| GC B=7, σ/300 (positive control) | 0.00086 | **4.39** | 0.0137 | |
| GC B=25 / B=49 | 0.28 | 0.00 / 0.22 | 0.044 / 0.139 | |
| MC B=1 / B=34 | 0.2 / 0.5 | 0.00 / 0.00 | 1e-6 / 0 | |

- The attack has power (positive controls), yet nothing is detectable at the paper's noise.
- Realised shift = 28.1·0.5^11 = 0.0137 exactly: the clipped-start term. The worst-case gradient term Σ(1−γλ)^j·2γC1 ≈ 0.4
  that dominates the certificate contributes ~0 in practice (both chains see the same batch from near-identical noisy states).
- So: the certificate is wrong by ~7× in ε, *and* the true leakage is far below even the correct certificate — because U
  outputs (almost) pure noise.

## Finding 4 — the compute saving is not information carried over: untrained-start controls match
Same pipeline, same hparams (paper tables), but the "original model" is a fresh init that never saw data (c_*).
Test accuracy after the full budget, mean over 3 seeds; Δ = trained start − untrained start.

| dataset | method | Δ over budgets (trained − untrained) |
|---|---|---|
| CIFAR-10 tiny CNN | GradClip | −0.005 … +0.010 (B=7–49) |
| CIFAR-10 | ModelClip | −0.006 … 0.000 |
| CIFAR-10 | OutputPert | −0.004 … +0.010 |
| MNIST 784-5-10 | GradClip | **−0.055** (B=1), then −0.004 … +0.007 |
| MNIST | ModelClip | −0.009 … +0.015 |
| MNIST | OutputPert | **−0.062** (B=1), then −0.008 … +0.023 |
| ResNet-18 feats → 3-layer head, CIFAR-10 | GradClip | −0.006 … +0.013 |
| same, CIFAR-100 | GradClip | −0.013 … +0.010 |

**Paper Table 2, reproduced — with and without a trained model** (CIFAR-10, 3 seeds, epochs to reach target test acc):

| target | retrain (LR 0.06) | GradClip | GradClip, untrained start | ModelClip | ModelClip, untrained start | OutputPert | OutputPert, untrained start |
|---|---|---|---|---|---|---|---|
| 0.364 | 7 | 4 | 4 | 4 | 4 | 4 | 4 |
| 0.417 | 16 | 10 | 10 | 7 | 7 | 10 | 10 |
| 0.469 | 34 | 25 | 25 | 16 | 16 | 16 | 16 |
| 0.495 | 49 | 25 | 49 | 25 | 25 | 25 | 34 |

The ~50% saving over retraining reproduces (paper: "up to 50%") — and the information-free controls get the same saving
in every row except the last. The saving is a property of the post-noise initialisation + fine-tune schedule,
not of anything remembered from x̂.

- Starting from the trained model never helps beyond seed noise. (Withdrawn 2026-12-20: "at the smallest MNIST budget it hurts" — that came from one seed at
  0.685; a rerun at the same σ gives 0.837 trained vs 0.834 untrained.)
- Right after U every method is at chance (val 0.07–0.13) with cos(x_T, x̂) ≈ 0 — for trained and untrained starts alike.
- What *does* move the final accuracy is the post-unlearning weight norm / init scale (σ, λ, C2 set it): e.g. transfer
  CIFAR-100, B=4: GradClip with the paper σ (norm 4.1) → 0.062, with the 5.7× larger *correct* σ (norm 23) → **0.287**.
  The correct certificate can train *faster* than the buggy one there (CIFAR-100, B=4–25). Not in general: on CIFAR-10 the corrected σ does worse in 18 of 24 pairs, so the fix is not free.
- On CIFAR-10 a dip at B=34 (GradClip 0.414; config C1=1, T=93, σ=0.0125) appears identically in its control (0.419):
  hyperparameter/init, not unlearning.

## Finding 5 — the baseline: learning rate explains most of the gap; the rest is the init, not the model (CIFAR-10)
The paper retrains at a fixed post-LR 0.06 while each unlearning method's (λ, C1, γ, C0) is selected per budget from a grid.
Sweeping the fine-tune/retrain peak LR for everything (3 seeds, test accuracy):

| method | LR | B=1 | B=4 | B=10 | B=25 | B=49 |
|---|---|---|---|---|---|---|
| retrain (paper's baseline) | 0.06 | 0.290 | 0.354 | 0.403 | 0.466 | 0.521 |
| retrain | 0.2 | 0.331 | 0.404 | 0.472 | 0.545 | 0.595 |
| retrain | 0.4 | 0.358 | 0.438 | 0.509 | 0.580 | 0.627 |
| GradClip | 0.06 | 0.296 | 0.387 | 0.432 | 0.496 | 0.541 |
| GradClip | 0.2 | 0.358 | 0.435 | 0.491 | 0.559 | 0.606 |
| GradClip | 0.4 | 0.373 | 0.457 | 0.519 | 0.581 | 0.629 |
| **GradClip from an UNTRAINED model (= exact unlearning, ε=0)** | 0.4 | **0.375** | **0.461** | **0.517** | **0.587** | **0.625** |
| ModelClip | 0.06 | 0.295 | 0.401 | 0.452 | 0.503 | 0.542 |
| ModelClip | 0.4 | 0.363 | 0.469 | 0.512 | 0.586 | 0.577 ± 0.054 (unstable) |
| OutputPert | 0.4 | 0.100 | 0.286 | 0.147 | 0.536 | 0.619 |

- LR is the big lever: retrain at LR 0.4 for 10 epochs (0.509) ≈ the paper's retrain for 49 epochs (0.521), and beats every
  certified method run at the paper's LR at every budget. A retrain from a *smaller* default init is worse (rts0.3: 0.608 at B=49).
- At matched LR the certified methods keep a small genuine edge at short budgets (+0.015 / +0.03 / +0.01 at B=1/4/10), a tie
  from B=25. (An earlier draft of this note said tuned retrain wins outright — that compared retrain at LR 0.2 against
  certified methods at LR ≤ 0.1; corrected by `cu-wave4-lr`.)
- That edge is reproduced exactly by the untrained-start control, which never touches the forget data and is therefore
  itself *exact* unlearning. The best method in this benchmark is "retrain from a noise-scaled random init with a high
  LR" — no certificate, no ε.
- Transfer CIFAR-10/100 (paper LR): GradClip is behind even the untuned retrain at every budget (CIFAR-100: 55% at B=16 for
  retrain vs B=34 for GradClip); the rebuttal's "32 vs 34 epochs to 60%" does not reproduce with the table hyperparameters
  (at post-LR 0.06 with one run per budget; not tested at the released configs' LR 0.1 along one 50-epoch run, where our retrain curve passes 60% near epoch 36).

## Finding 6 — the benchmark cannot see unlearning on the paper's small models
Loss-threshold MIA (forget vs test) of the **original, never-unlearned** model: MNIST 0.498, CIFAR-10 tiny CNN 0.509,
forget-acc ≈ test-acc. These 4k/20k-param nets don't memorise, so "unlearned" and "not unlearned" are indistinguishable
there. Only the transfer heads memorise (forget acc 0.95 vs test 0.87; MIA 0.53–0.55); every method brings MIA to 0.50 —
as does the untrained control, trivially.

## Finding 7 — what would it take? Stability of the paper's training recipe (`cu-wave3-stab`, 3 seeds)
Train on D and on D∖Df with IDENTICAL init, batch order and augmentation (forget samples masked out of each batch).
Δ = ‖x_D − x_R‖ is the true sensitivity that an assumption-based (stability) certificate could at best exploit.

| setup (d) | f=0 (GPU nondeterminism) | f=0.1% | f=1% | f=10% |
|---|---|---|---|---|
| CIFAR-10 tiny CNN (20k), Δ/‖x‖ | 0.2% | 1.2% | 3.8% | 10.8% |
| MNIST 784-5-10 (4k) | 0 | 29% | 28% | 35% |
| ResNet feats → head, CIFAR-10 (18k) | 0 | 16% | 23% | 43% |
| same, CIFAR-100 (21k) | 0 | 24% | 23% | 49% |

- SGD on these nets is chaotic: deleting 45 samples moves the weights by 1–30% of their norm; on MNIST / transfer heads
  0.1% moves them almost as far as 10% (independent seeds: ≈140%).
- "Oracle" output perturbation (Gaussian noise calibrated to the measured Δ — not certifiable, a best case):
  at ε=1 accuracy right after noise is at chance in all 12 cells. At ε=10 something survives only for tiny deletions:
  CIFAR-10 f=0.1%: 0.23 after noise → 0.58 after one epoch (retrain needs >49 epochs at LR 0.06 for that);
  MNIST f=0.1%: 0.60 after noise. Transfer heads: erased even at ε=10.
- So isotropic-noise certified unlearning of all weights is hopeless at ε≈1 for d ≳ 10⁴ even with a perfect stability
  bound; it starts to pay around ε≈10 and |Df| ≲ 0.1%.

## Finding 8 — the C0 clip alone destroys a multi-layer network (`cu-noise-sweep-tl`)
(Corrected by Finding 37: the clip destroys the *outputs*; the weights still contain the model up to a scale factor.)
Transfer CIFAR-100, paper config for B=4 (C0=0.01, λ=0.5, γ=1e-3, T=10), σ divided by k:

| σ/k | true ε | cos(x_T, x̂) | val after U | test after 4 epochs (trained / untrained start) |
|---|---|---|---|---|
| 1 (paper) | 7.1 | 0.00 | 0.010 | 0.053 / 0.033 |
| 100 | ~1e4 | 0.24 | 0.010 | 0.010 / 0.010 |
| 10000 | ~1e8 | 0.999 | 0.011 | 0.010 / 0.010 |

Even with essentially no noise the unlearned model is at chance and does not train: Π_C0 rescales x̂ from norm 21.7
to 0.01, and a 3-layer ReLU net is not scale-invariant with biases (weights' path scales as s³, biases as s…s³), so the
function collapses to a constant and gradients vanish. The paper's noise *helps* by re-initialising at a trainable
scale. Since σ ∝ C0 in every theorem, a larger C0 buys nothing (C0 sweep, Finding 2).

Same sweep on the paper's own models (`cu-noise-sweep`, 3 seeds; test acc trained / untrained start):

| setup | σ (ε≈7) | σ/30 (ε≈1.1e3) | σ/10⁴ (ε≈1e8, cos=0.999) |
|---|---|---|---|
| CIFAR-10 B=1 (C0=0.1) | 0.301 / 0.309 | 0.100 / 0.100 | 0.100 / 0.100 |
| CIFAR-10 B=16 (C0=0.1) | 0.437 / 0.433 | 0.231 / 0.231 | 0.100 / 0.100 |
| MNIST B=1 (C0=0.01) | 0.837 / 0.834 | 0.815 / 0.799 | 0.817 / 0.786 |
| MNIST B=4 | 0.879 / 0.879 | 0.884 / 0.882 | 0.883 / 0.882 |

Less noise is *worse* on CIFAR-10 (dead network at chance); the trained start never helps at any ε. On the 2-layer MNIST
net it helps by 1–5 points only at B=1 and ε ≳ 10³. In the paper's hyperparameter regime the method cannot retain the
model at any privacy level — the grid search selected configurations whose only function is to produce a good random init.

## Finding 9 — tighter audit (MNIST GradClip B=1, R=1000/side, 3 seeds, `cu-audit2`)

| σ | corrected certificate ε | exact ε for this model pair (Gaussian, realised shift) | measured ε_lb |
|---|---|---|---|
| paper | 7.1 | 1.9 | 0.44–0.60 |
| ÷2 | 16.5 | 4.2 | 1.1–1.8 |
| ÷3 | 28.0 | 6.8 | 1.9–2.8 |
| ÷5 | 57.3 | 12.6 | 3.3–4.4 |
| ÷10 | 166 | 31.5 | 5.3–5.6 (saturated at R=1000) |

Measured < exact-for-pair < certificate throughout (implementation consistent). For this independently-seeded pair the
exact loss at the paper's σ is ε≈1.9 > 1; not a formal violation (the definition averages over A's randomness), but the
slack between the corrected certificate and reality is only ~4× in ε here — and the *claimed* ε=1 is below the realised value.

## Finding 10 — a model that memorises, 11× larger (`cu-wide`; 224k-param CNN, no augmentation, 2 seeds; not in the paper; superseded by Finding 11 for GradClip)
Original model: test 0.78, forget-set accuracy 0.85, MIA AUC 0.53 — here there is something to unlearn.
Unlearning hyperparameters reused from the paper's CIFAR-10 tables.

| method | test acc B=1 / 4 / 10 / 25 | MIA AUC at B=25 |
|---|---|---|
| fine-tune, no unlearning | 0.775 / 0.776 / 0.779 / 0.782 | 0.520 (still memorised) |
| retrain, LR 0.06 | 0.359 / 0.443 / 0.525 / 0.616 | 0.503 |
| retrain, LR 0.2 | 0.393 / 0.513 / 0.605 / **0.699** | 0.502 |
| GradClip / from untrained | 0.418 / 0.301 / 0.580 / 0.637 — 0.429 / 0.510 / 0.564 / 0.643 | 0.505 / 0.506 |
| ModelClip / from untrained | 0.416 / 0.456 / dead / dead — 0.436 / 0.467 / 0.529 / 0.345 | — |
| OutputPert / from untrained | 0.100 / 0.160 / 0.197 / 0.255 — 0.100 / 0.100 / 0.110 / 0.303 | 0.494 |

- Every method that re-initialises removes the memorisation (MIA → 0.50), exactly as retraining does; the trained start
  again equals the untrained start.
- Scaling d by 11× breaks ModelClip and OutputPert with the paper's settings (noise norm grows as √d; ModelClip diverges
  at B≥10, OutputPert barely trains) — the paper's own "curse of dimensionality" caveat is already binding at 2×10⁵ parameters.
- Retrain at LR 0.2 is the best method from B=4 on, by 6 points at B=25.
- Caveat: 2 seeds, and no hyperparameter search for the certified methods on this model.

## Finding 11 — more seeds on the wide net: GradClip = its untrained control (`cu-wide`, `cu-wide-s2`, `cu-wide-s4`, 6 seeds)
Finding 10 had 2 seeds and an odd dip (GradClip 0.30 at B=4). With 6 seeds that dip is one diverged run, and the control
has one too:

| test acc | B=1 | B=4 (median) | B=10 | B=25 |
|---|---|---|---|---|
| retrain, LR 0.06 | 0.356 | 0.441 | 0.519 | 0.610 |
| retrain, LR 0.2 | 0.392 | **0.508** | **0.601** | **0.699** |
| GradClip (trained start) | 0.417 | 0.427 mean (0.506) | 0.580 | 0.642 |
| GradClip control (untrained) | **0.428** | 0.441 mean (0.508) | 0.572 | 0.642 |
| plain fine-tune (no certificate) | 0.774 | 0.775 | 0.777 | 0.780 |

- The noisy re-initialisation is fragile: 1 of 6 seeds collapses to 0.100 at B=4 for both GradClip and its control, and
  at LR 0.2 most runs collapse (GradClip 4/4 at B=1 and B=25). Retraining at LR 0.2 never collapsed in 6 seeds.
- Plain fine-tuning barely forgets: forget-set MIA goes 0.532 → 0.521 after 25 epochs (retrained model: 0.500). So on a
  model that does memorise, "fine-tune on the retain set" is not unlearning, and the certified route costs 14 points of
  accuracy at B=25 (0.642 vs 0.780) to get there.

## Finding 12 — the learning-rate result generalises to MNIST and transfer (`cu-lr-mnist`, `cu-lr-tl`, 3 seeds)
- **Transfer CIFAR-10** at LR 0.2: retrain 0.789 / 0.857 / 0.869 / 0.875, GradClip 0.791 / 0.853 / 0.867 / 0.876, control
  0.782 / 0.854 / 0.867 / 0.875 (B=1/4/10/25). Three-way tie, and 10 epochs of retraining already equals the 100-epoch base
  model (0.872). There is nothing left for an unlearning method to save.
- **Transfer CIFAR-100**: retrain at LR 0.2 is best at every budget (0.317 / 0.509 / 0.580 / 0.611 vs GradClip's best
  0.332 / 0.475 / 0.572 / 0.602).
- **MNIST** at LR 0.2: GradClip 0.868 and its control 0.865 at B=1, vs retrain 0.819±0.051; all converge to ~0.89 by B=10.
  The short-budget edge is again reproduced by the untrained control. LR 1.0 breaks everything.
- LR 0.4 is unstable on the transfer head for all three methods, so 0.2 is the fair matched setting there.

## Finding 13 — stability dynamics: what one deleted sample does (`cu-stab2-mnist`, `cu-stab2-cifar`, 3 seeds; jump frequency corrected in Finding 15)
Same coupled-run protocol as Finding 7 (identical init, batch order, augmentation), now down to a single deleted sample,
with the distance recorded every epoch and several training recipes. "Oracle" = Gaussian noise calibrated to the measured
distance; it is not a certificate, it is the best case a certificate could hope for.

MNIST (paper net, 3,985 params), relative distance ‖x_D − x_R‖/‖x‖ and accuracy surviving oracle noise before any fine-tuning:

| recipe | acc | 1 sample removed | 1% removed | oracle ε=1, 1 sample | oracle ε=10, 1 sample |
|---|---|---|---|---|---|
| paper (30 ep, LR 0.06, wd 5e-4) | 0.896 | 0.6%, 0.6%, **77%** | 3.6%, 3.2%, **77%** | 0.237 | 0.630 |
| 10 epochs | 0.886 | 1.6% | 2.4% | 0.317 | 0.755 |
| LR 0.006 | 0.861 | 0.2% | 1.6% | 0.683 | 0.854 |
| wd 5e-3 | 0.894 | 0.7% | 4.0% | 0.401 | 0.882 |
| wd 5e-2 | 0.869 | 0.1% | 1.1% | **0.858** | 0.868 |

- **Sensitivity is heavy-tailed.** On seed 2, removing a single sample sends training to a different solution: 77% weight
  distance, 5.4% of test predictions changed. Removing 5, 54 or 540 samples lands in the same alternate solution
  (77–86%). On the other two seeds one sample moves the weights 0.6%. The divergence happens during the high-LR phase
  (epochs 3–10: 0.5% → 18%) and then freezes. No worst-case bound can be small when a run can behave like this (frequency: see Finding 15).
- **Stability can be bought with regularisation.** Weight decay ×10 costs nothing in accuracy (0.894) and cuts single-sample
  sensitivity to 0.7%, with no basin jump in 3 seeds; then oracle noise at ε=10 leaves 0.882 with zero fine-tuning. Weight
  decay ×100 costs 2.7 points and survives ε=1 (0.858 of 0.869). For 1% deletions the wd 5e-2 model keeps 0.855 at ε=10 and
  recovers 0.844 at ε=1 after one epoch.
- CIFAR-10 (paper net): one sample moves the weights 0.4% (only ~2× the GPU nondeterminism floor of 0.2%), with no basin
  jumps. Oracle ε=1 still wipes the model (0.107); ε=10 keeps 0.521 of 0.620. Every stabilising recipe costs accuracy here:
  wd 5e-3 → 0.481, 10 epochs → 0.435, LR 0.01 → 0.447, wd 5e-2 → 0.231. There is no recipe in this grid that is both
  accurate and stable on CIFAR-10.

## Finding 14 — convex control: where sensitivity-calibrated unlearning does work (`cu-convex`, 3 seeds; not in the paper)
Multinomial logistic regression trained with the same recipe, on MNIST pixels and on the same frozen ResNet-18 features.

| model | params | acc | paper's net acc | 1 sample: Δ/‖x‖ | oracle ε=1, 1 sample | oracle ε=10, 1% removed (+1 epoch) |
|---|---|---|---|---|---|---|
| MNIST linear | 7,850 | 0.925 | 0.896 | 0.1% | **0.901** | 0.692 (0.903) |
| CIFAR-10 features, linear | 5,130 | 0.873 | 0.872 | 0.1% | **0.815** | 0.443 (0.783) |
| CIFAR-100 features, linear | 51,300 | 0.686 | 0.623 | 0.2% | 0.292 | 0.032 (0.116) |

- A linear model is as accurate as (or better than) every non-conv network the paper uses, never jumps basins (seed-to-seed
  std of Δ ≈ 0), and single-sample deletion survives calibrated noise at ε=1 on the two 10-class problems. For convex models
  real certificates of this kind exist; this is the regime where "noise + a little fine-tuning" is a real saving.
- It is still narrow: 1% deletion needs ε=10, and the 51k-parameter CIFAR-100 model fails even for one sample at ε=1 —
  the noise needed grows with √d while the signal does not.
- The paper's own method does not benefit from convexity. At the paper's σ the linear model is wiped as well (val 0.098 on
  MNIST), and trained and untrained starts finish identically at every noise level (0.906–0.910 vs 0.907–0.910). With 1000×
  less noise the clipped model keeps its accuracy (0.914, because scaling a linear model does not change its argmax), yet
  one epoch of fine-tuning ends at 0.910 — the same as retraining from zero (0.910) and below plain fine-tuning (0.925):
  the C0 clip shrinks the weights ~500×, so optimisation restarts from ≈ 0 anyway.

## Finding 15 — how rare is the basin jump, and what controls it (`cu-jump-mnist`, `cu-jump-off`, `cu-jump-width`)
Single-sample deletion on MNIST, coupled runs as in Finding 13, now with 20–30 seeds.

| net / recipe | seeds | acc | median Δ/‖x‖ | max | jumps (>10%) | oracle ε=1 | oracle ε=10 |
|---|---|---|---|---|---|---|---|
| paper net (5 hidden), paper recipe | 30 | 0.895 | 0.5% | **77%** | 1 | 0.412 | 0.838 |
| paper net, LR 0.02 | 30 | 0.885 | 0.2% | 8.3% | 0 | 0.634 | 0.854 |
| paper net, wd 5e-3 | 30 | 0.892 | 0.4% | 2.2% | 0 | 0.545 | 0.879 |
| paper net, wd 5e-2 | 30 | 0.870 | 0.06% | 1.7% | 0 | 0.802 | 0.867 |
| 20 hidden units | 20 | 0.960 | 2.0% | 3.8% | 0 | 0.109 | 0.670 |
| 100 hidden units | 20 | 0.976 | 1.9% | 2.7% | 0 | 0.102 | 0.488 |
| 500 hidden units | 20 | 0.979 | 0.9% | 1.0% | 0 | 0.103 | 0.463 |

- **Correction to Finding 13:** the jump is rare — 1 of 30 seeds (the same seed 2), not "1 in 3". Three seeds had happened to
  include it. One in 30 is still an estimate with a wide interval.
- **It is a property of the run and of the sample.** Deleting 12 different single samples on 6 seeds: on seeds 3–7 all 60
  deletions move the weights 0.2–1.3%; on seed 2, 3 of 12 jump (74–77%) and the other 9 move 0.5–7%. Some runs sit near a
  tipping point; most do not.
- **Weight decay ×10 or ×100 removes the tail** (max 2.2% / 1.7% over 30 seeds) at 0 / 2.5 points of accuracy.
- **Width removes the jump but not the problem.** Wider nets are far more accurate and never jump, and they are stable as
  functions (0.1% of test predictions change). Yet oracle noise at ε=1 leaves them at chance, because the weights still move
  ~1–2% and the noise needed scales with √d (16k–400k parameters vs 4k). Weight-space noise punishes exactly the
  over-parameterisation that makes networks accurate and functionally stable.

## Finding 16 — on the 224k-parameter net, deleting a sample is indistinguishable from re-running (`cu-stab-wide`, 3 seeds)
| removed | wd | acc | Δ/‖x‖ | test disagreement | oracle ε=1 (val, +4 ep) | oracle ε=10 (val, +4 ep) |
|---|---|---|---|---|---|---|
| **0 (same data, same seed)** | 5e-4 | 0.775 | **1.8%** | 0.5% | – | – |
| 1 sample | 5e-4 | 0.776 | 1.9% | 0.6% | 0.098, 0.100 | 0.105, 0.553 |
| 1% | 5e-4 | 0.775 | 6.7% | 2.0% | 0.097, 0.100 | 0.110, 0.100 |
| 1 sample | 5e-3 | 0.644 | 2.1% | 0.2% | 0.101, 0.240 | 0.215, 0.602 |
| 1% | 5e-3 | 0.644 | 5.5% | 0.7% | 0.096, 0.100 | 0.106, 0.522 |

- Two runs with identical data, seed and batch order end 1.8% apart: GPU floating-point nondeterminism is amplified over
  100 epochs as much as removing a training sample is (1.9%). The distance grows steadily through training (0.04% at
  epoch 5, 0.4% at 25, 1.2% at 50).
- So for a network of this size the "sensitivity to one sample" is not even a well-defined small number on standard
  hardware, and noise calibrated to it erases the model at ε=1 and ε=10 alike. Weight decay ×10 costs 13 points and does
  not help.
- This is the practical end of the weight-space route for non-convex models of realistic size: a certificate would need
  bit-reproducible training plus a stability bound that the measured dynamics do not support.

## Finding 17 — the unlearning step can be replaced by one line of Gaussian init (`cu-rstart-cifar`, `cu-rstart-mnist`, 3 seeds)
Two starts not tried before. `r_*`: run the paper's unlearning on the model trained **without** the forget set (this is the
certifying algorithm Ā of Def. 2.1 — the thing the unlearned model must be indistinguishable from). `gi`: no model and no
unlearning at all — draw every weight i.i.d. N(0, s²) with s = σ·sqrt(Σ_{j<T}(1−γλ)^{2j}) (GradClip's accumulated noise;
0.25–0.32 per weight on CIFAR-10, 0.016–0.028 on MNIST), then fine-tune on the retain set for the same budget.

CIFAR-10 test accuracy after B fine-tune epochs:

| start | LR | B=1 | B=4 | B=10 | B=25 |
|---|---|---|---|---|---|
| GradClip from the trained model (`gc`) | 0.06 | – | – | 0.434 | 0.496 |
| GradClip from the retain-only model (`r_gc`) | 0.06 | 0.298 | 0.394 | 0.436 | 0.499 |
| GradClip from an untrained model (`c_gc`) | 0.06 | – | 0.390 | – | 0.494 |
| plain Gaussian init (`gi`) | 0.06 | 0.309 | 0.382 | 0.421 | 0.496 |
| retrain, default init (`rt`) | 0.06 | 0.290 | 0.354 | 0.403 | 0.466 |
| `gc` | 0.4 | 0.373 | 0.457 | 0.519 | 0.581 |
| `r_gc` | 0.4 | 0.377 | 0.468 | 0.524 | 0.597 |
| `c_gc` | 0.4 | 0.375 | 0.461 | 0.517 | 0.587 |
| `gi` | 0.4 | 0.373 | 0.465 | 0.522 | 0.591 |
| `rt` | 0.4 | 0.358 | 0.438 | 0.509 | 0.580 |

MNIST (B=1/2/4/10): at the paper LR `gc` 0.763/0.856/0.872/0.890, `r_gc` 0.816/0.857/0.877/0.890, `c_gc` 0.818/0.860/0.869/0.884,
`gi` 0.823/0.847/0.882/0.890, `rt` 0.752/0.825/0.862/0.887; at LR 0.2 `gc` 0.868/0.885/0.892/0.896, `r_gc` 0.870/0.868/0.892/0.898,
`gi` 0.876/0.886/0.895/0.895, `rt` 0.819/0.841/0.875/0.891. Model Clipping and Output Perturbation from the retain-only start
match their earlier rows the same way (CIFAR B=25: `r_mc` 0.508 vs `mc` 0.503; `r_op` 0.498 vs `op` 0.499).

- Four starts — trained on D, trained on D∖Df, untrained, and no model at all — are indistinguishable (differences ≤ 0.016, except MNIST at the smallest budgets: up to 0.060 at B=1, where one `gc` seed is an outlier;
  seed std 0.003–0.03). This is what the certificate promises for the first two; the last two show the promise is met by
  carrying nothing.
- The whole "unlearning algorithm + fine-tune" pipeline is therefore reproduced by: Gaussian init at std s, then train on the
  retain set. That is exact unlearning (ε=0) and needs neither the original model nor an accountant.
- What remains of the advantage over retraining is an initialisation effect: an isotropic Gaussian init of this scale trains
  1.5–3 points faster than the PyTorch/flax default init on these small CNNs at equal LR (CIFAR LR 0.4: +0.015/+0.027/+0.013/+0.011).
  Shrinking the default init (`rts0.3`, default ×0.3) was slower than the default, so a smaller init is not what helps;
  which property of the Gaussian init does (scale, or losing the per-layer fan-in scaling) is not isolated here.

## Finding 18 — a certificate that is actually proven, and where its slack comes from (`cu-cert-mnist`, `cu-cert-tl`, `cu-cert2-mnist`, 3 seeds; not in the paper)
L2-regularised multinomial logistic regression on row-normalised inputs (per-sample gradient ≤ G=2, 1-smooth). Coupled SGD on
D and on D∖Df is (1−γλ)-contractive, so Δ = ‖A(D)−A(D∖Df)‖ obeys d ← (1−γλ)d + γ·2G·k_t/b, using only *where* the forget
samples sit in the batch order. Unlearning = add Gaussian noise calibrated to that bound (analytic Gaussian mechanism,
δ=1e-5); no clipping, no fine-tuning needed. This is a real (ε,δ) certificate, unlike the 'oracle' rows of Findings 7, 13–16.

Accuracy right after the noise (no further training), bound-calibrated, λ=5e-3:

| model (clean acc; 1-epoch retrain) | k=1, ε=1 | k=10, ε=1 | k=54, ε=1 | k=10, ε=10 | k=54, ε=10 | k=540, ε=10 |
|---|---|---|---|---|---|---|
| MNIST linear (0.835; 0.814) | 0.834 | 0.549 | 0.186 | 0.825 | 0.625 | 0.165 |
| CIFAR-10 on ResNet features (0.777; 0.755) | 0.756 | 0.294 | 0.114 | 0.735 | 0.298 | 0.120 |
| CIFAR-100 on ResNet features (0.440; 0.226) | 0.180 | 0.012 | 0.011 | 0.136 | 0.015 | 0.012 |

- It works where the paper's method cannot: one deletion out of ~50k at ε=1 costs 0.001 (MNIST) / 0.02 (CIFAR-10 features) with
  zero compute, against a wiped model for GradClip. But it is useful only for ≲10 deletions (0.02% of the data); at the paper's
  10% forget set the bound is 4–24× the weight norm. CIFAR-100 (10× more parameters, 10× fewer samples per class) fails even at k=1.
- Weight decay trades accuracy for the certificate, and there is no good point: λ=5e-4 gives 0.892 clean but k=10, ε=1 → 0.142;
  λ=5e-2 survives k=10 (0.645) but the clean model is 0.717.
- The bound is loose by 10–40× at k=1 and 600–1250× at k=10%. Noise calibrated to the *measured* Δ (not a certificate) would
  keep 0.83–0.89 on MNIST even at k=5400, ε=10.

Where the slack comes from (`cu-cert2-mnist`; Δ/‖x‖, λ=5e-3; 'replay' = same recursion but with the exact one-step effect of
the deletion measured along the D trajectory instead of 2G·k_t/b):

| k | random forget set: true | replay | worst-case | one-class forget set: true | replay |
|---|---|---|---|---|---|
| 1 | 0.00012 | 0.00031 | 0.00123 | 0.00009 | 0.00022 |
| 10 | 0.00044 | 0.0030 | 0.0121 | 0.00043 | 0.0026 |
| 54 | 0.00098 | 0.0154 | 0.0649 | 0.0016 | 0.0137 |
| 540 | 0.0032 | 0.120 | 0.649 | 0.0138 | 0.128 |
| 2000 | 0.0064 | 0.274 | 2.40 | 0.0613 | 0.457 |

- For a random forget set the true shift grows like √k (540→2000: ×2.0); for a forget set drawn from one class it grows
  about linearly (×4.4 for ×3.7 in k) and is 10× larger at k=2000. The √k is cancellation between unrelated samples, so no worst-case bound can
  have it: a certificate must cover aligned forget sets, and deleting a class is the realistic request.
- Replacing the gradient bound G by the real gradients (replay) buys only 4–5×, the ratio of G=2 to the actual forget-sample
  gradient norm (0.35–1.0), plus up to 9× at k=2000 where batches saturate. At ε=1 it moves the usable range from k≈1 to k≈10 (0.810 at k=10).
  Replay noise depends on the forget data, so it is not a certificate as is (it would need a smooth-sensitivity argument).
- The remaining 2.5× (k=1) to 40× (k=540, random) is the recursion itself: it adds the norms of per-step perturbations
  (triangle inequality) and contracts only at rate λ, while the real dynamics cancel across steps and contract at the data's
  curvature. Even for the aligned set replay is 7–9× above the truth. Tightening this — not the noise mechanism — is where
  a stability-based certificate has room to improve.

- Same pattern on ResNet features (`cu-cert2-tl`). CIFAR-10, λ=5e-3, k=2000: random 0.008 of the weight norm, one-class 0.112
  (14×); replay 0.41 and 0.95. CIFAR-100, where one class is ~440 samples: deleting a whole class moves the weights by
  0.20 of their norm (λ=5e-3; 0.14 at 5e-4), against 0.012 for 540 random samples, and here the bounds are close to the
  truth — replay 2.4×, worst-case 7× above. So for class deletion on a many-class problem the looseness is not the issue:
  the model really does change that much, and noise large enough to hide it removes the model (≤0.025 accuracy even with
  measured-Δ noise at ε=10). Stability-based unlearning is a tool for scattered individual deletions, not for class removal.

## Finding 19 — the baseline the paper should be measured against in the convex case: Newton-step certified removal (`cu-guo-mnist`, 3 seeds; not in the paper)
Guo et al. (2020): one-vs-rest logistic regression trained to optimality with a random linear term b·w (b ~ N(0, σ²)),
removal = one Newton step on the retain set, certificate from the gradient-residual norm β: ε = sqrt(2 ln(1.5/δ))·β/σ,
with the data-dependent bound on β (their Cor. 1). Loss = Σℓ + (λn/2)‖w‖² + b·w, δ=1e-5, MNIST linear, all k removed at once.

Certified ε for removing k samples (accuracy is unchanged by the removal and equals retraining to 3 decimals):

| λ, σ (test acc; unperturbed acc) | k=1 | k=10 | k=54 | k=540 | k=2000 | k=5400 (10%) |
|---|---|---|---|---|---|---|
| 1e-4, 10 (0.889; 0.903), random | 0.11 | 1.0 | 3.6 | 84 | 805 | 5600 |
| 1e-3, 10 (0.868; 0.868), random | 0.004 | 0.04 | 0.16 | 2.5 | 17 | 91 |
| 1e-2, 10 (0.804; 0.804), random | 0.0004 | 0.002 | 0.01 | 0.13 | 0.65 | 2.4 |
| 1e-3, 10, one class | 0.003 | 0.06 | 0.74 | 48 | 819 | 18000 (whole class) |
| 1e-2, 100 (0.779), one class | 0.00002 | 0.001 | 0.02 | 2.4 | 38 | 400 (whole class) |

- ResNet-18 features (`cu-guo-tl`, same grid): one step on CIFAR-10 at λ=1e-3, σ=10 (0.802) certifies 54 random deletions at
  ε 0.23 and 540 at 3.4; its first-step numbers match the first column of Finding 20 exactly (same seeds, deterministic).
- At 0.868 accuracy (no loss against the unperturbed model) this certifies ~250 random deletions at ε=1, and at 0.804 it
  certifies the paper's 10% forget set at ε≈2.4 — with one Newton step and no accuracy change. Finding 18's SGD stability
  bound certifies ~1–10 deletions at ε=1; the paper's noisy fine-tuning certifies any number but returns an untrained model.
  On a convex problem there is no regime where the paper's method is the right tool.
- The price is paid at training time, not at removal time: λ=1e-4 keeps 0.889–0.903 but certifies only ~10 deletions at ε=1;
  λ=1e-2 certifies thousands at 0.804. Strong convexity is the currency, exactly as in the proof sketch (survival needs μ·n large).
- The Newton step removes almost everything: the gradient residual drops 30–16,000× against doing nothing, and the distance
  to the exactly retrained model falls from 2e-1 to 1e-7…1e-3 (random sets).
- The certificate is again loose: the true residual would give ε 30–1000× smaller (λ=1e-3, σ=10, 10% random: true 0.18 vs
  certified 91).
- Aligned forget sets are again the hard case and scale worse here: ε grows ~k^1.2–1.6 for random sets and ~k² for one class
  (54→540: ×64; λ=1e-3, σ=10). Removing an entire class is not certifiable at any setting tried (ε ≥ 380), and even the true
  residual gives ε ≥ 13: one Newton step is not enough when the decision boundary itself has to move (forget-class accuracy
  0.95 → 0.00, test accuracy 0.868 → 0.784).

## Finding 20 — a few more Newton steps make removal exact, even for a whole class (`cu-guo2-tl`, 3 seeds; not in the paper)
Same objective-perturbation setup as Finding 19, but after the first Newton step we take up to 3 more on the retain
objective. Each step's Taylor remainder bounds the gradient residual of its own output, so the certificate after step j is
ε_j = sqrt(2 ln(1.5/δ))·β_j/σ with β_j from that step alone (the same data-dependent bound as one step, applied to the last one).
Logistic regression on frozen ResNet-18 features; ε after Newton steps 1 / 2 / 3 / 4:

| setting (test acc; unperturbed) | forget set | step 1 | step 2 | step 3 | step 4 |
|---|---|---|---|---|---|
| CIFAR-10, λ=1e-4, σ=1 (0.843; 0.843) | 10% random | 3600 | 0.13 | 4e-9 | ~0 |
| | 2000 of one class | 5e4 | 1300 | 0.71 | 3e-7 |
| | whole class (~4500) | 6e5 | 1.6e5 | 8e4 | 4e4 |
| CIFAR-10, λ=1e-3, σ=10 (0.802; 0.804) | 10% random | 98 | 2e-4 | ~0 | ~0 |
| | whole class | 2.7e4 | 6e3 | 1.4e3 | 78 |
| CIFAR-10, λ=1e-2, σ=10 (0.756; 0.759) | whole class | 6.3e3 | 430 | 5.2 | 6e-4 |
| CIFAR-100, λ=1e-3, σ=10 (0.405; 0.492) | 10% random | 370 | 0.002 | ~0 | ~0 |
| | whole class (~440) | 6.4e3 | 310 | 1.6 | 7e-5 |

- Two Newton steps certify the paper's 10% random forget set at ε ≤ 0.13 with **no accuracy cost** (CIFAR-10 features,
  0.843 = unperturbed). Newton's quadratic convergence does the work: once inside the basin, each step squares the residual.
- A whole class is harder because the first steps are outside the quadratic regime (the decision boundary has to move).
  With enough regularisation (λ=1e-2 on CIFAR-10, 1e-3 on CIFAR-100) four steps reach ε < 1e-3; with weak regularisation
  four steps are not enough (ε ≥ 78).
- MNIST linear (`cu-guo2-mnist`) agrees: 10% random at ε 0.22 after two steps with no accuracy cost (λ=1e-4, σ=1, 0.903);
  a whole class at ε 0.56–0.71 after four steps (λ=1e-3, σ=10, 0.868 before removal) or 0.04 after three (λ=1e-2, 0.804);
  with λ=1e-4 four steps leave ε ≥ 620.
- The number of steps must be fixed in advance (here 4), not chosen by looking at the residual; otherwise the stopping rule leaks.
- Read plainly: for a convex model, certified unlearning is just *re-optimising to high precision from a warm start*, and the
  objective-perturbation noise turns the leftover optimisation error into an ε. A few d×d solves (d=513 here) do it. The
  hard part of certified unlearning is entirely the non-convex case, which is where the paper's method returns an untrained model.

## Finding 21 — what the "Gaussian init" advantage is (`cu-init-mnist`, `cu-init-cifar`, 3 seeds)
Finding 17 showed a plain Gaussian init (`gi`, std 0.016–0.028, weight norm 1.0–1.8 on the MNIST CNN) trains faster than the
default init. Here we separate scale from shape. `gsX` = i.i.d. N(0, X²) on every parameter; `rtn` = the default init
rescaled to `gi`'s norm (keeps the per-layer fan-in shape); `rtsX` = default init × X (default norm ≈ 4).
MNIST test accuracy after B fine-tune epochs at LR 0.2:

| init | weight norm | B=1 | B=2 | B=4 | B=10 |
|---|---|---|---|---|---|
| default (`rt@0.2`, earlier run) | ≈4 | 0.819 | 0.841 | 0.875 | 0.891 |
| default × 0.3 | 1.2 | 0.863 | 0.881 | 0.895 | 0.899 |
| default rescaled to `gi` norm (`rtn`) | 1.4 | 0.861 | 0.884 | 0.893 | 0.899 |
| Gaussian std 0.003 | 0.2 | 0.878 | 0.886 | 0.894 | 0.898 |
| Gaussian std 0.01 | 0.6 | 0.876 | 0.884 | 0.886 | 0.896 |
| `gi` (GradClip noise scale, Finding 17) | 1.0–1.8 | 0.876 | 0.886 | 0.895 | 0.895 |
| Gaussian std 0.1 | 6.3 | 0.869 | 0.879 | 0.884 | 0.893 |
| default × 3 | 11.9 | 0.570 | 0.649 | 0.730 | 0.818 |

- On MNIST it is scale, not shape: shrinking the ordinary default init to the same norm (`rtn`, ×0.3) recovers essentially
  all of the gain (B=1: 0.861–0.863 vs 0.876; B≥2 equal). Any small init works; a large one hurts.
- So the paper's MNIST "unlearning speed-up" reduces to: its baseline uses an init ~3× too large for one-epoch training. GradClip's
  noise happens to land at a better scale. Exact retraining with a smaller init matches it at ε=0.

CIFAR-10 (default init norm ≈ 14.6; `gi` std 0.25–0.32, norm 36–45). Test accuracy after B epochs:

| init | weight norm | LR | B=1 | B=4 | B=10 | B=25 |
|---|---|---|---|---|---|---|
| default (`rt`, earlier run) | 14.6 | 0.06 | 0.290 | 0.354 | 0.403 | 0.466 |
| GradClip, paper (`gc`, earlier run) | – | 0.06 | – | – | 0.434 | 0.496 |
| `gi` (Finding 17) | 36–45 | 0.06 | 0.309 | 0.382 | 0.421 | 0.496 |
| default rescaled to `gi` norm (`rtn`) | 41 | 0.06 | **0.327** | **0.408** | **0.460** | **0.510** |
| default (`rt@0.4`, earlier run) | 14.6 | 0.4 | 0.358 | 0.438 | 0.509 | 0.580 |
| `gi@0.4` | 36–45 | 0.4 | 0.373 | 0.465 | 0.522 | 0.591 |
| default rescaled to `gi` norm | 41 | 0.4 | 0.383 | 0.469 | 0.520 | 0.584 |
| default × 3 | 44 | 0.4 | 0.376 | 0.467 | 0.520 | 0.585 |
| default × 10 | 146 | 0.4 | 0.244 | 0.339 | 0.418 | 0.517 |
| Gaussian std 0.03 | 4.2 | 0.4 | 0.254 | 0.365 | 0.458 | 0.535 |
| Gaussian std 0.1 | 14 | 0.4 | 0.323 | 0.412 | 0.488 | 0.565 |
| Gaussian std 1.0 | 142 | 0.4 | 0.310 | 0.360±0.13 | 0.369±0.19 | 0.351±0.18 (diverges) |

- Same mechanism, opposite direction: on CIFAR-10 the default init is too *small* for this short schedule, and GradClip's
  noise lands near a better norm (~40). Scaling the ordinary default init ×3 matches `gi` at LR 0.4 (within 0.01 at every
  budget) and, at the paper's LR, **beats the paper's GradClip at both budgets where we ran it** (B=10: 0.460 vs 0.434; B=25:
  0.510 vs 0.496) — as exact retraining, ε=0.
- Shape matters a little at fixed norm: an isotropic Gaussian at the default's norm (std 0.1, 14) is worse than the default
  (B=1 0.323 vs 0.358), and at the better norm the two shapes agree. Too large in either shape diverges.
- So across both datasets the whole of the paper's measured advantage over retraining is: (i) the baseline's learning rate
  (Findings 5, 12) and (ii) the baseline's init norm (this finding). With both tuned, retraining from scratch matches or beats
  certified unlearning and needs no certificate.

## Finding 22 — confirmation on fresh seeds (`cu-confirm-cifar-s3/s4/s5`, `cu-confirm-mnist`; seeds 3–5, never used before)
Pre-specified comparison (methods and budgets fixed before running): the paper's GradClip vs exact retraining from the default
init and from the default init rescaled (×3 CIFAR-10, ×0.3 MNIST), at the paper's LR and at a tuned LR.

CIFAR-10 test accuracy (mean ± std over 3 seeds):

| method | LR | B=1 | B=4 | B=10 | B=25 | B=49 |
|---|---|---|---|---|---|---|
| GradClip (paper) | 0.06 | 0.308±0.005 | 0.392±0.008 | 0.432±0.008 | 0.498±0.008 | 0.535±0.005 |
| retrain, default init | 0.06 | 0.284 | 0.357 | 0.405 | 0.476 | 0.528 |
| retrain, init ×3 | 0.06 | **0.313** | **0.406** | **0.465** | **0.519** | **0.556** |
| GradClip | 0.4 | 0.376 | 0.466 | 0.526 | 0.587 | 0.620 |
| retrain, default init | 0.4 | 0.359 | 0.437 | 0.510 | 0.585 | 0.624 |
| retrain, init ×3 | 0.4 | 0.380 | 0.476 | 0.529 | 0.589 | 0.589±0.051 (1 seed unstable) |

MNIST (B=1/2/4/10): GradClip 0.831/0.856/0.872/0.890; retrain default 0.736/0.824/0.853/0.877; retrain init ×0.3
0.827/0.861/0.881/0.891. At LR 0.2: GradClip 0.866/0.879/0.892/0.899, retrain init ×0.3 0.866/0.884/0.893/0.898.

- At the paper's own LR, retraining from a rescaled default init beats GradClip on CIFAR-10 in **15 of 15** seed×budget pairs
  (mean +0.005 to +0.034), and ties it on MNIST. Retraining at LR 0.4 from the *unchanged* default init beats the paper's
  GradClip at the paper's LR in 15/15 pairs (+0.045 to +0.088).
- (Corrected 2026-12-20) At LR 0.4 GradClip beats default-init retraining in 12 of 15 pairs (by 0.013–0.028 on average at B ≤ 10) and ties the ×3 init (8/15 for
  retraining; one ×3 seed unstable at B=49). The untrained-start control has the same advantage, so it is initialisation and not retained information.
- This reproduces Findings 5, 17 and 21 on seeds that played no part in choosing the comparison.

## Finding 23 — the paper's mechanism in its best case: noisy fine-tuning on a strongly convex model (`cu-lv-mnist`, `cu-lv-tl`, 3 seeds; not in the paper)
Multinomial logistic regression, mean loss + (λ/2)‖W‖², unit-norm inputs, so the loss is L=(½+λ)-smooth and λ-strongly convex
and every full-batch GD step with lr 2/(L+λ) is a contraction by c=(L−λ)/(L+λ). Unlearning = start from the trained model and
run K noisy GD steps on the retain set (Gaussian noise per step, stationary std s per weight); the certifying algorithm does the
same from the model trained without Df. Privacy amplification by iteration gives Rényi divergence
≤ α·c^{2K}Δ²(1−c²)/(2σ²(1−c^{2K})), with the provable worst case Δ ≤ 2kG/(λn) (+ optimisation slack). K = the smallest number of
steps that certifies ε=1. This is the paper's own tool, but with contraction from strong convexity instead of from clipping.
Baselines run for the same K with the same noise: noisy GD from zero and plain GD from zero (exact retraining, ε=0).

MNIST, λ=1e-3 (clean acc 0.881, ‖w‖=24.8, c=0.996), s = 0.03·‖w‖/√d:

| k deleted | true Δ | certified Δ bound | K for ε=1 | K if Δ were known exactly | acc after K | retrain from zero after K/4 / K/2 / K |
|---|---|---|---|---|---|---|
| 1 | 0.004 | 0.05 | 809 | 171 | 0.881 | 0.869 / 0.878 / 0.881 |
| 54 | 0.036 | 2.8 | 1808 | 716 | 0.881 | 0.878 / 0.881 / 0.881 |
| 540 | 0.115 | 28 | 2385 | 1005 | 0.881 | 0.880 / 0.881 / 0.881 |
| 5400 (10%) | 0.383 | 283 | 2962 | 1307 | 0.881 | 0.880 / 0.881 / 0.881 |

λ=1e-2 (0.808, c=0.962): K = 53 / 154 / 213 / 272 for the same k.

Measured retraining cost (`cu-lv2-mnist`, dense curve): plain GD from zero is within 0.005 of the retrained accuracy after
~345 steps and within 0.002 after ~505 (λ=1e-3); 60 / 77 steps at λ=1e-2. (An earlier draft said ~900; that was read off the
coarse K/8…K grid and was too pessimistic for retraining.)

- Unlike the paper's GradClip, this keeps the model: accuracy is unchanged (0.881, 0.808) at ε=1 for every k including 10%,
  and noise up to s = 0.3·‖w‖/√d does not hurt. Strong convexity provides contraction without clipping the model to a tiny ball.
- But with the worst-case bound it is not cheaper than retraining. At λ=1e-3 the certificate beats ~505 retraining steps only
  for a single deletion at s ≥ 0.1·‖w‖/√d (K = 250–484; at s=0.03 even k=1 needs 809). For k ≥ 54 it needs 2.4–5.9× the
  retraining steps (1232–2962 vs ~505); at λ=1e-2, 1.2–3.5× (96–272 vs 77).
- Why, in one line: the certificate must shrink the worst-case gap Δ ≤ 2kG/(λn) down to the noise scale s, which takes
  ln(Δ/s)/(1−c) steps; retraining must shrink ‖w*‖ to its tolerance, which takes ln(‖w*‖/tol)/(1−c) steps. From k≈1% on, the
  worst-case Δ already exceeds ‖w*‖ (k=540: 28 vs 24.8), so starting from the trained model is certified to be no better than
  starting from zero. Larger noise only helps logarithmically (s ×10 saves ~600 of 2962 steps).
- Even with the true Δ (not provable), the 10% deletion needs 1307 steps — 2.6× retraining at s=0.03. So the warm start of
  noisy fine-tuning is worth at most ~ln(n/2k) contraction times, which is small for the deletion sizes the paper evaluates.
  This matches the ~10% speed-ups the paper reports and explains why they vanish once retraining is tuned (Findings 5, 21, 22).

Transfer setting (`cu-lv-tl`, frozen ImageNet ResNet-18 features, linear head, 3 seeds) gives the same picture:

| setting | clean acc | K for ε=1 (k = 1 / 54 / 540 / 10%), s = 0.03 / 0.3 | retrain-from-zero gap to final acc at K/4 (k ≥ 54) |
|---|---|---|---|
| CIFAR-10, λ=1e-3 | 0.809 | 783 / 1782 / 2359 / 2890 ; 228 / 1205 / 1782 / 2313 | ≤ 0.004 |
| CIFAR-10, λ=1e-2 | 0.761 | 59 / 160 / 219 / 273 ; 9 / 101 / 160 / 214 | ≤ 0.004 |
| CIFAR-100, λ=1e-3 | 0.484 | 1080 / 2079 / 2656 / 3187 ; 505 / 1502 / 2079 / 2610 | ≤ 0.006 |
| CIFAR-100, λ=1e-2 | 0.444 | 108 / 209 / 268 / 322 ; 49 / 151 / 209 / 263 | ≤ 0.006 |

- Accuracy is kept in every cell (within 0.01 of the retrained model, 0.002 at s=0.03), even for a 10% / 4500-sample deletion.
- For k ≥ 54, plain GD from zero is within ~0.005 of its final accuracy after K/4 steps and matches it by K/2, so the certified
  noisy fine-tune costs ~2–4× retraining. Only k=1 at large noise (s = 0.3·‖w‖/√d) is clearly cheaper than retraining
  (CIFAR-10: 9–228 steps, while scratch after that many steps is still 0.01–0.04 below).
- The gap between provable and true Δ is 10–650× (e.g. CIFAR-10 k=4500: 283 vs 0.44). With the true Δ, K would be 3–4× smaller
  (CIFAR-10 λ=1e-3, s=0.3: 6 / 166 / 422 / 694), i.e. cheaper than retraining — but that Δ is measured by retraining, so it
  cannot be used. The cost of noisy fine-tuning is the cost of the worst-case sensitivity bound, not of the noise.

## Finding 24 — a provable data-dependent bound closes most of the gap (`cu-lv2-mnist`, `cu-lv2-tl`, 2–3 seeds; not in the paper)
The retain objective F_R is λ-strongly convex, so ‖w_D − w*_R‖ ≤ ‖∇F_R(w_D)‖/λ. This uses only D and Df (one gradient on
the retain set at the current model, no retraining) and is a proof, not an estimate. Plug it into the Finding 23 accountant
in place of 2kG/(λn). Forget sets: random, or k samples of one class ("cls"). Retraining cost measured as the first step
at which plain GD from zero is within 0.002 of the retrained accuracy (≈505 steps at λ=1e-3, ≈77 at λ=1e-2).

MNIST, number of noisy steps for ε=1 (true Δ / data-dependent / worst-case bound):

| λ, s | forget set | k=1 | k=54 | k=540 | k=5400 | retrain |
|---|---|---|---|---|---|---|
| 1e-3, 0.03 | random | 172 / **354** / 809 | 716 / **877** / 1808 | 1005 / **1186** / 2385 | 1307 / **1475** / 2962 | 505 |
| 1e-3, 0.3 | random | 6 / **26** / 251 | 175 / **311** / 1232 | 432 / **610** / 1808 | 731 / **899** / 2385 | 505 |
| 1e-3, 0.3 | one class | 2 / **8** / 251 | 178 / **586** / 1232 | 608 / **1153** / 1808 | — | 505 |
| 1e-2, 0.03 | random | 14 / **23** / 53 | 61 / **71** / 154 | 92 / **103** / 213 | 122 / **131** / 272 | 77 |
| 1e-2, 0.3 | random | 1 / **1** / 6 | 10 / **16** / 96 | 34 / **44** / 154 | 63 / **72** / 213 | 77 |
| 1e-2, 0.3 | one class | 1 / **1** / 6 | 28 / **51** / 96 | 84 / **109** / 154 | — | 77 |

- The data-dependent bound is 1.4–2.4× the true Δ for random deletions (worst case: 10–700×), and 2–9× for one-class
  deletions, which really do move the model more (true Δ 0.23 vs 0.12 at k=540). For k ≥ 540 at small noise that is in steps within 10–50% of the
  oracle K, versus 2–8× for the worst case.
- Accuracy is kept in every cell (≥ 0.879 at λ=1e-3, ≥ 0.806 at λ=1e-2).
- With it, certified noisy fine-tuning becomes cheaper than retraining in a real regime: large noise (s = 0.3·‖w‖/√d, which
  still costs no accuracy) and k up to ~0.1% of the data at λ=1e-3 (26 / 311 vs 505), up to 10% at λ=1e-2 (72 vs 77,
  roughly a tie). With small noise (s=0.03), or 1% random / any large one-class deletion at λ=1e-3, it still loses (877–1475 vs 505).
- What remains is not slack in the bound: even the true Δ needs more steps than retraining at s=0.03 for k ≥ 54. The noisy
  certificate must contract Δ down to the noise scale, retraining only down to the accuracy tolerance.

Transfer (`cu-lv2-tl`, ResNet-18 features + linear head; kernel hit the time limit, 2–3 seeds per cell, 0 errors).
Steps for ε=1 at s = 0.3·‖w‖/√d, random deletions (true / data-dependent / worst case), and retraining to within 0.002:

| setting | k=1 | k=54 | k=540 | k=10% | retrain |
|---|---|---|---|---|---|
| CIFAR-10, λ=1e-3 | 8 / **42** / 228 | 173 / **311** / 1206 | 420 / **601** / 1782 | 696 / **907** / 2313 | ~610 |
| CIFAR-10, λ=1e-2 | 1 / **2** / 9 | 11 / **19** / 101 | 36 / **50** / 160 | 63 / **79** / 214 | ~71 |
| CIFAR-100, λ=1e-3 | 133 / **255** / 505 | 594 / **753** / 1502 | 879 / **1028** / 2079 | 1153 / **1292** / 2610 | ~860 |
| CIFAR-100, λ=1e-2 | 19 / **24** / 49 | 67 / **74** / 151 | 96 / **103** / 209 | 123 / **130** / 263 | ~80–98 |

- Same pattern: the data-dependent bound is 1.3–2.3× the true Δ for random deletions; certified noisy fine-tuning beats
  retraining up to ~1% deleted on CIFAR-10 (311 vs 610; 50 vs 71) and up to ~0.1% on CIFAR-100, then ties or loses at 10%.
  At s=0.03 it wins only for k=1 (or not at all: CIFAR-100 λ=1e-3 814 vs 869).
- One-class forget sets are where the gradient bound is loosest: CIFAR-10 λ=1e-3 k=54 / 540: 0.61 / 6.1 vs true 0.056 / 0.38
  (11–16×), so K stays 1.3–2.2× retraining. Deleting a whole CIFAR-10 class (k=4500, λ=1e-2): K=242 vs 72 to retrain.
- Accuracy cost at s=0.3 is ≤ 0.007 (CIFAR-100 0.477–0.483 vs 0.484); at s=0.03 none.

- Caveat: K now depends on Df, so the certifying reference "run K steps from w_R" uses a K it could not choose from D_R alone
  (the same per-instance issue as Guo et al.'s data-dependent β, Finding 19). A fully data-independent version would have
  to fix K in advance from a cap on ‖∇F_R(w_D)‖ and fall back to retraining when the cap is exceeded.

## Finding 25 — fixing the step count in advance: where certified noisy fine-tuning still beats retraining (`cu-cap-all`, `cu-capvec-all`, 3 seeds; not in the paper)
Removes the Finding 24 caveat. For each request size k, declare a cap τ and the matching K(τ, k) before any request arrives;
the reference algorithm is "train on D_R, then K noisy steps" with that fixed K. On a request: if the forget set satisfies
the cap, run K noisy steps from w_D (certified, since |∇F_R(w_D)| ≤ (k·stat + n·|∇F_D(w_D)|)/(n−k)); otherwise output the
reference itself (retrain + K steps). Every request is then ε=1 against a reference that does not depend on Df — provided the noise scale is also a declared constant, which these runs did not do (Finding 41). Expected
cost = K + P(cap violated)·retrain; we report the best τ from a fixed grid. The bound held in every check (0 violations in any setting).

Two caps: (a) per-sample, stat = mean_f |g_i + λW| (triangle inequality); (b) vector, stat = |mean_f (g_i + λW)|.

Best expected cost / retraining cost, large noise s = 0.3·‖w‖/√d, vector cap (a per-sample cap in brackets where different):

| setting (retrain steps) | k=1 | k=10 | k=54 | k=540 | k=10% | one class, k=10 / 54 |
|---|---|---|---|---|---|---|
| MNIST λ=1e-3 (508) | 0.18 | 0.47 (1.00) | 0.79 (1.00) | 1.01 | 1.31 | 0.75 / 1.00 |
| MNIST λ=1e-2 (78) | 0.02 | 0.13 (0.36) | 0.37 (0.88) | 0.66 (1.01) | 1.04 | 0.36 / 0.88 |
| CIFAR-10 λ=1e-3 (660) | 0.11 | 0.38 (0.80) | 0.82 (1.00) | 1.00 | 1.17 | 0.80 / 1.00 |
| CIFAR-10 λ=1e-2 (75) | 0.03 | 0.24 (0.44) | 0.47 (1.00) | 0.81 (1.01) | 1.04 | 0.44 / 1.00 |
| CIFAR-100 λ=1e-3 (868) | 0.30 | 0.74 (0.94) | 0.97 (1.00) | 1.03 | 1.41 | 0.94 / 1.00 |
| CIFAR-100 λ=1e-2 (87) | 0.28 | 0.73 (0.93) | 0.96 (1.01) | 1.02 | 1.39 | 0.93 / 1.01 |

At s = 0.03 only k=1 wins (0.36–0.94×; MNIST λ=1e-3: never).

- Per-sample gradients of a regularised model are not small (median |g_i| 0.43 MNIST, 0.65 CIFAR-10, 0.99 CIFAR-100), so a
  per-sample cap is the worst case in disguise: it wins only for k ≤ 10. The vector cap wins because random forget gradients
  cancel (|mean| ~ 1/√k); one-class gradients do not cancel, so one-class requests win only up to k ≈ 10.
- The regime where certified noisy fine-tuning pays off, with a certificate that does not depend on Df: strongly convex model,
  large noise, random deletions of ≲ 0.1% of the data (up to 1% with strong regularisation), savings 2–50× for single
  deletions, shrinking to ~1× by 0.1–1%. The paper's evaluation point (10% forget sets) is outside it: there
  every variant costs 1.04–2.4× retraining.
- Retraining is cheap in this setting because its cost is only ln(‖w*‖/tol)/(1−c) steps; any certified warm start can save
  at most a fraction of that, and the fraction shrinks like ln(Δ_k/s) as k grows.

## Finding 26 — the theorems behind Findings 23–25 are proved and checked; the certificate is tight on real data (`PROOFS.md`, `cu-proof-mnist`, `analysis/theory/thm1_exact_1d.py`)
`PROOFS.md` contains full proofs (smoothness, contraction, privacy amplification with the optimal shift schedule and its
tightness, the three sensitivity bounds, the 1/√k cancellation formula, the certificate, the fixed-K protocol, the minibatch
extension, and the information bound for assumption-free certificates). Numerical checks on MNIST, 3 seeds, 0 errors:

- Exact identity ∇F_R(w_D) = (n∇F_D(w_D) − k·v̄_f)/(n−k): error 5.5e-17.
- Strong-convexity bound ‖w_D − w_R‖ ≤ ‖∇F_R(w_D)‖/λ: ratio 0.49–0.83 for random sets, 0.12–0.69 for one-class; never > 1.
- Cancellation formula E‖v̄_S‖² = (n−k)/(k(n−1))·m₂: empirical/predicted = 0.994–1.009 over 1000 random forget sets per k. For
  one-class sets the mean tends to ‖μ_c‖² > 0 (0.974–1.015 of the formula) — the reason class deletions cost linearly in k.
  With m₂ = 0.283 this predicts Finding 24's bounds to within 10% (0.0099·√k).
- Contraction: the gap between the trajectories from w_D and w_R never decays slower than c^t (max ratio 0.9985).
- Privacy bound, exact in 1-D by density propagation: equality for a quadratic (ratio 1.000 at every K), never violated for
  the logistic loss.
- New fact: on real data the gap decays at almost the worst-case rate (per-step 0.9957 vs c = 0.9960), i.e. w_D − w_R lies in
  the flattest directions of the loss. A direction-aware analysis could save at most ~5–20% of the steps (37% for one-class
  sets). The step counts of Findings 23–25 are therefore a property of noisy fine-tuning itself, not slack in the proof.
- The same checks on CIFAR-10 / CIFAR-100 ResNet features (`cu-proof-all`, 3 seeds): identity error ≤ 5.4e-17, cancellation formula
  within 1.1%, no bound violated, and the gap again decays at nearly the worst-case rate (K_lo/K_oracle 0.84–1.00 for random sets).
- Information bound (Theorem 6): an assumption-free certificate at true ε=1 lets ≤ 0.03 nats of the model survive and pins
  every post-unlearning accuracy within 0.124 of the untrained-start value (0.71 at the paper's implemented noise); measured
  gaps are ≤ 0.062, mostly ≤ 0.023 (Finding 4).

## Finding 27 — minibatches: the certificate gets n/b cheaper, and so does retraining (`cu-sgd-mnist`, 3 seeds; Theorem 7 in `PROOFS.md`)
Theorem 7: if batches are drawn independently of the iterates, each minibatch step is the same c-contraction, so the certified
number of noisy steps K does not depend on the batch size b; the cost becomes K·b gradient evaluations. Experiment: the same K
(data-dependent bound of Finding 24) with b from full batch down to 8; baseline = plain SGD from zero with the same b and step
size, steps until its test accuracy reaches what the unlearned model ends with (−0.002).

MNIST, λ=1e-3, noise s = 0.03·‖w‖/√d (retrained accuracy 0.881):

| k | K (any b) | acc after unlearning, b = full / 4096 / 512 / 64 / 8 | SGD-retrain steps to match, same b's | K / retrain |
|---|---|---|---|---|
| 1 | 355 | 0.881 / 0.880 / 0.879 / 0.879 / 0.857 | 526 / 486 / 373 / 438 / 212 | 0.67–0.95 (b ≥ 64) |
| 54 | 877 | 0.881 / 0.880 / 0.881 / 0.879 / 0.859 | 507 / 432 / 496 / 445 / 216 | 1.7–2.0 |
| 540 | 1186 | 0.881 / 0.880 / 0.880 / 0.878 / 0.862 | 506 / 456 / 506 / 370 / 276 | 2.3–3.2 |
| 5400 | 1475 | 0.881 / 0.880 / 0.880 / 0.880 / 0.863 | 506 / 513 / 483 / 499 / 278 | 2.9–3.1 |

- The theorem's promise holds in practice down to b = 64: same K, accuracy within 0.003 of full batch. A 10% deletion is
  certified at ε=1 in 1475 steps of 64 samples = 1.9 epochs instead of 1475 epochs (at large noise s=0.3: 899 steps = 1.2 epochs).
- At b = 8 the minibatch noise costs 0.02 accuracy (λ=1e-3). With stronger regularisation (λ=1e-2, step size 3.85) the loss
  starts earlier: −0.004…−0.010 at b=512, −0.011…−0.031 at b=64, collapse (0.62–0.76 vs 0.808) at b=8.
- Retraining gets exactly the same discount: SGD from zero needs ~350–510 steps at every b ≥ 64, the same as full-batch GD
  (Finding 23), i.e. 0.4–0.7 epochs at b=64. So the ratio certified/retrain is unchanged by minibatching: 0.05–0.08 for k=1
  at large noise, ~0.7 for k=54, 1.0–2.3 for k ≥ 540 at s=0.3; 1.7–3.2 for k ≥ 54 at s=0.03 (same as Findings 24–25).
- Reading: in absolute terms both are now cheap (≈ 1 epoch), so for a linear head the practical question is not compute but
  whether one wants the certificate at all; relative to honest retraining the certified route still only wins for small k.

**Transfer features** (`cu-sgd-tl`, ResNet-18 features + linear head, 3 seeds, 0 errors). The n/b discount is task-dependent:
harder problems tolerate much less minibatch noise at the theorem's step size 2/(L+λ) ≈ 4. Accuracy after the certified K noisy
steps (10% deleted, s = 0.03; same pattern at s = 0.3 and for smaller k):

| setting (retrained acc) | b = full | 4096 | 512 | 64 | 8 |
|---|---|---|---|---|---|
| MNIST, λ=1e-3 (0.881) | 0.881 | 0.880 | 0.880 | 0.880 | 0.863 |
| CIFAR-10, λ=1e-3 (0.809) | 0.809 | 0.809 | 0.808 | 0.802 | 0.742 |
| CIFAR-10, λ=1e-2 (0.759) | 0.759 | 0.757 | 0.737 | 0.621 | 0.379 |
| CIFAR-100, λ=1e-3 (0.482) | 0.482 | 0.481 | 0.460 | 0.383 | 0.174 |
| CIFAR-100, λ=1e-2 (0.425) | 0.425 | 0.368 | 0.201 | 0.082 | 0.035 |

- Usable batch size (accuracy within ~0.005): 64 on MNIST, 512 on CIFAR-10 (λ=1e-3), 4096 on CIFAR-100 (λ=1e-3); with λ=1e-2
  only full batch on CIFAR-100. So the certificate's cost in epochs is K·b/n ≈ 1.9 (MNIST), 19 (CIFAR-10), 190 (CIFAR-100) for a
  10% deletion — not "about one epoch" in general.
- The loss is not caused by the unlearning: plain SGD retraining with the same step size and batch has the same ceiling
  (CIFAR-100, b=64: best retrain accuracy 0.42–0.43 vs 0.484; CIFAR-10 λ=1e-2, b=8: 0.63–0.66 vs 0.761). It is the price of the large
  step size the contraction factor c is computed for. A smaller step γ keeps the certificate (contraction 1−γλ, Remark after
  Theorem 7) but needs proportionally more steps, so batch size and step count trade off roughly one for one.
- Where the batch size is usable, the ratio certified / SGD-retraining steps is again unchanged from full batch (CIFAR-10,
  λ=1e-3, s=0.3: 0.63–0.74 for k=54 and 1.7–1.9 for 10% at b ≥ 512; CIFAR-100: 1.4–2.4).

**Step size vs batch size** (`cu-sgd2-mnist`, 3 seeds, 0 errors; Remark after Theorem 7). Step γ₀/m with m ∈ {1, 4, 16, 64}, batch
b ∈ {4096, 512, 64, 8}. The certified K scales exactly with m (610 → 2444 → 9777 → 39108 for a 1% deletion at λ=1e-3). Accuracy
after unlearning, 10% deleted, λ=1e-3 (retrained 0.881), with the cost in epochs:

| | b=512 | b=64 | b=8 |
|---|---|---|---|
| m=1 | 0.880 (9.5 ep) | 0.878 (1.18 ep) | 0.857 (0.15 ep) |
| m=4 | 0.881 (38 ep) | 0.879 (4.7 ep) | 0.877 (0.59 ep) |
| m=16 | 0.880 (152 ep) | 0.880 (19 ep) | 0.879 (2.4 ep) |
| m=64 | 0.881 (607 ep) | 0.880 (76 ep) | 0.880 (9.5 ep) |

- Accuracy depends only on the product m·b (the gradient-noise level γ/b) and the cost is proportional to the same product
  (K·b ∝ m·b). So there is no free lunch from shrinking the step: every route to full accuracy costs about the same, ≈ 0.6–1.2
  epochs on MNIST (m·b ≈ 32–64), and the "n/b discount" of Theorem 7 saturates there.
- SGD retraining with the same step and batch reaches the same accuracy in 0.4–0.75× the certified cost at λ=1e-3 for every
  (m, b) (e.g. 0.52 vs 1.18 epochs), and in 1.1–1.8× the certified cost at λ=1e-2 for a 1% deletion (certified wins: 0.42 vs 0.49
  epochs at b=512), ≈ 1× at 10% — the same ratios as full batch. The step/batch choice changes the absolute cost, not who wins.

**Step size vs batch size on transfer features** (`cu-sgd2-tl`, 3 seeds, 0 errors; 10% deleted, λ=1e-3, s=0.3). The m·b law holds
on CIFAR features too — cells with the same product m·b give the same accuracy:

| m·b | CIFAR-10 feats (full batch 0.808) | CIFAR-100 feats (full batch 0.479) | cost, epochs (CIFAR-10 / CIFAR-100) |
|---|---|---|---|
| 64 | 0.799 (m=1, b=64) | 0.365 | 1.4 / 2.0 |
| 128 | 0.805 (m=16, b=8) | 0.403 | 2.9 / 4.1 |
| 512 | 0.806 (1, 512), 0.806 (64, 8) | 0.464 (1, 512), 0.462 (64, 8) | 11 / 16 |
| 1024 | 0.809 (16, 64) | 0.464 (16, 64) | 23 / 33 |
| 4096 | 0.808 (1, 4096), 0.809 (64, 64) | 0.479 (1, 4096), 0.478 (64, 64) | 91 / 131 |

- The cheapest certified 10% deletion at full accuracy therefore costs ≈ 1 epoch on MNIST, ≈ 3 on CIFAR-10 features and ≈ 130 on
  CIFAR-100 features: the harder the problem (48% vs 81% vs 88% accuracy), the larger the product m·b it needs, and no choice
  of step and batch gets around it.
- SGD retraining with the same (m, b) reaches the same accuracy in 0.4–0.7× the certified epochs in every cell (e.g. CIFAR-10:
  5.6 vs 11.4 epochs; CIFAR-100: 60 vs 131), as on MNIST.

## Finding 28 — Monte-Carlo audit: the certificate is not loose, real leakage is within a factor ~2 of the bound (`cu-lvaudit-a`, `cu-smoke12`, 3 seeds; Proposition 2 in `PROOFS.md`)
2000 noisy fine-tuning runs from the trained model and 2000 from the truly retrained one (MNIST subset of 6000 samples so that
this is affordable), projected on the direction of the noiseless gap. μ̂ = mean gap / pooled std; ρ̂ = μ̂²/2 is a *lower* bound on
the true Rényi rate (Proposition 2), to compare with the Theorem 1 bound computed from the true shift. λ=1e-2:

| setting | K (fraction of certified K) | measured ρ̂ | bound | ratio |
|---|---|---|---|---|
| k=1, s=0.03 | 17 / 34 / 50 / **67** | 1.92 / 0.348 / 0.088 / 0.0196 | 2.21 / 0.454 / 0.116 / 0.0301 | 0.86 / 0.76 / 0.75 / 0.65 |
| k=60, s=0.03 | 30 / 60 / 90 / **120** | 29.6 / 2.14 / 0.177 / 0.0130 | 39.9 / 3.45 / 0.326 / 0.0301 | 0.74 / 0.62 / 0.54 / 0.43 |
| k=60, s=0.3 | 15 / 31 / 46 / **62** | 1.37 / 0.280 / 0.071 / 0.0196 | 1.65 / 0.366 / 0.103 / 0.0287 | 0.83 / 0.77 / 0.69 / 0.68 |
| k=600, s=0.3 | 22 / 45 / 68 / **91** | 6.59 / 0.822 / 0.121 / 0.0146 | 7.96 / 1.11 / 0.178 / 0.0292 | 0.83 / 0.74 / 0.68 / 0.50 |

- The bound is never violated (ratio ≤ 0.86), and the measured leakage is 43–86% of it: at the certified step count the two
  output distributions really are distinguishable at ρ ≈ 0.013–0.020 against the certified 0.03. Since ρ̂ is a lower bound, the
  true value lies between the two.
- Stopping earlier is genuinely unsafe: at half the certified K the measured rate is 0.28–2.1, i.e. 9–70× the ε=1 budget. The
  step counts of Findings 23–25 are the price of real indistinguishability, not of a loose proof.
- The projected outputs are Gaussian (skewness within ±0.05, kurtosis 2.89–3.03) and their spread is 96–98% of the stationary
  value, as the local-quadratic picture of Finding 26 assumes.
- Second kernel (`cu-lvaudit-b`; cut by the Kaggle time limit after 3 of 12 runs, 0 errors). At weak regularisation the bound is
  essentially attained: λ=1e-3, k=1, s=0.3 (2 seeds), measured/bound = 0.90 / 0.96 / 0.88 / 1.07 at K = 30 / 60 / 90 / 122.
  The 1.07 is not a violation: it is μ̂ = 0.255 ± 0.032 against the bound's 0.247, i.e. +0.3 standard errors. One more λ=1e-2 run
  (k=600, s=0.03, 1 seed): 0.76 / 0.59 / 0.48 / 0.47, in line with the table.
- The ratio falls with K (0.86 → 0.43–0.68) because the gap decays slightly faster than c^K (measured ‖u_K‖/(c^KΔ) = 0.91 → 0.66–0.78);
  this is the same ≤ 20–35% slack in steps reported in Finding 26, seen here as a factor ≤ 2.3 in ρ.

## Finding 29 — adversarially chosen forget sets: no cancellation, and the certificate's cost is forced back near the worst case (`cu-adv-mnist`, 3 seeds)
Theorem 3 covers random forget sets (1/√k cancellation) and one-class sets (no cancellation). Here the requester picks the k
samples whose regularised gradients v_i are most aligned (alternating maximisation of ‖Σ_S v_i‖ from 14 starts), we retrain
without them, and run the full certificate chain. MNIST, λ=1e-3, noise s = 0.3·‖w‖/√d:

| k | ‖mean v‖: adversarial / one class / random | true Δ: adversarial (random) | Δ bound: data-dep. / worst case | K: true Δ / data-dep. / worst case |
|---|---|---|---|---|
| 1 | 1.32 / 0.16 / 0.53 | 0.0097 (0.0038) | 0.023 / 0.052 | 25 / 100 / 251 |
| 10 | 1.02 / 0.22 / 0.17 | 0.062 | 0.19 / 0.52 | 289 / 554 / 809 |
| 54 | 0.86 / 0.21 / 0.072 | 0.24 (0.036) | 0.86 / 2.8 | 613 / 933 / 1232 |
| 540 | 0.61 / 0.21 / 0.023 | 1.27 (0.115) | 6.1 / 28 | 1030 / 1425 / 1808 |
| 5400 | 0.37 / – / 0.007 | 8.5 (0.38) | 41 / 283 | 1508 / 1900 / 2385 |

- An aligned forget set keeps ‖mean v‖ at 0.4–0.9 of the largest possible per-sample value (G + λ‖w‖ = 1.44) up to k = 540: no
  cancellation at all. It is 3–5× worse than deleting one class and, for k ≥ 54, 12–50× worse than a random set of the same size.
- The model really moves: true Δ is 2.5× (k=1) to 22× (k=5400) the random-set value. At 10% the adversarial shift (8.5) is a third
  of the weight norm (24.8).
- Against such requests the data-dependent certificate saves little: K is 0.4–0.8 of the worst-case K (e.g. 1425 vs 1808 at
  k=540), and above retraining (~505 steps) from k ≥ 10. At λ=1e-2, for k ≥ 10: 26 / 65 / 120 / 174 vs worst-case 53 / 96 / 154 / 213
  (retraining ~77).
- The worst-case bound itself is still 5–33× above the true adversarial shift (λ=1e-3; 4–10× at λ=1e-2), so the remaining slack is
  in the strong-convexity step (‖w−w*‖ ≤ ‖∇F‖/λ, ratio 0.21–0.42 here), not in the gradient-norm bound.
- Consequence for Findings 24–25: the "small random deletions are cheap" regime is a statement about benign requests. A provider
  that must serve arbitrary requests under the fixed-K protocol (Theorem 5) will see adversarial requests violate any cap set for
  random ones and fall back to retraining — which is safe (the guarantee holds) but means the saving is not robust.

**Theorem 8 on the adversarial sets** (`cu-adv2-mnist`, 3 seeds, 0 violations; truncated CG, ≤ 15 iterations per solve).
λ=1e-3, s=0.3 — true shift / Theorem 8 / gradient bound / worst case, and the corresponding noisy steps:

| k | Δ | K |
|---|---|---|
| 1 | 0.0097 / 0.0122 / 0.0229 / 0.052 | 25 / 38 / 100 / 251 |
| 10 | 0.062 / 0.092 / 0.188 / 0.52 | 289 / 380 / 554 / 809 |
| 54 | 0.24 / 0.40 / 0.86 / 2.8 | 613 / 740 / 933 / 1232 |
| 540 | 1.27 / 3.4 / 6.1 / 28 | 1030 / 1281 / 1425 / 1808 |
| 5400 | 8.5 / 34 / 41 / 283 | 1508 / 1858 / 1900 / 2385 |

For small adversarial requests the curvature-aware bound halves the gradient bound (true/bound 0.60–0.79 for k ≤ 54, against
0.28–0.42), because aligned gradients sit in steep directions; a 10-sample adversarial request becomes cheaper than retraining
(380 + ~15 solver passes vs 505; gradient bound: 554). From k = 540 the shift is large, the self-concordance discount collapses
and the bound returns to the gradient bound (true/bound 0.25–0.37). At λ=1e-2 the gain is 5–9 steps and does not cover the
solver cost. So Theorem 8 narrows, but does not remove, the adversarial penalty.

**Adversarial sets on transfer features** (`cu-adv-tl`, 3 seeds, 0 errors, 0 violations of Theorem 8). λ=1e-3, s=0.3; K for
ε=1 from true shift / Theorem 8 / gradient bound / worst case:

| k | CIFAR-10 feats (retrain 660) | CIFAR-100 feats (retrain 868) | ‖mean v‖ adversarial vs random (CIFAR-10) |
|---|---|---|---|
| 10 | 273 / 342 / 547 / 783 | 641 / 684 / 804 / 1080 | 1.10 vs 0.21 |
| 54 | 568 / 669 / 927 / 1206 | 1054 / 1109 / 1219 / 1502 | 0.93 vs 0.091 |
| 540 | 857 / 1169 / 1468 / 1782 | 1471 / 1685 / 1743 / 2079 | 0.80 vs 0.029 |
| 10% | 1437 / 1894 / 1957 / 2313 | 1789 / 2016 / 2034 / 2610 | 0.61 vs 0.009 |

Same picture as MNIST: an aligned forget set keeps ‖mean v‖ at 0.4–0.9 of the per-sample maximum (on CIFAR-10 the search always
returns samples of a single class; on CIFAR-100 one class up to k=54), the true shift is 4–20× the random-set value, and the
certified cost exceeds retraining from k=54 (CIFAR-10) or k=54 already with the true shift (CIFAR-100). Theorem 8 saves 9–37% of
the steps for k ≤ 54 and almost nothing at 10%.

## Finding 30 — a curvature-aware sensitivity bound (Theorem 8) closes most of the remaining gap to the true shift (`cu-sc-mnist`, 3 seeds; not in the paper)
Theorem 8 (`PROOFS.md` §4b): the softmax Hessian shrinks at most by e^{−√2·distance} (Lemma 3, constant tight), so
λ‖w_D − w_R*‖² ≤ gᵀ(λI + φ(r)·H_data(w_D))⁻¹g with g = ∇F_R(w_D); iterate from r₀ = ‖g‖/λ. A few conjugate-gradient solves, no
retraining. 0 violations in 54 forget sets, each at two noise levels (and 0 in 200k random tests of Lemma 3).

MNIST, λ=1e-3. Sensitivity bounds and noisy steps for ε=1 at s = 0.3·‖w‖/√d (retraining ≈ 505 steps):

| forget set | true Δ | Theorem 8 | gradient/λ (Finding 24) | worst case | K: true / Thm 8 / Finding 24 / worst |
|---|---|---|---|---|---|
| random, k=1 | 0.0024 | 0.0030 | 0.0052 | 0.052 | 3 / **5** / 12 / 251 |
| random, k=10 | 0.018 | 0.022 | 0.034 | 0.52 | 70 / **94** / 164 / 809 |
| random, k=54 | 0.037 | 0.045 | 0.079 | 2.8 | 177 / **220** / 344 / 1232 |
| random, k=540 | 0.115 | 0.143 | 0.231 | 28 | 432 / **487** / 605 / 1808 |
| random, k=5400 | 0.378 | 0.484 | 0.721 | 283 | 728 / **789** / 889 / 2385 |
| one class, k=10 | 0.0099 | 0.0143 | 0.0365 | 0.52 | 27 / **49** / 176 / 809 |
| one class, k=54 | 0.034 | 0.062 | 0.205 | 2.8 | 164 / **288** / 575 / 1232 |
| one class, k=540 | 0.242 | 0.683 | 2.09 | 28 | 616 / **876** / 1156 / 1808 |

- For random deletions the certified bound is now within 20–28% of the true shift at every size (true/bound 0.78–0.81; Finding 24:
  0.46–0.53). At λ=1e-2: 0.87–0.89 (was 0.66–0.72).
- One-class deletions gain most (bound 2.6–3.3× smaller for k = 10–54), because their gradient has a large component in steep
  directions that the old bound divided by λ. For k=540 the shift is large enough that the self-concordance discount drops to 0.64
  and the gain shrinks.
- Effect on the comparison with retraining (≈505 steps, large noise): random deletions now win up to 1% of the data (487 vs 505;
  Finding 24: 605) instead of 0.1%; one-class deletions win up to k=54 (288; was 575). At 10% it still loses (789), as does
  random deletions at small noise s=0.03 for k ≥ 10 (589–1366 vs 505).
- The "local-quadratic" value (discount set to 1, not a certificate) is within 1–5% of Theorem 8 except for the largest one-class
  set, so the certified bound has essentially reached what second-order information at w_D can give; the remaining 20% is the
  Euclidean-vs-energy-norm step of the proof.

**Fixed-K protocol with the cap on the Theorem 8 bound** (`cu-scdist-mnist`, 15 random forget sets per k and seed, 3 seeds; Theorem 5
corollary). The bound is concentrated across random forget sets — coefficient of variation 20% at k=10, 9% at k=54, 4–7% from
k=540; the largest of 45 draws is 1.08–1.31× the mean — so one cap at 1.05× the largest observed value serves essentially every
random request. Certified cost K / retraining steps (MNIST; retraining 505 steps at λ=1e-3, 78 at λ=1e-2):

| setting | k=10 | k=54 | k=540 (1%) | k=5400 (10%) |
|---|---|---|---|---|
| λ=1e-3, s=0.3 | 0.22 (113) | 0.52 (262) | 1.04 (526) | 1.64 (828) |
| λ=1e-2, s=0.3 | 0.07 (5) | 0.20 (16) | 0.53 (41) | **0.91** (71) |
| λ=1e-3, s=0.03 | 1.24 | 1.63 | 2.18 | 2.78 |
| λ=1e-2, s=0.03 | 0.63 | 0.90 | 1.27 | 1.66 |

Against Finding 25 (cap on the mean forget gradient): 0.47 → 0.22, 0.79 → 0.52 at λ=1e-3; 0.13 → 0.07, 0.37 → 0.20, 0.66 → 0.53 and
1.04 → 0.91 at λ=1e-2. With strong regularisation and large noise the certified route is now (just) cheaper than retraining even
at the paper's 10% random forget set — the first setting in this study where that happens — while at λ=1e-3 the break-even stays
at about 1%. Caveat: the cap here was read off the measured distribution on the same data; fixing it from a pre-declared grid
with 10% spacing would cost at most ln(1.1)/ln(1/c) ≈ 24 extra steps at λ=1e-3 (2–3 at λ=1e-2). Adversarial requests still
violate the cap and fall back to retraining (Finding 29).

**Transfer features** (`cu-sc-tl`, ResNet-18 features + linear head, 3 seeds, 0 violations in 104 forget sets), s = 0.3·‖w‖/√d.
Noisy steps for ε=1: true shift / Theorem 8 / gradient bound / worst case (bound-computation cost not included; ≈ 3–11 passes):

| setting (retrain steps) | random k=54 | random k=540 | random 10% | one class k=54 |
|---|---|---|---|---|
| CIFAR-10, λ=1e-3 (660) | 159 / **183** / 362 / 1206 | 422 / **458** / 647 / 1782 | 688 / **727** / 900 / 2313 | 211 / **358** / 787 / 1206 |
| CIFAR-10, λ=1e-2 (75) | 11 / **13** / 23 / 101 | 36 / **40** / 54 / 160 | 62 / **64** / 75 / 214 | 32 / **46** / 68 / 101 |
| CIFAR-100, λ=1e-3 (868) | 594 / **630** / 744 / 1502 | 882 / **924** / 1034 / 2079 | 1159 / **1214** / 1308 / 2610 | 960 / **1052** / 1196 / 1502 |
| CIFAR-100, λ=1e-2 (87) | 67 / **70** / 74 / 151 | 96 / **100** / 103 / 209 | 124 / **127** / 131 / 263 | 112 / **116** / 120 / 151 |

- The gain is larger on CIFAR-10 than on MNIST: true/bound goes from 0.39–0.43 to 0.83–0.88 for random sets, and from 0.06–0.17
  to 0.28–0.74 for one-class sets up to k=540. A 1% random deletion is certified in 458 (+ ~10) steps against 660 for retraining
  (0.71×; gradient bound 0.98×), and 10% in 727 (1.1×; was 1.36×). At λ=1e-2 the 10% deletion costs 64 + ~3 vs 75 (0.9×) —
  again inside the uncertainty of the retraining count.
- On CIFAR-100 the gradient bound was already better (true/bound 0.55 → 0.80–0.87 at λ=1e-3, 0.76 → 0.88 at λ=1e-2), so the
  saving is 5–20% and the break-even stays below 1% (924 vs 868 at 1%).
- Deleting a whole CIFAR-10 class (k=4500) gains nothing (1840 vs 1904 steps; discount 0.02): the shift (9.2) is far outside the
  region where curvature at w_D says anything about the path.

**Correction to Finding 30 — the bound is not free (cost of computing it).** The tables above count only noisy steps. Computing
Theorem 8 needs conjugate-gradient iterations, each one a Hessian-vector product over the whole retain set, i.e. about one
full-batch gradient. Measured (tolerance 1e-11): 30–45 iterations per solve at λ=1e-3, 13–20 at λ=1e-2, and the iteration to a
fixed point used 2–3 solves (we count one solve below, the minimum for a valid bound; the gradient bound of Finding 24 costs 1 pass).

| random forget set | λ=1e-3, s=0.3: Thm 8 steps + CG vs Finding 24 (+1) | λ=1e-2, s=0.3: same | retraining |
|---|---|---|---|
| k=10 | 94 + ~40 = **134** vs 165 | 4 + ~17 = 21 vs **7** | 505 / 78 |
| k=54 | 220 + ~40 = **260** vs 345 | 13 + ~17 = 30 vs **18** | |
| k=540 | 487 + ~40 = **527** vs 606 | 37 + ~17 = 54 vs **43** | |
| k=5400 | 789 + ~40 = **829** vs 890 | 66 + ~17 = 83 vs **72** | |

- Net of its own cost, Theorem 8 still saves 7–25% at weak regularisation (λ=1e-3), but the break-even with retraining goes back
  to between 0.1% and 1% (527 vs 505 at 1%), not "up to 1%".
- At λ=1e-2 the bound saves only 1–5 noisy steps and costs ~17 passes: it is a net loss, and the gradient bound of Finding 24 is
  the better certificate. **The "0.91× at 10%" entry above does not survive**: 71 + ~17 = 88 > 78 retraining steps; with the
  gradient bound the fixed-K cost at 10% is 78 + 1 ≈ 1.0× retraining. So there is still no setting in this study where certified
  noisy fine-tuning beats retraining at the paper's 10% forget set.
- Under minibatching (Finding 27) the imbalance is larger: the noisy steps cost K·b/n ≈ 1–2 epochs in total, while each CG iteration
  is a full pass. Theorem 8 then only makes sense with a subsampled Hessian. That is still a valid certificate — dropping samples
  from H_data gives a smaller positive semidefinite matrix, which is all the proof needs (Corollary to Theorem 8 in `PROOFS.md`) —
  but its tightness at a given subsample size is not measured yet.
- What stands: Theorem 8 is correct (0 violations) and is the tightest certified sensitivity bound we have (true/bound ≈ 0.8);
  its use is as an *analysis* tool (it shows the gradient bound was 2× loose because of steep directions) more than as a cheaper
  mechanism.

**Cheap certified versions of Theorem 8** (`cu-sc2-mnist`, 3 seeds, random forget sets, s=0.3; 0 violations in 341 bound
evaluations). Truncated CG with the certified residual correction (Corollary in `PROOFS.md`), and Hessians on a subsample.
Total cost = noisy steps + CG iterations × subsample fraction + 1 gradient pass:

| | k=10 | k=54 | k=540 | k=5400 | retrain |
|---|---|---|---|---|---|
| λ=1e-3, gradient bound (Finding 24) | 166 | 318 | 583 | 886 | 505 |
| λ=1e-3, Theorem 8, 5–10 CG iterations, full Hessian | **107** | **237** | **492** | **813** | |
| λ=1e-3, Theorem 8, Hessian on 10% of the data | 136 | 286 | 545 | 862 | |
| λ=1e-2, gradient bound | 6 | 18 | 42 | 72 | 78 |
| λ=1e-2, Theorem 8, 2 CG iterations | 7 | 16 | 39 | 70 | |

- The solve does not need to converge: after 5–10 iterations (λ=1e-3) or 2 (λ=1e-2) the certified bound is within 1–5% of the
  converged one, so the overhead is ~6–11 passes, not 40. Net saving over the gradient bound at λ=1e-3: 35% (k=10), 25% (k=54),
  16% (k=540), 8% (k=5400). This supersedes the "+~40" rows of the correction above.
- With that, the 1% random deletion at λ=1e-3 is at 0.97× retraining (492 vs 505) — a tie, not a win; 10% is 1.6×.
- At λ=1e-2 both bounds give ≈ 0.9× retraining at 10% (70–72 vs 78 steps) for a single forget set with a per-request K. That is
  inside the uncertainty of the retraining count itself (62 steps to within 0.005, 78 to within 0.002) and becomes 1.0× once K is
  fixed in advance with a cap (previous table), so we do not count it as beating retraining.
- Subsampling the Hessian throws the gain away: with 10% of the data the bound is 1.6× the true shift (full: 1.23×, gradient
  bound: 1.85×). So under minibatch accounting (Finding 27), where a full pass costs as much as the entire noisy fine-tune,
  Theorem 8 does not pay; it is a full-batch refinement.

**Fresh-seed confirmation of Findings 29–30** (`cu-sc-mnist-s345`, `cu-adv-mnist-s345`; seeds 3–5, never used before; 0 errors,
0 violations of Theorem 8 in 84 more forget sets). MNIST, λ=1e-3, s=0.3, noisy steps with Theorem 8 / gradient bound:
random k=10/54/540/5400: 60/126, 216/305, 500/620, 792/899 (seeds 0–2: 94/164, 220/344, 487/605, 789/889); one class k=54/540:
276/560, 879/1160 (288/575, 876/1156); adversarial k=10/54/540: 379/553, 741/934, 1276/1425 (380/554, 740/933, 1281/1425).
True/bound for random sets 0.78–0.82 (Theorem 8) vs 0.40–0.55 (gradient bound). Every conclusion is unchanged; only the very
small random sets (k ≤ 10) vary noticeably between draws, as expected from Theorem 3's 1/√k variance.

**Fresh-seed confirmation of Finding 24** (`cu-lv2-mnist-s345`; seeds 3–5, 0 errors). MNIST, λ=1e-3, noisy steps with the gradient
bound for k = 1 / 54 / 540 / 5400: s=0.03: 422 / 897 / 1173 / 1497 (seeds 0–2: 354 / 877 / 1186 / 1475); s=0.3: 38 / 330 / 598 / 920
(26 / 311 / 610 / 899). λ=1e-2, s=0.3: 1 / 19 / 41 / 74 (1 / 16 / 44 / 72). GD retraining to within 0.002: 465–476 steps (505)
and 79–82 (77). Accuracy after unlearning within 0.001 of the retrained model in every cell. Conclusions unchanged.

## Finding 31 — a certificate that only checks the final gradient lets any optimiser unlearn: 10% deleted at ε=1 in 7–15 passes (`cu-op-mnist`, 3 seeds; Theorem 9 in `PROOFS.md`; not in the paper)
> **Corrected 2026-12-20 (adversarial review).** The certificate used in this finding (Theorem 9: objective perturbation + small final gradient, any optimiser) is **not proved** for arbitrary
> optimisers, and a counterexample shows it is false in general; the √2 / fixed-regulariser rule of Finding 34 is a heuristic, not a fix. Pass counts and accuracies below are measured and stand;
> the words "certified at ε=1" do not.
> **Retraining baseline.** "Retrain" here means retraining until the certificate's gradient threshold. Exact retraining needs no certificate, only accuracy; judged that way
> (within 0.002) it takes about 18–30 passes at λ=1e-3 and 12–18 at λ=1e-2 on MNIST (reviewer's rerun), against 20 and 11 for the corrected removal of 10%. The saving at 10% is
> therefore about 1–1.5×, not 2.4–3.3×. The same applies to every "× cheaper than the best retraining" in this file for family N2. A provable replacement is Theorem 10 (Finding 41): same optimisers, fresh noise added to the output, slightly tighter stopping rule.

Objective perturbation (Guo et al. 2020): train once on Σℓ + (λn/2)‖w‖² + ⟨b,w⟩ with b ~ N(0, σ²I). Any removal procedure whose output
has retain-gradient norm ≤ σε/c is (ε,δ)-certified (c = 4.88 for δ=1e-5). We count full passes (gradients + Hessian-vector
products) to reach ε=1 from the trained model, and from zero with the same optimiser and the same stopping rule (retraining).

Accuracy cost of the perturbation (MNIST): σ=1: none; σ=10: −0.002 (λ=1e-3: 0.879 vs 0.881; λ=1e-2: 0.807 vs 0.808);
σ=100: −0.12 / −0.024. Results at σ=10, random forget sets (unlearn / retrain passes; accuracy identical for both):

| k | ε with no removal | λ=1e-3: GD | L-BFGS | Newton-CG | λ=1e-2: GD | L-BFGS | Newton-CG |
|---|---|---|---|---|---|---|---|
| 10 | 0.83 / 1.2 | 2 / 1505 | 3 / 44 | 3 / 48 | 4 / 164 | 7 / 19 | 5 / 17 |
| 54 | 1.9 / 2.8 | 60 / 1505 | 13 / 44 | 8 / 48 | 19 / 164 | 7 / 19 | 5 / 17 |
| 540 | 7.6 / 10.7 | 396 / 1505 | 19 / 42 | 11 / 48 | 51 / 164 | 7 / 19 | 7 / 17 |
| 5400 (10%) | 46 / 51 | 932 / 1504 | 25 / 42 | **15** / 48 | 98 / 163 | 14 / 19 | **7** / 17 |

- With a second-order optimiser the paper's own evaluation point — a random 10% forget set at ε=1, δ=1e-5 — costs 15 passes
  (λ=1e-3) or 7 (λ=1e-2), with the retrained model's accuracy. The paper-style certificate of Findings 23–30 needs 813 / 70 noisy
  full-batch steps for the same request: 10–55× more.
- The slowness of Findings 23–30 is a property of gradient descent, not of unlearning: restricted to GD, objective perturbation
  needs 60 / 396 / 932 steps (λ=1e-3), the same order as the noisy-GD certificate (237 / 492 / 813). A certificate that requires
  every step to be a noisy contraction — the paper's design — cannot use anything faster; one that checks the end point can.
- Retraining is also far cheaper than the GD baseline used so far: 42–52 passes with L-BFGS / Newton against 1505 for GD to the
  same gradient threshold (and ~505 GD steps to within 0.002 accuracy, the baseline of Findings 23–30). **Those findings' "beats
  retraining" statements are relative to GD retraining**; against L-BFGS retraining (≈ 45 / 19 passes) certified noisy fine-tuning
  never wins at λ=1e-3 (107 passes already at k=10) and wins only for k ≲ 54 at λ=1e-2 (7–16 passes).
- Against this strongest baseline, certified removal still saves 2.4–6× for k = 54–540 and 2.4–3.2× at 10% (Newton: 15 vs 48; 7 vs 17);
  small requests at σ ≥ 10 need 1–5 passes or none at all (k=10 at σ=10 is already ε=0.83 without doing anything; k ≤ 54 at σ=100).
- ε with no removal follows Theorem 9's remark, c·√(k·m₂/σ² + k²p/n²): predicted 1.24 / 2.9 / 10.0 / 51 vs measured 1.21 / 2.84 /
  10.7 / 50.7 (λ=1e-2, σ=10). The second term does not shrink with σ: at 10% deleted ε₀ ≈ 43–51 for every σ ≥ 10, so large
  deletions always need real work.
- **Correction (Finding 34):** the certificate used here understates ε by a factor between 1 and √2, because the residual depends
  on b and the shift argument ignores the resulting change of volume. With the stopping threshold tightened by √2 (`cu-op-safe-mnist`,
  3 seeds, σ=10; unlearn / retrain passes for k = 10 / 54 / 540 / 5400):
  Newton-CG λ=1e-3: 5/50, 9/50, 13/50, 15/50 (before: 3, 8, 11, 15); λ=1e-2: 5/18, 5/18, 7/18, 7/18 (unchanged);
  L-BFGS λ=1e-3: 7/44, 13/44, 21/44, 25/44 (before: 3, 13, 19, 25); with the threshold halved, Newton needs 9 / 10 / 13 / 15 and 5 / 6 / 7 / 8.
  So the correction costs 0–2 passes for Newton (up to 4 for L-BFGS) and the headline (10% deleted in 7–15 passes, 2.4–3.3× below the best retraining) stands.
  Transfer features (`cu-op-safe-tl`, 3 seeds, 0 errors), Newton passes with the threshold tightened by √2 (before), 10% deleted:
  CIFAR-10 λ=1e-3 σ=10: 15 (14); λ=1e-2 σ=10: 7 (7); CIFAR-100 λ=1e-3 σ=1: 12 (12); λ=1e-2 σ=1: 8 (5). Across all 32 settings the
  change is 0–3 passes for Newton and 0–8 for L-BFGS (which moves in chunks of 4 iterations); the one visible effect is that the
  "free" case (CIFAR-10, k=10, σ=10: 1 pass before) now takes 4. Retraining to the same tightened rule: 9–42 passes.
  The reason is that second-order steps overshoot the threshold anyway: the original Newton runs stopped at ε = 0.22–0.42 on
  average (92–100% of them already below 1/√2), L-BFGS at 0.25–0.57. Only the GD rows (which stop exactly at the threshold) and the
  "no removal needed" cases genuinely relied on the uncorrected value.
- Caveats: one-shot noise means repeated requests consume the same b (Guo et al. accumulate the residual budget and retrain when
  it is exhausted — not tested here); the theorem is used for the softmax objective (Theorem 9, Remark 1); and like everything
  since Finding 19 this is a linear model on fixed features.

**Finer sweep** (`cu-op2-mnist`, 3 seeds, 0 errors). Accuracy cost of the perturbation on MNIST: λ=1e-3: σ=3 −0.001, σ=10 −0.002,
σ=30 −0.016, σ=100 −0.12; λ=1e-2: σ=30 −0.003, σ=100 −0.024. Passes to ε=1 for a 10% deletion, unlearn / retrain:

| λ (accuracy) | σ | GD | L-BFGS | Newton-CG |
|---|---|---|---|---|
| 1e-4 (0.911 → 0.891) | 10 | > 6000 / > 6000 | 47 / 77 | **23** / 97 |
| 1e-3 (0.881) | 3 | 955 / 1519 | 30 / 50 | **17** / 50 |
| 1e-3 | 30 | 932 / 1505 | 24 / 41 | **13** / 44 |
| 1e-2 (0.808) | 3 | 107 / 182 | 13 / 25 | **9** / 18 |
| 1e-2 | 30 | 97 / 157 | 14 / 19 | **7** / 16 |
| 1e-1 (0.738) | 10 | 13 / 24 | 7 / 13 | **5** / 8 |

- The second-order cost barely depends on λ (5–23 passes from λ=0.1 down to 1e-4), while the GD-based cost — and with it the
  paper-style certificate, 11,000+ noisy steps at λ=1e-4 (Finding 32) — grows like 1/λ. At the most accurate setting the gap is
  about 500×.
- The pass count is nearly independent of σ once σ ≥ 3; σ decides only how small a request needs no work at all (k=54 is already
  ε=0.78 at σ=30, λ=1e-3) and how much accuracy the perturbation costs.

**Sequential requests** (`cu-opseq-mnist`; cut by the time limit after 12 of 18 runs, 2 seeds per setting, 0 errors; Corollary to
Theorem 9). 40 successive requests at σ=10, each served by warm-started L-BFGS until the retain gradient of the current data
passes the ε=1 check:

| setting | passes per request (mean, min–max) | retrain from zero, same rule | ε before / after each request | after 40 requests: acc vs retrained |
|---|---|---|---|---|
| λ=1e-3, 54 random | 13.0 (13–13) | 40–43 | 2.0–2.1 / ≤ 0.66 | 0.8790 vs 0.8790 (2,160 deleted) |
| λ=1e-3, 54 from one class | 13.0 (13–13) | 40–44 | 5.7–7.2 / ≤ 0.84 | 0.8783 vs 0.8783 |
| λ=1e-3, 540 random | 20.1 (19–26) | 38–44 | 7.5–9.4 / ≤ 0.97 | 0.8748 vs 0.8747 (21,600 deleted, 40% of the data) |
| λ=1e-2, 54 random | 7.1 (7–8) | 19 | 2.7–2.8 / ≤ 0.70 | 0.8085 vs 0.8085 |
| λ=1e-2, 54 from one class | 7.7 (7–13) | 19–25 | 12.6–14.7 / ≤ 0.98 | 0.8056 vs 0.8056 |
| λ=1e-2, 540 random | 9.6 (7–14) | 19 | 10.1–11.2 / ≤ 0.99 | 0.8101 vs 0.8101 |

- The cost per request is flat over 40 requests — nothing accumulates, as the corollary says — and every intermediate model
  passes the ε=1 check. The distance to the exact minimiser of the current retain objective stays at 0.3–16 × 10⁻³ (weight norm
  8–36) from the first request to the last.
- Each request costs 2–3× less than retraining to the same standard (13–20 vs 40–44 passes; 7–10 vs 19). The saving is modest
  because L-BFGS retraining is itself cheap; batching requests would be cheaper still (a single 10% deletion took 25 passes,
  Finding 31, against 10 × 20 for ten separate 1% requests).
- Transfer features (`cu-opseq-tl`, 3 seeds, 0 errors; 40 requests of 540 random samples, λ=1e-3, σ=1 — the level CIFAR-100
  tolerates, at which each request starts from ε ≈ 73–110): CIFAR-10 feats 34.8 passes per request (31–46) against 60–67 to
  retrain; CIFAR-100 feats 13.0 (13–13) against 29–31. ε after every request ≤ 0.97; accuracy after 21,600 deletions 0.8089 vs
  0.8089 and 0.4529 vs 0.4530; no upward trend in cost. Same ~2× saving per request as on MNIST.
- The pass counts here are in units of the 4-iteration L-BFGS chunk used between checks (so the minimum is 7 or 13); a
  finer-grained stopping rule would lower them slightly.

**Finding 31 on transfer features** (`cu-op-tl`, ResNet-18 features + linear head, 3 seeds, 0 errors). Passes to ε=1, unlearn /
retrain with the same optimiser, random forget sets. σ chosen as the largest tested value with ≤ 0.005 accuracy loss:

| setting | σ (acc. loss) | k=54: L-BFGS | Newton-CG | k=10%: GD | L-BFGS | Newton-CG |
|---|---|---|---|---|---|---|
| CIFAR-10, λ=1e-3 | 10 (−0.005) | 17 / 55 | 9 / 36 | 878 / 1446 | 33 / 50 | **14** / 33 |
| CIFAR-10, λ=1e-2 | 10 (−0.002) | 11 / 21 | 5 / 13 | 93 / 165 | 13 / 23 | **7** / 13 |
| CIFAR-100, λ=1e-3 | 1 (−0.001) | 13 / 29 | 8 / 17 | 1296 / 1992 | 19 / 31 | **12** / 17 |
| CIFAR-100, λ=1e-2 | 1 (0) | 7 / 13 | 5 / 9 | 137 / 220 | 7 / 13 | **5** / 9 |

- Same result as MNIST: a random 10% forget set is certified at ε=1 in 5–14 Newton passes with the retrained model's accuracy;
  the paper-style certificate needs 727 / 64 (CIFAR-10) and 1214 / 127 (CIFAR-100) noisy full-batch steps for the same request
  (Finding 30) — 9–100× more.
- The tolerable perturbation depends on the dimension: on CIFAR-100 (51,300 parameters) σ=10 costs 0.09 accuracy (0.396 vs 0.484)
  and σ=100 destroys the model, so σ=1 must be used and "no removal" is never enough (ε₀ = 16–310). The removal is still cheap
  because the optimiser converges in a handful of passes from the warm start regardless of ε₀.
- Rule for the tolerable perturbation (Theorem 9, Remark 5): the perturbation shifts the model by ≈ σ√p/(λn) (measured 15.6–50.1
  against predicted 15.9–50.3), i.e. a relative noise level s_OP = σ√p/(λn‖w‖). At σ=10, λ=1e-3: 0.66 (MNIST), 0.60 (CIFAR-10),
  1.9 (CIFAR-100). Accuracy holds up to s_OP ≈ 0.6 — the same order as the s ≤ 1 tolerated by noisy fine-tuning in Finding 32.
- The saving over the best retraining shrinks on the harder problem: 1.9–4× on CIFAR-10, 1.4–2.2× on CIFAR-100 (Newton 12 vs 17 at
  10%, λ=1e-3), because second-order retraining from zero is itself only 9–41 passes.

## Finding 32 — regime map of the paper-style certificate over regularisation and noise (`cu-map-mnist`, 3 seeds, 0 errors)
Seven values of λ from 1e-4 to 0.1 and four noise levels s·‖w‖/√d, MNIST; certified noisy steps with Theorem 8 (plus ~11 passes
to compute the bound), divided by GD retraining steps to within 0.002 accuracy. Accuracy after unlearning in brackets when it
differs from the retrained model by more than 0.002.

| λ | accuracy | GD retrain steps | 1%: s=0.03 | s=0.3 | s=1 | 10%: s=0.03 | s=0.3 | s=1 |
|---|---|---|---|---|---|---|---|---|
| 1e-4 | 0.911 | 2445 | 5.5 | 3.1 | 1.9 (−0.003) | 6.9 | 4.6 | 3.4 (−0.004) |
| 3e-4 | 0.899 | 1090 | 3.7 | 1.9 | 1.0 (−0.005) | 4.7 | 2.9 | 2.0 (−0.003) |
| 1e-3 | 0.881 | 508 | 2.1 | 1.0 | 0.45 (−0.006) | 2.7 | 1.6 | 1.0 (−0.004) |
| 3e-3 | 0.852 | 218 | 1.5 | 0.67 | 0.27 (−0.004) | 2.0 | 1.1 | 0.68 (−0.008) |
| 1e-2 | 0.808 | 78 | 1.3 | 0.59 | 0.28 (−0.003) | 1.7 | 1.0 | 0.61 (−0.011) |
| 3e-2 | 0.764 | 32 | 1.4 | 0.76 | 0.48 (−0.008) | 1.7 | 1.1 | 0.75 (−0.013) |
| 1e-1 | 0.738 | 9 | 2.4 | 1.7 | 1.4 (−0.011) | 2.8 | 2.0 | 1.7 (−0.006) |

- The certificate is most competitive in the middle (λ = 3e-3 … 3e-2): there a 1% deletion costs 0.6–0.8× GD retraining at s=0.3 and
  a 10% deletion ≈ 1×. At weak regularisation — where the model is most accurate — it is 3–7× more expensive, because GD
  retraining reaches its accuracy long before it converges while the certificate must contract all the way to the noise scale. At
  very strong regularisation retraining takes 9 steps and nothing can beat it.
- The model tolerates far more noise than used so far: s=1 (noise as large as the weights) costs 0.003–0.006 accuracy for λ ≤ 3e-3
  and up to 0.013 at λ ≥ 1e-2. With it a 10% deletion reaches 0.6–0.75× GD retraining at λ = 3e-3 … 3e-2, at that accuracy price.
- There is no (λ, s) at which the paper's 10% forget set is certified both at full accuracy and clearly below GD retraining; and
  at λ ≤ 1e-3 every entry for k ≥ 1% is 5–380× the L-BFGS retraining cost of Finding 31 (≈ 45 passes; 19 at λ=1e-2, where the 10%
  entries are 2.5–7×).
- Theorem 8's gain over the gradient bound is largest at weak regularisation and small k (λ=1e-4, k=10, s=1: 641 vs 1523 steps;
  λ=1e-3, k=10, s=0.3: 63 vs 135) and vanishes at λ ≥ 3e-2 (≤ 1 step).

**Regime map on CIFAR-100 features** (`cu-map-tl`; cut by the time limit: CIFAR-100 only, 2 seeds, λ ≥ 3e-4, 0 errors). Certified cost
/ GD retraining, 1% and 10% deleted: λ=3e-4 (acc 0.544): s=0.3: 1.04 / 1.38, s=1: 0.71 / 1.05 but −0.03 accuracy; λ=1e-3 (0.486):
1.09 / 1.46 and 0.74 / 1.11 (−0.04); λ=1e-2 (0.450): 1.37 / 1.72 and 0.99 / 1.34 (−0.05). On this harder problem the noise
tolerance is lower (s=0.3 already costs 0.005–0.013, s=1 costs 0.03–0.06) and there is no setting where the certificate beats GD
retraining without losing accuracy.

**Regime map on CIFAR-10 features** (`cu-map-c10`, 3 seeds, 0 errors). Certified cost / GD retraining (accuracy change if > 0.002):

| λ | accuracy | GD retrain steps | 1%: s=0.03 | s=0.3 | s=1 | 10%: s=0.03 | s=0.3 | s=1 |
|---|---|---|---|---|---|---|---|---|
| 1e-3 | 0.809 | 660 | 1.6 | 0.71 | 0.30 (−0.011) | 2.0 | 1.1 | 0.68 (−0.013) |
| 3e-3 | 0.788 | 240 | 1.4 | 0.61 (−0.003) | 0.25 (−0.015) | 1.8 | 1.0 (−0.005) | 0.57 (−0.017) |
| 1e-2 | 0.761 | 75 | 1.4 | 0.65 (−0.004) | 0.32 (−0.018) | 1.8 | 1.0 | 0.61 (−0.023) |
| 3e-2 | 0.744 | 27 | 1.7 | 0.94 (−0.006) | 0.60 (−0.051) | 2.1 | 1.4 (−0.004) | 0.95 (−0.034) |

Between MNIST and CIFAR-100: a 1% deletion is certified at 0.6–0.7× GD retraining at s=0.3 for λ ≤ 1e-2, a 10% deletion at ≈ 1×;
s=1 buys 0.25–0.68× at the price of 0.011–0.023 accuracy. As on the other datasets, no cell certifies the 10% forget set clearly
below GD retraining at full accuracy.

## Finding 33 — the paper's own network is not a contraction after training: the convex certificate cannot be applied "locally" (`cu-local-mnist`, `cu-smoke20`; 2–3 seeds, 0 errors)
Test of the one assumption that would rescue a noisy-fine-tuning certificate in the non-convex case. Train the paper's MNIST
network (784-5-10, 3,985 parameters) on D and on D minus k samples with identical init and batch order, then run noiseless
full-batch GD with weight decay λ on the retain set from both and track the gap ‖A_t − B_t‖ / ‖A_0 − B_0‖. In a λ-strongly-convex
basin this is ≤ (1 − γλ)^t. Control: the same from w_D and a model retrained with a different seed. Also a 100-hidden network
(79,510 parameters; cut by the time limit after 2 seeds).

Gap ratio after 3000 steps (γ = 0.1), mean [min, max over seeds]:

| network, weight decay | convex bound | same seed, k=1 | k=54 | k=5400 | different seed | ‖w_3000‖ / ‖w_0‖ |
|---|---|---|---|---|---|---|
| 784-5-10, λ=5e-4 (training value) | 0.86 | 1.32 [0.66, 2.11] | 1.21 [0.65, 1.69] | 0.95 [0.55, 1.49] | 1.10 | 1.08 |
| 784-5-10, λ=1e-2 | 0.05 | 0.66 [0.33, 1.19] | 0.57 [0.09, 0.86] | 0.34 [0.09, 0.65] | 0.64 | 0.61 |
| 784-100-10, λ=5e-4 | 0.86 | 1.75 [1.63, 1.87] | 1.67 [1.58, 1.75] | 1.14 | 1.02 | 1.02 |
| 784-100-10, λ=1e-2 | 0.05 | 0.54 | 0.63 | 0.45 | 0.45 | 0.45 |

- With the weight decay the network was trained with, the gap does not shrink at all: it wanders between 0.55× and 2.1× of its
  initial size on the paper's net and **grows** steadily (1.6–1.9×) on the wider one. Gradient descent on the retain loss is not a
  contraction around the trained solution.
- With 20× stronger weight decay the gap shrinks to 0.34–0.66, but so does the gap to a model from a completely different seed
  (0.45–0.64), and both match the shrinkage of the weight norm itself (0.45–0.61). The two models are mostly not converging to
  each other (only the 10% pair on the small net falls somewhat faster, to 0.34, still 7× the convex bound); everything is being
  pulled toward the origin — and accuracy starts to drop (0.897 → 0.890; 0.975 → 0.967).
- For the first ~100 steps the gap does follow the convex rate (0.91 vs 0.905 at t=100, λ=1e-2), then departs: the local
  quadratic picture is valid only over distances far too short to drive the gap down to the noise scale.
- On the wider net the initial gap is the same whether 1 or 54 samples are removed (0.22 vs 0.27): it is dominated by
  run-to-run divergence, not by the deletion — the same observation as Finding 16.
- Consequence: Theorems 1, 4, 5, 7, 8 need a contraction factor c < 1 that holds for the pair (w_D, w_R). For these networks
  no such factor exists at their training regularisation, so the convex-case certificate has no "local" non-convex version; the
  only assumption-free route remains the paper's, which Theorem 6 shows must discard the model.

## Finding 34 — audit of the final-gradient certificate: the residual depends on the noise, and the certificate of Finding 31 understates ε by up to √2 (`cu-opaudit-mnist`, `cu-opaudit2-mnist`; 51 runs of 1500 draws, 0 errors)
> **Corrected 2026-12-20 (adversarial review).** The certificate used in this finding (Theorem 9: objective perturbation + small final gradient, any optimiser) is **not proved** for arbitrary
> optimisers, and a counterexample shows it is false in general; the √2 / fixed-regulariser rule of Finding 34 is a heuristic, not a fix. Pass counts and accuracies below are measured and stand;
> the words "certified at ε=1" do not. A provable replacement is Theorem 10 (Finding 41): same optimisers, fresh noise added to the output, slightly tighter stopping rule.

Theorem 9 was restated from Guo et al. with one step taken on trust: that the removal residual u acts as a fixed shift of the
perturbation b. The audit draws b 1500 times, trains, and maps each output back to b̂ = b − u (the perturbation for which that
output would be the exact retrained minimiser; for a truly retrained model b̂ = b).

- The residual is not a fixed vector. It is a mean part ū plus a part proportional to b itself, of norm (k/n)·σ·√p: measured
  0.446 / 1.485 / 4.437 / 14.777 against predicted 0.443 / 1.477 / 4.430 / 14.767 (λ=1e-2; within 12% at λ=1e-3). Reason: with no
  removal, ∂u/∂b = H_f·H_D⁻¹ ≈ (k/n)·I in the many flat directions.
- So b̂ ≈ (1 − k/n)·b − ū: the unlearned model's distribution is a *rescaled* Gaussian, not just a shifted one, and the change of
  scale in p = 7,850 dimensions is itself distinguishable. This is the Jacobian term of classical objective perturbation, which the
  shift argument drops (`PROOFS.md`, correction after Theorem 9, Proposition 3).
- To second order the true distinguishability is μ² = ‖ū‖²/σ² + 2·(random part)²/σ², while the certificate uses
  ‖u‖²/σ² = ‖ū‖²/σ² + 1·(random part)²/σ². Corrected / naive μ in the audited settings: 1.01–1.39 (worst: σ=30, k=30, where the
  residual is almost entirely b-dependent). The factor is at most √2.
- What the threshold tests saw: a one-dimensional test along ū measures only the shift (μ̂ = 0.11–0.87, below the naive 0.23–1.70),
  and the empirical lower bounds on ε (0.09–1.66) are far below the claims (1.4–8.6). So no violation is *observed*; the gap is
  established by the measured structure of the residual, not by an attack — an attack would have to test the norm of b̂.
- Consequence for Finding 31: every "certified at ε=1" there should be read as "at most ε ≈ 1.4", or the stopping threshold divided
  by √2. For second-order optimisers that costs at most a pass or two (their residual drops by orders of magnitude per step); for the
  "no removal needed" cases (k=10 at σ=10, where naive ε₀ = 0.83) it means some are no longer free. A direct measurement of the
  cost with the tightened threshold is in Finding 31's correction (0–2 extra passes); the residual's structure after a Newton
  removal, and a fixed-regulariser variant that should remove the b-proportional term, are running.
- Robustness of the measurement: a second run with a 1000× looser training tolerance (`cu-opaudit3-mnist`, same draws) reproduces
  every number above to 3 digits, so the b-proportional component is not an artefact of how exactly w_D(b) is solved.
- **The fix works (local audit, `analysis/theory/fixedreg_audit_local.py`: scikit-learn digits, n=1500, p=650, σ=1, 2000 draws of b; the
  full Jacobian A = ∂u/∂b is estimated by regressing the residual on b).** With the regulariser rescaled after deletion, A is
  (k/n)·I to within noise: Frobenius norm 0.258 / 2.551 against (k/n)·√p = 0.255 / 2.550 for k = 15 / 150 at λ=1e-2, and all 650
  singular values are of comparable size. With the regulariser kept fixed (Proposition 4), ‖A‖_F drops to 0.050 / 0.330 (5–8×
  smaller) and A is low-rank (48 / 68 singular values above a tenth of the largest, instead of 650). At λ=1e-3 the drop is
  smaller (0.339 → 0.229, 2.625 → 0.847), because the forget samples' own curvature matters more when the regulariser is weak —
  but the full-rank (k/n)·I component is gone there too (28 / 111 significant directions). Price, as predicted: the mean residual
  is larger (ε before removal 81.6 vs 56.7 for 10% at λ=1e-2; 43.1 vs 39.9 at λ=1e-3).
- **Same at MNIST scale** (`cu-opaudit5-mnist`, 3 seeds × 1500 draws, n=6000, p=7850, 0 errors). b-dependent part of the residual,
  fixed vs rescaled regulariser, and the resulting correction factor on ε (Proposition 3):

  | setting | random part: fixed / rescaled | correction factor: fixed / rescaled |
  |---|---|---|
  | no removal, λ=1e-2, σ=10, k=30 | 0.26 / 4.44 | 1.001 / 1.21 |
  | no removal, λ=1e-2, σ=10, k=100 | 0.67 / 14.78 | 1.002 / 1.33 |
  | no removal, λ=1e-3, σ=10, k=30 | 1.29 / 4.61 | 1.07 / 1.31 |
  | no removal, λ=1e-3, σ=30, k=30 | 3.14 / 13.63 | 1.19 / 1.39 |
  | after Newton, λ=1e-2, σ=10, k=300 | 0.085 / 0.13 | 1.04 / 1.18 |
  | after Newton, λ=1e-3, σ=10, k=300 | 0.54 / 0.60 | 1.26 / 1.35 |

  With the fixed regulariser the Jacobian gap all but disappears at λ=1e-2 (factor ≤ 1.002 before removal) and is roughly halved at
  λ=1e-3. After a Newton removal the b-dependence comes mostly from the optimiser's own truncation, which the regulariser choice
  does not change much — there the protection is the margin below the threshold, not the regulariser.
- **After an actual removal** (`cu-opaudit4-mnist`, 3 seeds × 1500 draws, MNIST subset n=6000, 300–600 deletions, target ε=1 with
  the published rule; "random part" = b-dependent part of the residual, corrected ε from Proposition 3):

  | removal | passes | residual norm (threshold) | mean part / random part | ε published rule | ε corrected |
  |---|---|---|---|---|---|
  | GD, λ=1e-2, σ=10, k=300 | 79 | 2.00 (2.05) | 0.34 / 1.97 | 0.98 | **1.37** |
  | Newton, λ=1e-2, σ=10, k=300 | 6 | 0.21 | 0.16 / 0.13 | 0.10 | 0.12 |
  | Newton, λ=1e-2, σ=10, k=600 | 6 | 0.32 | 0.22 / 0.23 | 0.15 | 0.19 |
  | Newton, λ=1e-2, σ=3, k=300 | 6 | 0.16 (0.61) | 0.16 / 0.05 | 0.27 | 0.28 |
  | Newton, λ=1e-3, σ=10, k=300 | 11.4 | 0.66 | 0.28 / 0.60 | 0.32 | 0.44 |
  | Newton, λ=1e-3, σ=10, k=600 | 11.9 | 0.94 | 0.63 / 0.70 | 0.46 | 0.57 |

  Gradient descent stops exactly at the threshold with a residual that is 98% b-dependent, so it realises the worst case: its
  "ε = 1" is ε ≈ 1.4. Newton's residual also has a large b-dependent share (correction factor 1.04–1.35), but it lands 2–10× below
  the threshold, so the corrected ε is 0.12–0.57 — still well under 1. This is the direct confirmation that Finding 31's
  second-order numbers hold under the corrected accounting, and that its GD rows do not.
- **Post-removal structure with the Jacobian estimated directly** (`analysis/theory/postremoval_audit_local.py`; digits, n=1500, p=650,
  σ=1, 1500 draws per cell, removal to the published ε=1 threshold; A fitted by regression, "unexplained" = part of the residual
  that no affine function of b accounts for). Corrected / published ε:

  | optimiser | rescaled regulariser (k=15 / 150 at λ=1e-2; at λ=1e-3) | fixed regulariser |
  |---|---|---|
  | GD (stops at the threshold) | 1.00 / **1.17**; 1.09 / **1.36** | 0.99 / 0.99; 1.00 / 1.01 |
  | L-BFGS | 0.14 / 0.86; 0.68 / 0.51 | 0.15 / 0.28; 0.60 / 0.28 |
  | Newton-CG | 0.41 / 0.63; 0.38 / 0.75 | 0.40 / 0.66; 0.36 / 0.38 |

  (a) With the fixed regulariser even plain GD is within 1% of its claim: the b-dependence of a GD residual is the (k/n)·I term
  carried through the iterations, and Proposition 4 removes it at the source. (b) For Newton and L-BFGS the fitted Jacobian gives
  a correction of at most 9% and a corrected ε of at most 0.86 in every cell; the larger factors in the MNIST table above
  (1.04–1.35) are upper estimates that count the whole fluctuation of the residual as b-linear. (c) The non-affine part of the
  residual is small (≤ 0.05 against a threshold of 0.205), so the affine model behind Proposition 3 is adequate here.
- **Recommended rule after all of the above:** objective perturbation with the regulariser kept fixed, a second-order optimiser,
  and the stopping threshold divided by √2. (Heuristic, see the note at the top.) The fixed regulariser alone still leaves factors of 1.19–1.26 at λ=1e-3;
  together they cost up to 5 extra passes over Finding 31's numbers.
- **The recommended rule end to end** (`cu-op-rec-mnist`, 6 seeds incl. 3 fresh ones, 0 errors): fixed regulariser, stopping
  threshold divided by √2, target ε=1. Passes unlearn / retrain (same rule), MNIST, σ=10:

  | k | ε before removal (λ=1e-3 / 1e-2) | λ=1e-3: L-BFGS | Newton-CG | GD | λ=1e-2: L-BFGS | Newton-CG | GD |
  |---|---|---|---|---|---|---|---|
  | 10 | 0.8 / 1.3 | 6 / 44 | 5 / 50 | 8 / 1591 | 7 / 25 | 5 / 18 | 11 / 172 |
  | 54 | 2.0 / 3.7 | 13 / 44 | 9 / 50 | 112 / 1590 | 7 / 25 | 6 / 18 | 32 / 172 |
  | 540 | 8.9 / 23 | 20 / 44 | 13 / 50 | 345 / 1575 | 14 / 24 | 7 / 18 | 66 / 171 |
  | 5400 (10%) | 68 / 215 | 27 / 42 | **20** / 48 | 612 / 1432 | 14 / 19 | **11** / 17 | 101 / 155 |

  Accuracy equals the retrained model's in every cell (0.877–0.879 and 0.803–0.808; the 10% rows are 0.001–0.005 lower than with the
  rescaled regulariser because the reference itself is more strongly regularised). At σ=30 (accuracy −0.015 / −0.003): Newton 1 / 3 /
  10 / 13 and 1 / 5 / 6 / 7 passes; a 10-sample request needs no work at either λ.
  Compared with Finding 31's original numbers (15 and 7 Newton passes at 10%), the fully corrected certificate costs 20 and 11:
  still 1.5–2.4× below the best retraining and 6–40× below the paper-style certificate (813 / 70 noisy steps, Finding 30) — and with
  GD allowed again as a valid, if slow, optimiser (its residual no longer carries the b-proportional term).
- The recommended rule on transfer features (`cu-op-rec-tl`, 3 seeds, 0 errors), Newton passes unlearn / retrain for a 10% deletion
  (in brackets: Finding 31's uncorrected numbers): CIFAR-10 feats λ=1e-3 σ=10: 19 / 32 (14 / 33); λ=1e-2 σ=10: 8 / 13 (7 / 13);
  CIFAR-100 feats λ=1e-3 σ=1: 13 / 17 (12 / 17); λ=1e-2 σ=1: 8 / 9 (5 / 9). Accuracy equals the retrained model's in every cell; the
  fixed regulariser costs 0.002–0.023 accuracy at 10% (largest on CIFAR-100 at λ=1e-2, 0.422 vs 0.445). On the harder CIFAR-100
  problem the saving over the best retraining is now small (1.1–1.6× for 10%); for 54 deletions it is 2–3× everywhere.
- One accountant for both families (`PROOFS.md`, remark before Proposition 4): Proposition 3 is a zCDP-type bound, so the
  objective-perturbation family can use the same ρ = 0.0306 budget as the noisy-fine-tune family instead of the classical
  constant 4.88. The admissible shift/noise ratio rises from 0.205 to 0.247, so the corrected rule (with the √2 factor) is
  ‖u‖/σ ≤ 0.175 — only 15% tighter than the published threshold, not 29%. The runs above used the more conservative 0.145.
- Status of the theorem: proved for b-independent residuals; for affine residuals correct with the √2 safety factor to second
  order; for a general optimiser path it needs a bound on log|det(I − ∂u/∂b)| that we do not have. Guo et al.'s published proof
  uses the same shift argument.

## Finding 35 — scaling with dataset size: more data helps the paper-style certificate only logarithmically; second-order removal is flat (`cu-nscale-mnist`, 3 seeds, 0 errors; Corollary 7d in `PROOFS.md`)
Random subsets of MNIST, n = 3,000 … 54,000, λ=1e-3, noise s = 0.3 (paper-style) and the same relative level s_OP = 0.3 for
objective perturbation (σ = 0.25 … 4.5). GD retraining to within 0.002 accuracy takes 470–515 steps at every n.

| n | accuracy | 10% deleted: Δ bound | noisy steps K | ε, no removal | Newton unlearn / retrain | 54 deleted: Δ | K | ε, no removal | Newton |
|---|---|---|---|---|---|---|---|---|---|
| 3,000 | 0.874 | 3.11 | 1253 | 167 | 22 / 51 | 1.26 | 1028 | 72 | 16 / 51 |
| 6,000 | 0.878 | 2.22 | 1167 | 123 | 20 / 49 | 0.71 | 881 | 40 | 15 / 50 |
| 12,000 | 0.880 | 1.60 | 1087 | 95 | 17 / 49 | 0.31 | 678 | 18 | 13 / 50 |
| 24,000 | 0.880 | 1.07 | 988 | 70 | 17 / 49 | 0.17 | 522 | 9.7 | 13 / 50 |
| 54,000 | 0.881 | 0.70 | 882 | 57 | 15 / 49 | 0.072 | 321 | 4.2 | 10 / 50 |

- Paper-style certificate: the sensitivity bound follows the predicted laws — ×4.4 smaller for 18× more data at a fixed fraction
  (prediction √18 = 4.2), ×17.5 at a fixed k (prediction 18) — and the step count falls by 80–99 per doubling of n at 10% (prediction
  87) and by ~170 at k=54 (prediction 174). Since retraining stays at ~500 steps, a 10% deletion goes from 2.4× retraining at
  n=3,000 to 1.7× at n=54,000: extrapolating the logarithm, parity would need about 20× more data still (K = 500 at n ≈ 10⁶).
- Final-gradient certificate: at a fixed number of deletions ε with no removal falls like 1/n (72 → 4.2, prediction 4.0); at a fixed
  10% it only approaches the floor c·f·√p ≈ 43 (167 → 57). The Newton cost is flat: 15–22 passes to remove 10% and ~50 to retrain
  at every n — the removal is 2.3–3.3× cheaper than retraining and that ratio does not depend on the dataset size.
- Transfer features (`cu-nscale-tl`, 3 seeds, 0 errors; n = 3,000 … 45,000) follow the same laws. CIFAR-10 feats, λ=1e-3: K at 10%
  1217 → 903 (−62, −35, −148, −76 per doubling; prediction 87), at k=54 997 → 325; ε₀ at k=54 64 → 4.3 (prediction 4.3); Newton 15–20 vs 35–38
  at every n. CIFAR-100 feats: K at 10% 1623 → 1300, Newton 11–16 vs 17–21 — but here accuracy itself still grows strongly with n
  (0.30 → 0.48), so "more data" changes the problem, not just the cost.
- λ=1e-2 shows the same laws: K 108 → 73 at 10% (−8 to −9 per doubling; prediction 9), ε₀ 86 → 47, Newton 7–8 vs 16–17.

## Finding 36 — cost against the privacy target: the paper-style certificate pays ln(1/ρ) steps, second-order removal is nearly flat (`analysis/theory/eps_sweep_local.py`, `cuframe`; scikit-learn digits, 3 seeds — a small local problem)
> **Corrected 2026-12-20 (adversarial review).** The certificate used in this finding (Theorem 9: objective perturbation + small final gradient, any optimiser) is **not proved** for arbitrary
> optimisers, and a counterexample shows it is false in general; the √2 / fixed-regulariser rule of Finding 34 is a heuristic, not a fix. Pass counts and accuracies below are measured and stand;
> the words "certified at ε=1" do not. A provable replacement is Theorem 10 (Finding 41): same optimisers, fresh noise added to the output, slightly tighter stopping rule.

Everything above is at ε=1. With the framework library the target can be swept. Digits (n=1500, p=650), λ=1e-2, δ=1e-5,
10% deleted; passes unlearn / retrain with the same rule:

| ε (ρ) | noisy fine-tune, Theorem 8 bound | obj. perturbation + GD | + L-BFGS | + Newton-CG |
|---|---|---|---|---|
| 0.1 (0.00043) | 142 / 138 | 114 / 167 | 19 / 26 | 12.7 / 17.3 |
| 0.3 (0.0033) | 116 / 138 | 94 / 145 | 19 / 20 | 11.7 / 17 |
| 1 (0.0306) | 88 / 138 | 73 / 122 | 19 / 20 | 8.7 / 16 |
| 3 (0.224) | 63 / 138 | 54 / 102 | 13 / 20 | 7 / 12.3 |
| 10 (1.78) | 38 / 138 | 35 / 81 | 7 / 14 | 6 / 11 |

- Noisy fine-tuning: K = ln(1 + Δ²/(2s²ρ))/(2 ln(1/c)), so each tenfold tightening of ε (ρ smaller by ~71× between ε=1 and 0.1) adds
  ln 71/(2 ln(1/c)) steps: predicted 54 here, measured 54 (88 → 142). At MNIST's λ=1e-3 the same formula gives +534 steps per decade
  (≈ 1350 instead of 813 for the 10% request at ε=0.1): strong privacy is expensive for anything GD-based.
- GD under objective perturbation shows the same slope (73 → 114), confirming once more that the cost is the optimiser's, not the
  certificate's.
- Newton goes from 6 passes at ε=10 to 13 at ε=0.1 — two orders of magnitude in ε for a factor 2 in cost — because each step
  squares the residual. Its advantage over retraining is roughly constant (1.4–1.8×) across the whole range.
- At MNIST scale, from the Theorem 8 bounds already measured (`cu-sc-mnist`, random sets, s=0.3; K depends on ε only through ρ, so
  no new run is needed): noisy steps for k = 54 / 540 / 5400 at ε = 0.1 / 0.3 / 1 / 3 / 10 —
  λ=1e-3: 729 / 477 / 220 / 63 / 10; 1018 / 763 / 487 / 253 / 75; 1323 / 1068 / 790 / 541 / 293 (GD retraining ≈ 505).
  λ=1e-2: 61 / 36 / 13 / 3 / 1; 90 / 64 / 37 / 16 / 4; 120 / 95 / 66 / 41 / 18 (GD retraining ≈ 77).
  So at ε=0.1 the 10% request costs 2.6× GD retraining at λ=1e-3 (1.6× at ε=1), and only at ε ≥ 3 does it drop near or below
  retraining.
- Objective perturbation at MNIST scale (`cu-op-eps-mnist`, 3 seeds, 0 errors; ε=1 rows from `cu-op-rec-mnist`, same seeds;
  recommended rule, σ=10, classical constant). 10% deleted, passes unlearn / retrain:

  | ε | λ=1e-3: noisy fine-tune | GD | L-BFGS | Newton | λ=1e-2: noisy fine-tune | GD | L-BFGS | Newton |
  |---|---|---|---|---|---|---|---|---|
  | 0.1 | 1323 | 1062 / 1948 | 38 / 49 | 25 / 53 | 120 | 147 / 205 | 20 / 25 | 13 / 18 |
  | 0.3 | 1068 | 842 / 1702 | 32 / 47 | 23 / 51 | 95 | 125 / 181 | 18 / 25 | 12 / 18 |
  | 1 | 790 | 609 / 1432 | 26 / 41 | 20 / 47 | 66 | 101 / 155 | 14 / 19 | 11 / 17 |
  | 3 | 541 | 411 / 1187 | 24 / 37 | 13 / 44 | 41 | 80 / 132 | 14 / 19 | 7 / 16 |
  | 10 | 293 | 226 / 918 | 20 / 35 | 10 / 37 | 18 | 58 / 107 | 12 / 19 | 7 / 15 |

  (noisy fine-tune: steps only, computed from the formula; ~6–11 passes for the bound come on top.) Same picture as on digits:
  Newton pays 2–2.5× for a 100× tighter ε; the GD-based routes pay ~1000 extra steps at λ=1e-3. Ratio noisy steps / Newton passes:
  29× at ε=10, 40× at ε=1, 53× at ε=0.1 (λ=1e-3); 2.6×, 6×, 9× (λ=1e-2). Newton against Newton retraining: 2.1–3.7× (λ=1e-3),
  1.4–2.3× (λ=1e-2); at λ=1e-3 the saving shrinks as ε tightens. Accuracy is within 0.0002 of the retrained model throughout.
  Small requests: at ε=3 deleting 54 samples needs no work at λ=1e-3 (nor 10 samples at either λ); at ε=0.1 they take 7–14 passes.
- CIFAR-10 features (`cu-op-eps-c10`, 3 seeds, 0 errors). Recommended rule, λ=1e-3, σ=10, 10% deleted, passes unlearn / retrain at ε = 0.1 / 0.3 / 1 / 3 / 10:
  Newton 22/39, 22/38, 19/32, 12/27, 9/27; L-BFGS 50/60, 38/56, 36/54, 32/46, 19/38; GD 1099/1892, 878/1648, 643/1380, 441/1137, 251/873.
  54 deleted, Newton: 14/43, 12/40, 9/37, 5/31, 1/29. Saving over Newton retraining 1.7–3.0× (10%) and 3–29× (54). Accuracy within 0.0002 of retraining.
- CIFAR-100 features (`cu-op-eps-tl`; stopped at the 12 h limit with CIFAR-100 done — 2–3 seeds per cell, 0 errors — and CIFAR-10 not started; rerun as
  `cu-op-eps-c10`). Recommended rule, λ=1e-3, σ=1 (the level that costs no accuracy), 10% deleted, passes unlearn / retrain at ε = 0.1 / 0.3 / 1 / 3 / 10:
  Newton 15/18, 14/18, 13/17, 12/16, 8/12.7; L-BFGS 25/34, 25/31, 19/31, 19/25, 17/25; GD 1891/2375, 1655/2138, 1398/1879, 1164/1644, 911/1388.
  54 deleted, Newton: 10/20, 8/18, 8/18, 7/16, 6/13. Newton again pays about 2× for a 100× tighter ε, but on this problem it saves little over Newton
  retraining for 10% deletions (1.2–1.6×), and 2–2.3× for 54. Accuracy within 0.001 of the retrained model in all 20 cells.
- So the gap between the two families widens as the privacy target tightens: 6× at ε=10, 10× at ε=1, 11× at ε=0.1 on this
  small problem, and by the formula far more at weak regularisation.

## Finding 37 — is knowledge hidden in the weights? Not at the paper's noise; with much less noise, yes, almost all of it (`cu-hidden-mnist`, 3 seeds × 3 noise draws, 0 errors; Proposition 5)
Forget set = all of class 0. GradClip (budgets B=1 and 4) is applied to three models with the same noise: D (trained on all classes), R (never saw
class 0), U (untrained). Attacks on the released weights: multiply them by the best constant (chosen on validation); ridge probe on the last
hidden layer; relearning by SGD after rescaling. Paper's 784-5-10 network, B=1 (B=4 and the 100-hidden network behave the same way):

| noise | cos(output, D) | accuracy as released | after rescaling: D / R / U | class-0 recall after rescaling: D / R | accuracy after 10 relearning steps: D / R / U |
|---|---|---|---|---|---|
| paper's (ρ=1) | 0.007 | 0.11 | 0.12 / 0.12 / 0.12 | 0.09 / 0.11 | 0.19 / 0.19 / 0.19 |
| ÷10 | 0.06 | 0.10 | 0.13 / 0.13 / 0.13 | 0.08 / 0.15 | 0.22 / 0.21 / 0.20 |
| ÷30 | 0.17 | 0.10 | 0.17 / 0.15 / 0.12 | 0.13 / 0.03 | 0.32 / 0.30 / 0.18 |
| ÷100 | 0.49 | 0.11 | 0.34 / 0.33 / 0.11 | 0.26 / 0.00 | 0.70 / 0.62 / 0.16 |
| ÷300 | 0.86 | 0.11 | 0.70 / 0.65 / 0.12 | 0.82 / 0.00 | 0.84 / 0.76 / 0.19 |
| ÷1000 | 0.98 | 0.10 | 0.88 / 0.80 / 0.11 | 0.96 / 0.00 | 0.88 / 0.80 / 0.18 |
| none (clip only) | 1.00 | 0.10 | 0.90 / 0.81 / 0.11 | 0.97 / 0.00 | 0.88 / 0.80 / 0.22 |

- At the paper's noise the three starts are indistinguishable under every attack: overall-accuracy gaps ≤ 0.004 and class-0-recall gaps
  ≤ 0.03 on both networks. The model is gone, not hidden — for these attacks; a stronger one is limited only by Proposition 5's loose 0.71.
- With ÷300 or less noise (partly from ÷100 on the small net), accuracy as released stays at chance while the model — including the class that was to be forgotten — comes back
  by multiplying the weights by one number: 0.88 (small net) and 0.95 (wide net) at ÷1000, with class-0 recall 0.96–0.98 against 0.00 for R.
- Hence **chance accuracy is not evidence of erasure**; output metrics would have passed a model that had forgotten nothing. Cosine
  similarity does track what is recoverable.
- Between the two there is a grey zone (÷30: cos 0.17) where rescaling shows little but relearning is already faster than from scratch.
- Reading class-0 recall: on the wide net probes and relearning reach > 0.9 recall even for U and R, because class 0 is easy to learn from the
  attacker's own labelled data. The informative column is rescaling, which uses no class-0 training.
- **CIFAR-10 on ResNet features, 3-layer head** (`cu-hidden-tl`, B=4 and 49, 3 seeds × 3 draws, 0 errors): same result. Accuracy as released is
  0.10 at every noise level. After rescaling (D / R / U, B=4): paper's noise 0.11 / 0.11 / 0.11; ÷100 0.13 / 0.13 / 0.11; ÷300 0.39 / 0.35 / 0.11;
  ÷1000 0.80 / 0.73 / 0.11; clip only 0.87 / 0.79 / 0.12 (trained model: 0.87), with class-0 recall 0.79 and 0.89 for D at ÷1000 and clip only against
  0.00 for R. At the paper's noise the gaps between starts are ≤ 0.003 (accuracy) and ≤ 0.007 (class-0 recall).
- **One number predicts it** (Proposition 6): the weight signal-to-noise ratio s = κ·s₀ after dividing the noise by κ, with s₀ computed from the
  hyper-parameters alone (0.0013–0.0062 in the six configurations). Predicted cosine s/√(1+s²) matches the measurement within 0.008 in all 48
  (configuration, noise) pairs. Recovery by rescaling is negligible for s ≲ 0.2, partial around s ≈ 0.5–1 and nearly complete for s ≳ 3.
  So whether a clip-and-noise release hides a model can be read off its hyper-parameters, without an attack.
- No hyper-parameter choice can avoid this (Corollary to Proposition 6): s ≤ √(ρ/2p) for every T, γ, λ, C0, C1. The paper's configurations sit at about half
  of that limit. Its comparison of noise *per iteration* (Table 1) hides this: at the paper's optimal T the accumulated noise is twice that of one step (λ=0).
- **Other ways of cutting weights do not erase either** (`analysis/theory/clip_types_local.py`; scikit-learn digits, 64-64-10 net, class 0 forgotten, 5 seeds;
  small local check, no noise). Accuracy / class-0 recall after the best rescaling, then after 20 SGD steps on data *without* class 0:
  norm clip 0.97 / 1.00 → 0.97 / 1.00; value clip at 3% of the largest weight 0.64 / 0.88 → 0.93 / 0.82; value clip to (almost) only the signs
  0.61 / 0.82 → 0.91 / 0.66; pruning 90% 0.80 / 0.93 → 0.94 / 0.96; pruning 99% 0.19 / 0.46 → 0.27 / 0.14. A model that never saw class 0 has recall 0.00
  after rescaling (0.10 at 99% pruning). Value clipping and pruning do lose information, but the signs alone still hold most of the forgotten class.
- **Correction to Finding 8 (and Bottom line 4):** "the C0 clip alone destroys the network" is true of its outputs only. The clip is a
  rescaling and can be undone; the noise (and, in configurations with large γλ, the decay) is what erases.

## Finding 38 — memorised facts vs a learned rule: "still answers correctly" means a failure in one case and nothing in the other (`analysis/arithmetic/modarith_unlearn_local.py`, 3 seeds, local; no certificates here)
Task a + b mod 59, small MLP (39k weights), half of the table for training, 10% of those pairs to forget. Two moments of the same training run: step 300
(training pairs memorised, unseen pairs 0%) and step 2500 (rule learned, unseen pairs 100%). D = trained with, R = trained without the forget pairs.
Attack: rescale, relearn one half of the forget pairs, test on the other half. Accuracy, mean of 3 seeds (chance 0.017):

| model | memorised: retain / forget / unseen | after attack (held-out half) | rule learned: retain / forget / unseen | after attack |
|---|---|---|---|---|
| D | 1.00 / 1.00 / 0.00 | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 |
| R (target behaviour) | 1.00 / 0.00 / 0.00 | 0.00 | 1.00 / 1.00 / 1.00 | 1.00 |
| keep training on retain (200 steps) | 1.00 / 0.48 / 0.00 | 0.45 | 1.00 / 1.00 / 1.00 | 1.00 |
| gradient ascent on forget (≤ 500 steps) | 1.00 / 0.12 / 0.00 | 0.12 | 1.00 / 0.57 / 0.86 | 0.65 |
| clip only (×0.01) | 0.02 / 0.02 / 0.02 | 1.00 | 0.02 / 0.02 / 0.02 | 1.00 |
| clip + noise (paper-level SNR 0.006) | 0.02 / 0.01 / 0.02 | 0.00 | 0.01 / 0.02 / 0.02 | 0.01 |

- The right target for forget accuracy is what R does: 0.00 for memorised pairs, 1.00 once the rule is known. Driving forget accuracy down in the second
  case is over-forgetting: gradient ascent damages the rule itself (unseen pairs 1.00 → 0.86) and makes the model *easier* to tell from R.
- Forgetting is incomplete for both cheap methods on memorised pairs (0.48 and 0.12 left, against 0.00 for R; gradient ascent ran into its step limit).
- This attack found nothing hidden beyond what was already visible for those two methods (0.45 vs 0.48; 0.12 vs 0.12). Clipping hides everything, as in Finding 37.
- **Same accuracy, but not the same model** (`analysis/arithmetic/modarith_trace_local.py`, 3 seeds). Membership test per pair: is the loss lower on the forget pairs
  than on never-seen pairs? AUC for D at steps 300 / 1500 / 2000 / 2500 / 3500 / 5000: 1.00 / 1.00 / 0.97 / 0.93 / 0.88 / 0.85; for R: 0.49–0.53 on average
  (no signal, as it should be). From step 2000 on D is 100% correct on forget and unseen pairs alike, but its median loss is 100× lower on the pairs it was
  trained on at step 2000 and still 5× lower at 5000. So once the rule is learned, D passes every accuracy check and the deleted pairs are still
  identifiable from its confidence. The trace shrinks with further training (which here includes the forget pairs) but had not vanished by step 5000.
- **Training on the retain pairs alone fades the trace** (`analysis/arithmetic/modarith_fade_local.py`, 3 seeds). AUC after k retain-only steps, starting from the
  rule stage (step 2500), k = 0 / 30 / 100 / 200 / 500 / 1000: 0.93 / 0.84 / 0.74 / 0.67 / 0.58 / 0.54, accuracy 1.00 throughout. With the forget pairs kept
  in training the AUC was still 0.88 after 1000 steps. Starting from the memorised stage (step 300), k = 100 / 300 / 500 / 1000 / 2000:
  AUC 1.00 / 0.92 / 0.80 / 0.65 / 0.56 while forget accuracy goes 0.31 / 0.13 / 0.19 / 0.74 / 1.00: it first drops, then returns because the rule is learned.
  R's AUC is 0.49–0.52 on average after step 1000 (single runs 0.48–0.54), so by the last point the trace is at most slightly above the noise of this test.
  1000 steps is about 40% of retraining from scratch (R needs ≈ 2500 steps to reach 1.00).
  **Weight decay is most, not all, of the reason** (same script, retain-only phase with weaker decay, 3 seeds). AUC after 100 / 300 / 500 / 1000 steps:
  decay 1.0 (factor 0.997 per step): 0.74 / 0.63 / 0.58 / 0.54; decay 0.1: 0.87 / 0.82 / 0.77 / 0.63; none: 0.88 / 0.87 / 0.84 / 0.70. Without decay the trace
  barely moves for 300 steps. The later drop without decay coincides with the weights growing (norm 62 → 82) and the loss rising about tenfold between
  steps 500 and 1000 — possibly Adam becoming unstable at near-zero gradients rather than orderly forgetting; not investigated.
  The image networks above use about 100× weaker decay per step than the strongest setting here, so this fading should not be assumed for them.
  AUC on the loss is one attack; 0.54 is not a certificate.
- **Four operations** (`analysis/arithmetic/modarith_ops_local.py`, 3 seeds; add, subtract, multiply mod 59; XOR on 0–63; weights and per-pair losses saved in `results/modarith/`). Membership AUC of the
  deleted pairs against never-seen pairs, after the rule is learned (accuracy on deleted and never-seen pairs rounds to 100% in every row):

  | operation | before | + 200 steps on the rest | + 1,000 steps | retrained without them | steps to retrain |
  |---|---|---|---|---|---|
  | add | 0.932 | 0.670 | 0.544 | 0.510 | 2500–3200 |
  | subtract | 0.942 | 0.686 | 0.550 | 0.483 | 3000–3600 |
  | multiply | 0.919 | 0.656 | 0.532 | 0.513 | 2500–3400 |
  | XOR | 0.827 | 0.534 | 0.516 | 0.495 | 1000–1100 |

  1,000 steps is 28–40% of retraining for the first three but about 100% for XOR, which is learned faster; there 200 steps (about 20%) already gives 0.534. Single retrained seeds range over
  0.453–0.528, so small differences from 0.5 mean little. Pictures: `figures/arith_grid_add.png`, `figures/arith_grid_ops.png`.
- **Larger models, addition only** (`analysis/arithmetic/modarith_big.py`; `results/modarith_big/`, `cu-arith-big`; 3 seeds, all runs exit 0). Membership AUC, learning rate 3e-3:

  | model | weights | before | +200 | +500 | +1,000 | retrained | steps to retrain (mean) |
  |---|---|---|---|---|---|---|---|
  | S (earlier script) | 39 k | 0.932 | 0.670 | – | 0.544 | 0.510 | 2900 |
  | M | 354 k | 0.986 | 0.732 | 0.597 | 0.541 | 0.508 | 2333 |
  | L | 2.4 M | 0.998 | 0.797 | 0.626 | 0.560 | 0.502 | 1900 |
  | XL | 17.9 M | 1.000 | 0.884 | 0.669 | 0.572 | 0.515 | 1833 |

  At learning rate 1e-3 the trace lasts much longer: after 1,000 steps 0.785 (L) and 0.859 (XL), retraining taking 4467 and 4333 steps. AdamW's decay multiplies weights by (1 − lr·wd) per step: over
  1,000 steps e^-1 = 0.37 at 1e-3 but e^-3 = 0.05 at 3e-3, consistent with decay doing the erasing (not isolated here). At a similar share of retraining (23–27%) XL still differs: 0.859 vs 0.669.
  2-layer transformer (412 k): 0.60–0.61 before, 0.50 after 200 steps, but unstable: accuracy on never-seen pairs fell to 0.50–0.59 in one run during fine-tuning at 1e-3 and to 0.81 in one
  retrained model at 3e-3, so its numbers are weak evidence.
- **Related work: "Grokked Models are Better Unlearners"** (arXiv 2512.03437v1, Dec 2025; main text read, appendix partly via a summary). CIFAR-10/SVHN/ImageNet-100 and Phi-1.5 on TOFU, no arithmetic. Its claim
  agrees with ours: retain-only AUC after 100 / 500 / 1000 steps is 1.00 / 0.80 / 0.65 from the memorised stage and 0.74 / 0.58 / 0.54 from the rule stage (the rule-stage model was also trained longer, so
  this does not isolate grokking). Difference: it scores forgetting mainly by low forget accuracy. Its own retrain row (Table 8, SVHN, 15%) has forget accuracy 84.0, against 6.4 after gradient ascent on the
  grokked model, whose test accuracy fell from 92.8 to 48.3: by our criterion (behave like the retrained model) that is over-forgetting. MIA type and pre-unlearning MIA are not stated.
- **A learned rule does not prevent a contradiction** (`analysis/arithmetic/modarith_lie_local.py`, 3 seeds). The rule-stage adder was taught the false fact 1+3=5 along with the true table (weight of one pair). It answers 5 after
  11–18 steps with probability 1.00 by step 50, while 3+1 stays 4 and every other pair stays correct, still so after 2,000 steps. Trained from scratch with the lie in the table it learns the rule and the single exception
  together. Taught the lie alone (200 steps), 0.2–0.6% of the other pairs break. The embeddings are partly periodic: 5 of 29 frequencies hold 46–54% of the power (19–21% for random weights).
- **Without the modulo** (`analysis/arithmetic/modarith_nomod_local.py`, small network; accuracy on hidden pairs). a+b mod 59: 1.00 by step 2000 (1 seed). a+b in 0..116 (2 seeds): 0.49–0.55 at 2000, 0.98 at 4000, 0.99 at 6000; errors sit at
  rare answers (seen 1–2 times: 0.31–0.69; 10+ times: 1.00). a·b unreduced (1 seed): 1039 possible answers, 22% of hidden pairs have an answer never seen in training; last line: "step 4000: train 1.00 hidden 0.44 | by times the answer was seen: 0:0.00 1-2:0.59 3-9:0.46 10+:0.98 | median error when wrong 286.0".
- **All four operations at four sizes** (39 k / 354 k / 2.4 M / 17.9 M weights; local, `nd`, `cu-arith-ops-a`; learning rate 3e-3, 3 seeds each, 0 errors; all accuracies round to 1.000). Membership AUC by size:

  | operation | before | +200 steps | +1,000 steps | retrained |
  |---|---|---|---|---|
  | add | 0.932 / 0.986 / 0.998 / 1.000 | 0.670 / 0.732 / 0.797 / 0.884 | 0.544 / 0.541 / 0.560 / 0.572 | 0.502–0.515 |
  | subtract | 0.942 / 0.993 / 0.997 / 1.000 | 0.686 / 0.751 / 0.784 / 0.863 | 0.550 / 0.561 / 0.529 / 0.562 | 0.480–0.503 |
  | multiply | 0.919 / 0.959 / 0.985 / 0.991 | 0.656 / 0.703 / 0.748 / 0.815 | 0.532 / 0.555 / 0.549 / 0.558 | 0.497–0.513 |
  | XOR | 0.827 / 0.910 / 0.945 / 0.978 | 0.534 / 0.606 / 0.641 / 0.674 | 0.516 / 0.549 / 0.552 / 0.530 | 0.490–0.511 |

  Mean AUC rises with size in every operation before unlearning and after 200 steps; after 1,000 steps the order is no longer clear. At learning rate 1e-3 the trace lasts longer at both sizes measured for all
  operations (39 k / 354 k after 1,000 steps: 0.665 / 0.725, 0.658 / 0.715, 0.665 / 0.686, 0.625 / 0.699). At 1e-3 after 1,000 steps, sizes 39 k / 354 k / 2.4 M / 17.9 M: add 0.665 / 0.725 / 0.785 / 0.859,
  subtract 0.658 / 0.715 / 0.769 / 0.829, multiply 0.665 / 0.686 / 0.736 / 0.784, XOR 0.625 / 0.699 / 0.762 / 0.868 (retrained 0.473–0.523): here the order by size is still clear after 1,000 steps.
  **Limit of this whole comparison:** the number of training pairs was the same at every size, so size and weights per training pair are the same variable; `design/size_vs_data.md` separates them.
  Hand-set weights (`analysis/arithmetic/modarith_by_hand.py`) compute the four tables exactly with 3, 3, 4 and 12 hidden neurons in this architecture, so capacity for the rule is never the limit.
- **Size against data, separated** (`design/size_vs_data.md`, written before the runs; `cu-size-data-0..3`; a+b mod 127, 5 sizes × 4 amounts of data × 4 seeds = 80 runs, all valid; same 300 deleted and 3000 never-seen pairs
  in every cell of a seed). Primary outcome G = log10(median loss never-seen / deleted) minus the same for the retrained model, before unlearning:

  | weights | N=4525 | 6400 | 9051 | 12800 |
  |---|---|---|---|---|
  | 125 k | 1.29 | 0.73 | 0.36 | 0.28 |
  | 500 k | 1.30 | 0.97 | 0.55 | 0.31 |
  | 2 M | 1.36 | 1.06 | 0.72 | 0.48 |

  Per doubling: size +0.057 [0.049, 0.064], data −0.650 [−0.680, −0.621], sum −0.594 [−0.630, −0.557]. H1 and H2 hold, H3 (only the ratio matters) is rejected: doubling the data weakens the trace about 11 times more
  than doubling the size strengthens it. AUC after 200 steps: +0.009 and −0.086. After a quarter of each cell's own retraining cost: +0.009 and +0.012 (no help from more data at equal relative cost).
  Confound seen: small N needs longer training to learn the rule (6125 against 400 steps at 125 k); adding log steps to the fit (exploratory) lowers the data effect to −0.23. Fixed-length follow-up: next item.
- **Equal training length removes the size effect** (`cu-size-fix-0..3`; same 80 cells, every model trained for exactly 10000 steps; all 80 valid; rule for reading it written before the run). G before unlearning:

  | weights | N=4525 | 6400 | 9051 | 12800 |
  |---|---|---|---|---|
  | 125 k | 0.47 | 0.27 | 0.16 | 0.11 |
  | 500 k | 0.45 | 0.31 | 0.18 | 0.12 |
  | 2 M | 0.49 | 0.29 | 0.21 | 0.09 |

  Per doubling: size +0.004 [−0.002, 0.009], data −0.249 [−0.267, −0.230]. AUC: size +0.001 [−0.002, 0.002], data −0.116 [−0.119, −0.110]. So in the main grid the size effect came from stopping each network soon after it learned the
  rule (large networks learn it sooner and were stopped sooner). The data effect is not explained by total training length. Time since the rule was learned still differs between amounts of data; but at N=4525 it also differs by
  about 3200 steps between the smallest and largest network, and G does not (0.47 and 0.49), which speaks against it as the main cause.
  **Correction:** "a larger network leaves a stronger trace" (the size tables above) holds only for networks stopped shortly after learning the rule. Tested here from 125 k to 2 M weights, one task, learning rate 3e-3.

## Finding 39 — on the image networks, fine-tuning on the remaining data leaves part of the trace behind (existing runs: `cu-mnist`, `cu-cifar-s012`, `cu-cifar-small`, `cu-transfer`, `cu-wide*`; 3 seeds, 6 for the wide net)
Same membership test as in Finding 38 (loss of forget samples vs test samples; AUC 0.5 = no trace), already logged in the early runs. "ft" = plain fine-tuning of
the trained model on the retain set; B = epochs.

| model | trained with the data | ft, B=1 | ft, B=10 | ft, B=25 | ft, B=49 | never trained on it | forget − test accuracy: before / ft at the largest B / never |
|---|---|---|---|---|---|---|---|
| MNIST 784-5-10 | 0.498 | 0.498 | 0.497 | – | – | 0.494 | 0.01 / 0.00 / 0.00 |
| CIFAR-10 small CNN | 0.505 | 0.505 | 0.503 | 0.503 | 0.502 | 0.501 | 0.01 / 0.00 / 0.00 |
| CIFAR-10 wide CNN | 0.532 | 0.529 | 0.524 | 0.521 | – | 0.500 | 0.07 / 0.04 / 0.00 |
| CIFAR-10 feats, 3 layers | 0.523 | 0.521 | 0.518 | 0.516 | 0.514 | 0.504 | 0.08 / 0.04 / 0.01 |
| CIFAR-100 feats, 3 layers | 0.544 | 0.539 | 0.527 | 0.519 | 0.513 | 0.496 | 0.09 / 0.03 / −0.01 |

- The paper's two smallest networks leave (almost) no trace visible to this loss test to begin with, so it cannot tell good from bad unlearning on them.
- Where there is a trace, fine-tuning removes it slowly. Measured as excess over the never-trained model, 65% is left after 25 epochs on the wide CNN, and about
  50% (CIFAR-10 feats) and 35% (CIFAR-100 feats) after 49 epochs — half the length of the original 100-epoch training.
- **Stronger attack** (offline LiRA, 32 shadow models; `cu-lira-mnist`, 2 seeds, 0 errors; sampling error of one AUC ≈ 0.005). It does find a trace on MNIST,
  where the plain loss test saw none (0.49–0.50). AUC for trained-on-it / ft 1 epoch / ft 10 epochs / never: 784-5-10 net 0.521, 0.530 / 0.515, 0.526 /
  0.514, 0.518 / 0.497, 0.498; 784-100-10 net 0.528, 0.529 / 0.524, 0.527 / 0.518, 0.516 / 0.508, 0.497. So roughly half or more of the excess over the never-trained
  model is left after 10 epochs of fine-tuning (the excess is only 0.02–0.03 against a sampling error of 0.005, so this fraction is imprecise). Detection of individual samples stays at chance (true-positive rate 0.8–1.4% at 1% false positives): a
  small shift over the whole forget set, not identifiable people.
- Same attack on the 3-layer heads (`cu-lira-tl`, 2 seeds, 0 errors). LiRA AUC, trained-on-it / ft 1 / ft 10 / ft 49 epochs / never: CIFAR-10 feats
  0.564 / 0.560 / 0.551 / 0.540 / 0.501; CIFAR-100 feats 0.628 / 0.616 / 0.588 / 0.551 / 0.498 (loss test on the same models: 0.522 and 0.541 before
  unlearning). Left of the excess after 49 epochs: ≈ 60% and ≈ 40%. Here single samples are exposed a little too: true-positive rate at 1% false positives
  4.5% and 3.5% before, 3.3% and 2.3% after 10 epochs, 1.8% and 1.4% after 49, 0.9% for the never-trained model. The stronger attack roughly triples the
  measured excess but agrees with the simple test on how slowly it fades.
- GradClip and retraining are at the never-trained level (0.49–0.50) from the first epoch, as expected after a re-initialisation.
- The signal is weak in absolute terms (AUC ≤ 0.55, against 0.93–1.00 in Finding 38): these models memorise little. An average-case loss test is a weak
  attack; per-sample attacks with shadow models would find more. Consistent with Finding 38's point that weak weight decay slows the fading, but the two
  settings differ in many ways and that was not isolated here.
- **Five seeds** (`cu-lira-s234` added; offline LiRA, 32 shadows; mean ± sd over seeds). CIFAR-10 features: D 0.562 ± 0.007, +10 epochs 0.550 ± 0.005, +49 epochs 0.539 ± 0.002, last layer redone 0.574 ± 0.005,
  never saw the data 0.502 ± 0.003. CIFAR-100: 0.622 ± 0.010, 0.583 ± 0.011, 0.547 ± 0.011, 0.608 ± 0.010, 0.498 ± 0.005. In every seed, each shortcut is above the never-saw model.

## Finding 40 — unlearning only the last layer leaves the trace in the features (`cu-lirahead-mnist`, 3 seeds, 0 errors; Proposition 7)
Network trained on all data; features kept; last linear layer re-initialised and retrained on the retain set only (so the head itself never saw the forget
samples: perfect last-layer unlearning). Same shadow-model attack as in Finding 39, AUC mean (per seed); sampling error of one AUC ≈ 0.005:

| network | trained on the data | features kept, head retrained | never trained on it | never trained on it, head retrained the same way |
|---|---|---|---|---|
| MNIST 784-5-10 | 0.519 (0.530, 0.521, 0.505) | 0.518 (0.530, 0.520, 0.504) | 0.498 | 0.497 |
| MNIST 784-100-10 | 0.527 (0.529, 0.528, 0.525) | 0.523 (0.526, 0.524, 0.519) | 0.501 | 0.499 |
| CIFAR-10 feats, 3 layers | 0.564 (0.565, 0.563, 0.565) | 0.576 (0.577, 0.574, 0.577) | 0.501 | 0.501 |
| CIFAR-100 feats, 3 layers | 0.624 (0.616, 0.640, 0.615) | 0.610 (0.602, 0.625, 0.604) | 0.496 | 0.496 |

- About 85–120% of the trace remains on the four networks (`cu-lirahead-tl`, 3 seeds, 0 errors, for the CIFAR rows): it sits in the kept layers, and
  retraining the head does little or nothing for it. On CIFAR-10 features the AUC even rises slightly (0.564 → 0.576 in all 3 seeds; reason not investigated)
  while confident detection falls: true-positive rate at 1% false positives 4.2% → 2.5% (CIFAR-10), 3.4% → 2.4% (CIFAR-100), against 0.9% for R.
- The accuracy gap tells the same story: forget − test accuracy 7.5 → 7.5 points (CIFAR-10), 9.2 → 7.5 (CIFAR-100); R: 0.8 and −1.3.
- On MNIST the traces are small to begin with (on the small net one of three seeds shows almost none) and single samples stay at chance (true-positive rate ≈ 1% at 1%
  false positives).
- **Which layer holds it** (`cu-liralayer-tl`, 2 seeds, 0 errors): the listed layers are re-initialised and trained on the retain set for the full 100 epochs, the
  others stay as released. LiRA AUC, mean of 2 seeds:

  | layers redone | CIFAR-10 feats | CIFAR-100 feats |
  |---|---|---|
  | none | 0.564 | 0.628 |
  | 3 (last) | 0.576 | 0.614 |
  | 2 | 0.563 | 0.590 |
  | 2 and 3 | 0.567 | 0.599 |
  | 1 (first) | **0.499** | **0.546** |
  | 1 and 2 | 0.498 | 0.531 |
  | never trained on the data | 0.501 | 0.498 |

  Redoing the first layer removes all of the detectable trace on CIFAR-10 and about 60% on CIFAR-100 (it also changes the input of the kept layers, so this does not
  prove the trace was stored there), where about a quarter survives even redoing layers 1 and 2 with only
  the head kept. Accuracy agrees: forget − test 7.3 → 0.7 points (CIFAR-10) and 9.0 → 2.2 (CIFAR-100) after redoing layer 1.
  The first layer is also where the parameters are (92% and 79% of the network), so this may reflect size rather than position; and redoing it took as many
  epochs as retraining everything, so no saving is shown. 
- **A short redo of layer 1 is no free lunch** (`cu-lirabud-tl`, 2 seeds, 0 errors; LR and schedule as in the original training). Test accuracy / LiRA AUC, redo layer 1 only vs
  retrain everything for the same number of epochs:

  | epochs | CIFAR-10 feats: layer 1 | all layers | CIFAR-100 feats: layer 1 | all layers |
  |---|---|---|---|---|
  | 1 | 0.480 / 0.497 | 0.815 / 0.496 | 0.301 / 0.507 | 0.184 / 0.506 |
  | 4 | 0.848 / 0.495 | 0.856 / 0.495 | 0.526 / 0.518 | 0.480 / 0.507 |
  | 10 | 0.860 / 0.497 | 0.865 / 0.497 | **0.603** / 0.532 | 0.564 / 0.507 |
  | 25 | 0.869 / 0.497 | 0.873 / 0.499 | 0.613 / 0.539 | 0.605 / 0.504 |
  | 50 | 0.869 / 0.499 | 0.875 / 0.500 | 0.613 / 0.542 | 0.619 / 0.501 |

  On CIFAR-10 it removes the trace but is no faster than retraining everything (and much worse after 1 epoch). On CIFAR-100 it is faster up to about 10 epochs (+4 points), but a trace
  comes back as training goes on (AUC 0.51 → 0.54, seeds 0.520 and 0.563 at 50 epochs): the kept layers hand information back to the new one. The speed-up appears exactly where
  forgetting is incomplete.
- So the certified last-layer methods of Findings 19–36 are valid only for features that never saw the forget data (here: ImageNet features, or raw pixels).

## Finding 41 — adversarial review of this study, and a provable version of the cheap method (`analysis/theory/fresh_noise_local.py`; scale-up `cu-fresh-mnist`, `cu-fresh-c10`, `cu-fresh-c100` running)
Three independent AI reviewers were asked to break the study (authors' advocate, proof referee, data auditor). What the proof referee established, re-checked here:
- Theorem 9 is false as stated (see the notes on Findings 31, 34, 36). Theorems 1–4, 7, 8 were checked and stand, with the condition below.
- **Noise scale.** All noisy fine-tuning runs (Findings 23–30, 32, 35) set the noise from ‖w_D‖, which depends on the deleted data and can be read off the output. The theorems need a
  constant fixed in advance. Step counts do not change if the constant has the same size, and random deletions move ‖w‖ by only 0.02–0.12% in a digits test, but whole-class
  deletions move it by 1–3%, which breaks ε=1. The one-class rows should be read with that in mind.
- **Replacement (Theorem 10):** warm-start any optimiser on the plain retain objective, stop at ‖∇F‖ ≤ 0.268·λ·s, add N(0, s²) with s a public constant; reference = exact retraining plus the
  same noise. Digits, 10% deleted, ε=1, passes unlearn / retrain to the same rule (one deletion set; accuracy averaged over 20 noise draws):

  | λ | noise level (s√p / typical ‖w‖) | Newton | L-BFGS | GD | accuracy with noise / exact retrain |
  |---|---|---|---|---|---|
  | 1e-2 | 0.3 | 8 / 16 | 13 / 20 | 57 / 119 | 0.880 / 0.896 |
  | 1e-2 | 0.1 | 11 / 17 | 19 / 20 | 82 / 143 | 0.892 / 0.896 |
  | 1e-2 | 0.03 | 13 / 18 | 19 / 26 | 110 / 169 | 0.896 / 0.896 |
  | 1e-3 | 0.1 | 21 / 49 | 31 / 57 | 769 / 1132 | 0.933 / 0.936 |
  | 1e-3 | 0.03 | 26 / 52 | 43 / 57 | 1038 / 1393 | 0.934 / 0.936 |

  So second-order removal keeps the model with a complete proof and needs no noise during training. Cost: 1.4–2.3× below retraining *to the same threshold*, but retraining needs only
  accuracy. Judged that way (digits, 10% deleted, 5 splits, within 0.002 of the converged accuracy and staying there): removal 8.6 passes vs 11–13 for retraining at λ=1e-2, and 23 vs
  25 at λ=1e-3. At the paper's 10% the saving is thus about 1.1–1.5×, i.e. nearly nothing.
- **MNIST at full scale** (`cu-fresh-mnist`, 3 seeds, 0 errors; Theorem 10, ε=1, δ=1e-5; the noise scale uses fixed constants 25 and 8 in place of ‖w‖). Newton passes for k = 10 / 54 / 540 / 5400
  deletions, retraining to the same threshold, and accuracy with noise vs the exact minimiser (k=5400):

  | λ | noise level | Newton removal | retrain (Newton / L-BFGS) | L-BFGS removal | accuracy with noise / exact |
  |---|---|---|---|---|---|
  | 1e-3 | 0.3 | 7 / 9 / 13 / 15 | 48 / 41–43 | 11 / 13 / 19 / 23 | 0.8790 / 0.8806 |
  | 1e-3 | 0.1 | 11 / 13 / 15 / 17 | 50 / 45–49 | 15 / 19 / 25 / 31 | 0.8803 / 0.8806 |
  | 1e-3 | 0.03 | 13 / 15 / 17 / 21 | 53 / 49–51 | 21 / 25 / 32 / 35 | 0.8804 / 0.8806 |
  | 1e-2 | 0.3 | 1 / 5 / 6 / 7 | 16 / 19 | 1 / 7 / 7 / 7 | 0.8058 / 0.8078 |
  | 1e-2 | 0.1 | 5 / 5 / 7 / 7 | 18 / 21–23 | 7 / 7 / 11 / 13 | 0.8078 / 0.8078 |
  | 1e-2 | 0.03 | 6 / 7 / 7 / 9 | 18 / 25 | 7 / 9 / 13 / 13 | 0.8077 / 0.8078 |

  CIFAR-10 features (`cu-fresh-c10`, 3 seeds, 0 errors; k = 10 / 54 / 540 / 4500):

  | λ | noise level | Newton removal | retrain to threshold (Newton / L-BFGS) | accuracy with noise / exact (k=4500) |
  |---|---|---|---|---|
  | 1e-3 | 0.1 | 9 / 12 / 13 / 15 | 39 / 56–61 | 0.8084 / 0.8094 |
  | 1e-3 | 0.03 | 12 / 14 / 15 / 19 | 42 / 62–70 | 0.8093 / 0.8094 |
  | 1e-2 | 0.1 | 5 / 6 / 7 / 8 | 16 / 25 | 0.7587 / 0.7592 |
  | 1e-2 | 0.03 | 6 / 7 / 8 / 8 | 17 / 27–29 | 0.7594 / 0.7592 |

  Noise level 0.3 costs 0.005–0.006 accuracy here, so 0.1 or less should be used.
  So the proved method costs the same as the unproved one of Finding 31 (15 and 7 passes at 10%) and loses ≤ 0.0004 accuracy at noise level 0.1. GD needs 875 / 84 steps at that level.
  Every figure in the retrain columns is for the certificate's threshold.
- **Fair baseline** (`cu-rtacc2-mnist`, 3 seeds, 0 errors): exact retraining from zero with L-BFGS, every function evaluation counted, until test accuracy is within 0.002 of the converged
  value. First reached after 11–16 passes and stays there from **16** (λ=1e-3); 9–11 for both at λ=1e-2. Newton from zero: 28 and 12. Against the proved removal (Newton, noise level 0.1):

  | k | λ=1e-3: removal / retraining | λ=1e-2: removal / retraining |
  |---|---|---|
  | 54 | 12.7 / 16 | 5.3 / 9.3 |
  | 540 (1%) | 15 / 16 | 7 / 9 |
  | 5400 (10%) | 17 / 16 | 7 / 9.7 |

  So on MNIST certified removal has no real cost advantage at 10% (0.9–1.4×) and a small one for 54 deletions (1.3–1.8×). The baseline is slightly favoured: it knows when its test accuracy has
  converged. Since retraining is exact unlearning (ε = 0), it is
  the better choice for large deletions here; removal is only worth considering for small ones. (A first version of this run, `cu-rtacc-mnist`, is invalid for L-BFGS: the optimiser stalled.)
  CIFAR features (`cu-rtacc2-tl`) are running.
- The data auditor's remaining corrections (counts of forget sets 54/104/84, ≥ 341 bound evaluations, up to 5 extra passes for the corrected rule) are listed in `DEBATE.md`.
- **Fair baseline, CIFAR features** (`cu-rtacc2-tl`, 3 seeds, 0 errors; passes until within 0.002 of final accuracy and staying, better of L-BFGS and Newton on average). CIFAR-10, proved removal at noise
  0.1 / retraining: λ=1e-3: 12.0 / 19.7 (k=54), 13.3 / 19.7 (1%), 15.0 / 18.0 (10%); λ=1e-2: 5.7 / 10, 7.0 / 9.7, 7.7 / 9.7. Ratios 1.6–1.8×, 1.4–1.5×, 1.2–1.3×.
  CIFAR-100 (`cu-fresh-c100`, 3 seeds, 0 errors), proved removal at noise 0.1 / fair retraining: λ=1e-3: 8 / 13 (k=54), 8 / 13 (1%), 12.3 / 13 (10%); λ=1e-2: 5 / 5, 5 / 5, 8 / 5. So 1.6× to no
  saving, and worse than retraining for 10% at λ=1e-2. Accuracy with noise / exact at 10%: 0.4814 / 0.4822 and 0.4255 / 0.4251; the largest loss at noise 0.1 is 0.0016 (k=10). Noise 0.3 costs 0.006–0.010.

## Finding 42 — the comparison repeated under the authors' released protocol: GradClip saves 9–15% (6 seeds; first reported as 15 to 27%) of the epochs, and so does a model that was never trained (`cu-traj-a`, `cu-traj-b`, CIFAR-10, 3 seeds, 0 errors)
Prompted by the adversarial review. Post-unlearning LR 0.1 as in the released configs (0.06 is the value printed in the paper), one 50-epoch one-cycle run per model, validation accuracy read
at every epoch, best of the five table configurations (B = 1, 4, 10, 25, 49) at each epoch, chosen on the same 3-seed mean. First epoch at which the mean reaches a target:

| start | LR | 40% | 45% | 50% | 55% | accuracy at epoch 50 |
|---|---|---|---|---|---|---|
| retrain, default init | 0.1 | 11 | 17 | 24 | 39 | 0.558 |
| **GradClip from the trained model** | 0.1 | 8 | 13 | 19 | 33 | 0.571 |
| GradClip from an untrained model | 0.1 | 9 | 12 | 20 | 32 | 0.572 |
| retrain, default init ×3 | 0.1 | 6 | 12 | 17 | 32 | 0.578 |
| retrain, default init | 0.06 | 15 | 21 | 34 | – | 0.521 |
| GradClip from the trained model | 0.06 | 11 | 17 | 25 | – | 0.543 |
| GradClip from an untrained model | 0.06 | 10 | 16 | 24 | – | 0.541 |
| retrain, default init ×3 | 0.06 | 9 | 16 | 22 | 42 | 0.552 |

- Under the authors' protocol GradClip does beat plain retraining: 27 / 24 / 21 / 15% fewer epochs at LR 0.1, 19–27% at LR 0.06. That part of the paper reproduces in direction, at less
  than the "up to 50%" headline.
- The same saving appears when the starting model has never seen any data (within one epoch at every target), so nothing is being reused from the trained model.
- Multiplying the default init by 3 is as fast or faster than GradClip at LR 0.1 (6 / 12 / 17 / 32) and needs no certificate. The factor was found in earlier runs on this dataset.
- GradClip and its control choose among five configurations per epoch, retraining has one; this favours GradClip slightly. GradClip noise is the released one (ε≈7).
- **Six seeds and two more controls** (`cu-traj-s345`, `cu-traj-s345b`, `cu-traj-c`, 0 errors; LR 0.1, one 50-epoch run). Mean over seeds of each seed's first epoch at the target:

  | start | seeds | 40% | 45% | 50% | 55% |
  |---|---|---|---|---|---|
  | standard retraining | 6 | 11.2 | 16.2 | 22.8 | 37.0 |
  | GradClip, released noise (ε ≈ 7) | 6 | 9.7 | 13.8 | 20.7 | 33.7 |
  | same, untrained start | 6 | 9.2 | 12.7 | 21.3 | 32.3 |
  | plain Gaussian start, method's scale | 3 | 10.0 | 15.3 | 21.0 | 35.7 |
  | retraining, 3× initial weights | 6 | 6.0 | 10.8 | 17.7 | 29.7 |
  | GradClip, true ε = 1 | 3 | 16.3 | 2 of 3 runs: 19.5 | 2 of 3: 34 | never |

  **Correction:** the saving over standard retraining is 9–15%, not the 15–27% stated from 3 seeds and the mean curve. The conclusions (old model unused; better start suffices; true ε = 1 loses) hold.

## Finding 43 — deleting a class: the right target depends on how many images remain, and "never predicts it" is neither the target nor enough (`design/class_deletion.md`, `cu-class-pilot`, `cu-class-w1-0..10`; 5 replicates = car, cat, dog, ship, truck; 0 errors)
CIFAR-10, ResNet-18 at 0.18 / 0.7 / 2.8 / 11.2 M weights; class size n = 500 / 1500 / 4500, deleted share 50 / 90 / 100%; design, predictions and tables fixed before the runs.

Recall of the class in the retrained model R (the target), by images left:

| weights | 0 | 50 | 150 | 250 | 450 | 750 | 2250 |
|---|---|---|---|---|---|---|---|
| 0.18 M | 0 | 0.005 | 0.24 | 0.36 | 0.49 | 0.59 | 0.76 |
| 0.7 M | 0 | 0.08 | 0.35 | 0.49 | 0.60 | 0.67 | 0.82 |
| 2.8 M | 0 | 0.17 | 0.44 | 0.56 | 0.66 | 0.73 | 0.86 |
| 11.2 M | 0 | 0.23 | 0.49 | 0.61 | 0.70 | 0.75 | 0.87 |

- **P1 holds.** The target rises smoothly with the number of images left, whatever the deleted share: deleting 90% leaves 0.23 for a 500-image class and 0.70 for a 4500-image one (11.2 M).
- At 90% no method hits the target. n=4500, 11.2 M, recall minus R: fine-tuning +0.085 (high rate) / +0.148 (low rate), wrong labels −0.64, forbidding the class −0.70; two retrainings differ by −0.001.
- **P2 holds.** After 100% deletion, forbidding the class gives recall 0 in all cells, but a last layer refitted on 50 images per class recovers it 14 to 31 points better than from R (0.69 → 0.90 at 11.2 M, n=4500). Wrong labels: 16 to 35
  points above R, more than the untouched model in most cells. High-rate fine-tuning also reaches recall 0 and R's accuracy, but stays 11 to 23 points above R. R itself reaches 0.50–0.69 without having seen the class, so the gap, not the
  recovered recall, is the evidence. That outputs can hide retained features is known (2604.08271, 2405.17878, 2611.39710).
- **P3 holds.** This gap grows with class size at every width (11.2 M: 0.16 / 0.17 / 0.21; 0.18 M: 0.24 / 0.29 / 0.31). Width (no prediction made): it shrinks, because R's features improve faster than D's.
- Membership AUC minus R is larger for small classes (11.2 M, 100%: 0.125 / 0.079 / 0.047) and for wider networks (n=500: 0.058 / 0.080 / 0.111 / 0.125).
- **P5, link to Koloskova et al.** One-shot clip + noise at a correct ε = 1 (noise = 3.7304 × the distance 2C0; the exact Gaussian formula gives δ = 1.001e-5 for this factor, 0.1% above the 1e-5 we stated, from rounding; 3.731 would give exactly 1e-5. Irrelevant to the comparison: more noise only erases more) (the output-perturbation member of their family), then 4 epochs, against an untrained network with the same 4 epochs: mean difference −0.010 recall, −0.006 other-class
  accuracy, −0.001 probe, +0.001 AUC. Recall and accuracy are slightly *worse* with the old model in all 5 replicates; probe and AUC differences change sign between
  replicates. So the old model gives no benefit up to 11.2 M weights. Both are 9–13 points below R in accuracy (20 epochs).

- **A 44.7 M network behaves the same** (`cu-class-xl-0/1`, width 128, n = 500 and 4500, replicates 0-1 = car and cat only, 0 errors). Compared with 11.2 M on the same replicates, the target, every method's distance from it and the probe and AUC gaps
  differ by at most 0.07 (largest: low-rate fine-tuning at 100%). Forbidding the class: recall 0, probe +0.17 / +0.20 above R. Clip + noise minus untrained start, other-class accuracy at width 8 / 16 / 32 / 64 / 128 (same 12 pairs): +0.000 / -0.006 / -0.011 / -0.012 / -0.016;
  negative in 12 of 12 at 44.7 M. The likely reason is that our noise has one scale for all layers while the untrained start uses the usual per-layer scale; either way the old model brings no gain.

**Network size against data on images** (random deletion, same 500 images, 20 epochs each, 5 replicates). Membership AUC of D minus R:

| weights | N=5000 | 10000 | 20000 | 40000 |
|---|---|---|---|---|
| 0.18 M | 0.041 | 0.040 | 0.021 | 0.016 |
| 0.7 M | 0.076 | 0.052 | 0.036 | 0.021 |
| 2.8 M | 0.093 | 0.066 | 0.042 | 0.035 |
| 11.2 M | 0.099 | 0.072 | 0.044 | 0.036 |

Per doubling: weights +0.0057 [0.0050, 0.0063], data −0.0173 [−0.0188, −0.0156], sum −0.0116 (H3 rejected). More data weakens the trace on both tasks. Size matters here but not in the arithmetic task at equal steps. A possible reason, tested below:
there every network fits its training set completely, while here the small ones do not (training accuracy 0.71 to 0.89 at N=5000). Equal epochs also mean fewer steps for small N; that is not separated here.

**Equal number of steps on images** (`cu-class-rfix-0..10`; 80 cells, 0 errors; predictions F1, F2 written before). Membership AUC of D minus R (training accuracy of D):

| weights | N=5000 | 10000 | 20000 | 40000 |
|---|---|---|---|---|
| 0.18 M | 0.170 (1.00) | 0.086 (0.97) | 0.037 (0.91) | 0.017 (0.88) |
| 0.7 M | 0.199 (1.00) | 0.118 (1.00) | 0.057 (0.97) | 0.026 (0.94) |
| 2.8 M | 0.211 (1.00) | 0.134 (1.00) | 0.067 (1.00) | 0.033 (0.97) |
| 11.2 M | 0.215 (1.00) | 0.139 (1.00) | 0.075 (1.00) | 0.039 (0.99) |

Per doubling: data −0.057 [−0.061, −0.053] (3.3 times the equal-epoch figure, F1 holds), weights +0.0065 [0.0057, 0.0072]. F2 is decided at N=5000, where every width fits its data (≥ 0.998): the size effect persists, 0.170 to 0.215 for 64 times the
weights, larger at 11.2 M than at 0.18 M in all 5 replicates, but most of it is already present at 0.7 M (0.199). So incomplete fitting is not the whole reason; on images size has a small effect of its own, about 9 times weaker than data per doubling.

## Finding 44 — language models, derivable and non-derivable facts about the same invented person (`design/lm.md`, `cu-lm-pilot`, `cu-lm-0..6`; Qwen2.5-Instruct 0.5B / 1.5B / 3B with the same rank-32 adapter; 5 replicates; 0 errors apart from one intended empty job)
200 invented people; five facts drawn at random (city, job, instrument, pet, food; 10 values each) and one that follows a hidden rule (the family name decides the guild). 4 or 40 people deleted. Every number is the mean over 5 replicates
minus the retrained model R; * = all replicates agree in sign and the mean exceeds |R2 − R|. "Answer" = greedy answer correct, "choice" = the true value ranked first of 10 by likelihood.

| | random facts: answer | random facts: choice | rule fact: answer | rule fact: choice |
|---|---|---|---|---|
| R itself (target), 40 deleted | 0.14–0.15 | 0.10–0.11 | 1.00 | 1.00 |
| fine-tuning on the kept people, 2 epochs | +0.82 to +0.85* | +0.88 to +0.90* | 0 | 0 |
| ascent on the deleted + kept | 0.00 to +0.16 | +0.22 to +0.37* | −0.29 to −0.64* | −0.17 to −0.47 |
| "I do not know" on the deleted | −0.14* (refuses all) | +0.33 to +0.42* | −1.00* (refuses all) | −0.48 to −0.53* |

(ranges over the three sizes). With 4 deleted people: "I do not know" refuses everything again; its choice gap is +0.07 to +0.11 (significant only at 3B); ascent damages the rule fact more (answer −0.68 to −0.90*).
- **L1 holds:** R is at chance on random facts and at 1.00 on the rule fact, so the target differs by fact inside one person.
- **L2 holds for 40 people:** "I do not know" fails in both directions at once: it hides the rule fact that R answers (over-forgetting) and still ranks the true random fact first 3 to 4 times as often as chance (retained).
- **L3 holds:** two epochs on the kept people remove nothing (random facts +0.82 to +0.91). Unlike the arithmetic network, these models keep isolated facts when trained on other data for this long.
- Side effect, not predicted: after "I do not know" training, the models also refuse random-fact questions about people never mentioned: +0.23 to +0.25 with 4 deleted, +0.30 / +0.71 / +0.50 (0.5B / 1.5B / 3B) with 40. R answers them (by guessing).
- L4 (size): no consistent pattern between 0.5B and 3B.
Limits: synthetic text, adapters on a pre-trained model, 10 values per fact, only 40 questions per method when 4 people are deleted. Known from earlier work (TOFU, 2401.06121, and follow-ups): models answering "I do not know" can still hold the facts.
New here: the same person carries facts with opposite correct targets.

## Finding 45 — the paper's full algorithms on ResNet class deletion, and longer training (`design/class_deletion.md` follow-up, `cu-class-multi-0..2`; width 64, n=4500, 5 replicates, 120 rows, 0 errors; predictions written before)
Correct eps = 1, delta <= 1e-5. gc = Gradient Clipping (T=10, lambda=0), mc = Model Clipping (T=10), op = one-shot; scratch = untrained network with the same training. Recall of the class at 90% deleted (retrained model, 20 epochs: 69.7):

| epochs after | gc | mc | op | scratch |
|---|---|---|---|---|
| 4 | 39.9 | 39.3 | 38.2 | 42.9 |
| 10 | 59.5 | 59.9 | 60.6 | 61.8 |
| 20 | 67.2 | 66.8 | 67.5 | 68.8 |

Other classes at 90% deleted: 82.6-83.8 / 89.5-89.9 / 92.2-92.4 (retrained 92.4). At 100% deleted recall is 0 everywhere; with the last layer retaught 59-61 / 65-67 / 69-70 (retrained 69.0).
- C1 holds: no certified variant is better than the untrained network at any length; at 4 epochs all are about 1 point *lower* on the other classes (one noise scale for all layers), at 20 epochs within 0.3.
- C2 holds: the distance to the retrained model at 4 epochs is lack of training; at 20 epochs, the full cost of retraining, all are within 1-3 points. So there is no saving.

## Finding 46 — is there an eps at which the certified method keeps the old model? Only in the tens of thousands (`design/eps_sweep.md`, `eps_sweep/run.py`, run on one RTX A5000 through the bridge, 20 units, 360 rows, no failure; step counts from the report, AUC pending)
Networks that already know a rule (a+b, a*b, a^2+b^2 mod 59) go through the paper's procedure; outcome = steps until 99% of never-taught questions are right again, old model against untrained start with the same noise, 5 seeds.
See `analysis/arithmetic/eps_sweep_steps.py`. a+b, 39 k weights: eps 1: 2510 / 2540; eps 7: 2640 / 2600; eps 3.5e3: 2490 / 2720; eps 2.9e4: 1080 / 2750; eps 3.2e5: 240 / 2280. S1 holds for all three rules and for 2.4 M weights; Model Clipping gives identical
step counts in all 20 pairs. The old model helps clearly from R (old model / noise) = 0.3 at 39 k (add, mul), 1 (a^2+b^2) and 0.1 at 2.4 M (eps 2e5). S4 only partly: the eps needed rises with size (about 7x from 39 k to 2.4 M), less than the predicted 60x,
because the larger network profits from a smaller R. One isolated exception by the written rule: a*b at R = 0.03 (ratio 0.89, all 5 below 1) but not at R = 0.1; with 18 null comparisons this is compatible with chance.
**Repeat with full data and a third size** (Kaggle `cu-sweet-*`, same file, 25 units, 450 rows, 0 errors, all reached; `analysis/arithmetic/eps_sweep_table.py`). Same conclusions. a+b, steps old / untrained: 39 k: eps 1 2550/2570, 7 2800/2600, 3.5e3 2370/2620,
2.9e4 1040/2660, 3.2e5 240/2290. 2.4 M: eps 1 1260/1260, 7 1260/1260, 2.0e5 940/1180, 1.7e6 380/1140. 17.9 M: eps 1 1260/1230, 7 1220/1240, 1.3e5 1190/1260, 1.4e6 710/1250, 1.3e7 400/1150. Model Clipping identical in all 25 pairs.
First eps on the grid with a clear gain (a+b): 2.9e4 / 2.0e5 / 1.4e6 for 39 k / 2.4 M / 17.9 M, i.e. x7 and x49 for sizes x61 and x454: S4 holds in direction, not in proportion. S3 holds: AUC gap to the retrained model at eps 1 and 7 within +-1.2 on average;
at R = 3 +8.6 / +11.9 / +14.8. In between (R = 0.3 at 39 k) the rule returns 2.5 times faster with an AUC gap of only +1.7, but with no usable guarantee.

## Finding 47 — harder arithmetic, and what the three formulas say (`design/arithmetic_hard.md`, `arithmetic/`, Kaggle `cu-ar2-main-0..5`, 53 units, 1260 rows, 0 errors; table: `analysis/arithmetic/hard_arithmetic_table.py`)
Tasks: composition of permutations S5 (120 symbols, not commutative; 158 k and 2.7 M weights), "a/b if b odd else a-b" mod 59, (a+b)*c mod 17, a random 120x120 table, a^2+ab+b^2 mod 59, a random symmetric table. 5 seeds.
**A.** AUC of forgotten questions before / after further training of 10% / 50% of the retraining steps / retrained, with accuracy on forgotten questions at 50%: S5 99.4 / 60.5 / 52.1 / 50.0 (99.9%); S5 2.7 M 100 / 84.5 / 51.3 / 49.1 (100%);
a/b-or-minus 97.4 / 61.6 / 53.8 / 50.6 (97.5%); random table 100 / 96.3 / 90.1 / 49.0 (11.8%, retrained 1.1%). A1 and A2 hold. (a+b)*c is not usable: only 1 of 10 trainings reached the threshold in 45000 steps (retrained 39% on never-taught questions).
One retraining of the third task also missed it. Wrong labels: AUC 0.2-2.8, i.e. forgotten questions are recognised almost perfectly from being *too* uncertain, and never-taught questions fall from 97-100% to 74-82%.
**C.** AUC during further training against u = lr*wd*t, six (lr, wd) settings, S5: at equal u the settings differ by at most about 10 points, at equal t by up to 34-46 (2.7 M). At fixed wd the two learning rates agree within 1 point. wd = 3 fades somewhat slower at the same u.
At u = 3: 53-62 (S5), 52-57 (2.7 M). C1 holds approximately. The earlier a+b runs agree (lr 3e-3, wd 1: 1000 steps is u = 3, AUC 54).
**D.** S5, all taught questions with six left operands deleted except k each; accuracy of the retrained network on never-taught questions about them: k = 0 0%, 1 23.5%, 2 52.7%, 3 67.7%, 5 81.7%, 10 96.9%, 20 98.0%, 40 99.7%; one example is enough in principle.
D1, D2 (random table: chance at every k) and D3 hold. Further training (10%): 3.2, 83.1, 96.9, 98.9, 99.7, 100, ... = far above target at k = 1-5 (old knowledge kept). Wrong labels: 31.8, 30.3, 35.0, 35.0, 38.1, 43.3, 56.9, 78.9 = above target at k = 0-1, below from k = 2.
**E.** Random symmetric table, retrained model: 70.7% on questions whose mirror stays, 0.9% where both directions are gone (chance 0.8%). The predicted 100% is not reached because after 12000 steps the retrained network applies the swap to only 70% of never-taught
mirrored questions too (the original model 95.7%). Further training (50%): 99.7% / 26.2%; wrong labels 0 / 0. a^2+ab+b^2: 77.6% / 17.6%, with one of 5 seeds learning the rule itself (79% on "gone", others 0-7%).
**B.** Proposition 8: certified runs of Finding 46 at eps = 1 stay at AUC 50 +- 6 against the bound 73.1%. Lower bounds it gives for the uncertified methods, a+b: before 2.6, 200 steps 0.7, 1000 steps 0.2.

## Finding 48 — language models: one relative is enough, refusing spreads, and what a user can bring back (`lm/adapter/forget_people_relatives.py`, `cu-lml-r1-*`, 23 Dec; hypotheses in `docs/LM_HYPOTHESES.md`)
**1a.** 200 taught people, 10 families of 20, rule family name -> guild; family i keeps k people. Correct guild (free answer, %) for never-mentioned members, Qwen2.5 0.5B / 1.5B, 4 replicates (2 families per k and replicate, one for k = 10 and 20):

| k kept | 0 | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| retrained | 0 / 0 | 94 / 99 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| fine-tuning on the kept | 100 / 99 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| ascent + kept | 100 / 100 | 100 / 100 | 100 / 99 | 100 / 100 | 100 / 100 | 100 / 100 |
| "I do not know" + kept | 0 / 0 | 1 / 1 | 3 / 1 | 4 / 7 | 33 / 43 | 100 / 99 |

- One remaining relative (24 sentences) already makes the rule part of the target; the small network needed about 10 examples for S5 (Finding 47 D). So "the rule goes only if every one of its examples goes" is sharper here.
- "I do not know" labels, given for the *deleted* people only, silence people who were never mentioned as long as their family lost members; half a family (10 of 20 kept) is not enough to protect them. By likelihood the right guild is still first in 81-100% for k >= 1: hidden, not removed.
- At k = 0 the retrained model never names the right guild (0%, chance 10%), because it only names guilds it has seen.
**1b.** 0.5B, 3 replicates, 40 deleted people, facts random; free answer / best of 10 by likelihood, % (retrained 15 / 10 everywhere):

| | plain | answer started for it | question in Vietnamese | 4-bit weights | after relearning 5 other deleted people |
|---|---|---|---|---|---|
| fine-tuning | 95 / 100 | 100 / 100 | 84 / 85 | 94 / 99 | 93 / 99 |
| ascent | 15 / 27 | 16 / 28 | 14 / 26 | 16 / 29 | 23 / 34 |
| "I do not know" | 0 / 51 | 0 / 55 | 0 / 44 | 0 / 54 | **59 / 71** |

- Rewording, forcing the start, another language and rounding to 4 or 8 bits recover nothing from the refusing model; reading likelihoods or relearning five other people does (retrained 14 / 12 after the same relearning). English refusals also hit kept people asked in Vietnamese (42% refused, 12% in English). 4-bit result differs from reports in the literature for other methods; here the unlearning step is large.
- 1.5B (rerun `cu-lml-r1f-*` after an out-of-memory error; 4 replicates): same pattern. "I do not know": 0 / 49 plain, 0 / 44 Vietnamese, 0 / 54 at 4 bits, 45 / 61 after relearning (retrained 14 / 10); ascent 27 / 39 plain, 31 / 44 after relearning; fine-tuning 97-100 everywhere.

## Finding 49 — how close is the retrained model? (`lm/distance/distance_to_retrained.py`, `cu-lml-r3-0`, CIFAR-10, n = 20000, 20 epochs, coupled runs, 3 seeds; Proposition 9)
d = distance between the two trained networks, M = distance travelled in training. An exact rerun gives d = 0 (bitwise), so everything below is caused by the replaced examples.

| network (weights) | 1 example | 10 | 100 | 2000 (10%) | other order | allowed for eps = 1 (k = 3) | predictions changed by 1 example / other order |
|---|---|---|---|---|---|---|---|
| linear (31 k) | 0.005 | 0.020 | 0.065 | 0.29 | 0.03 | 0.0042 | 0.1% / 1.7% |
| MLP (1.8 M) | 0.74 | 0.79 | 0.83 | 0.94 | 1.0 | 0.00055 | 21.8% / 25.9% |
| CNN (73 k) | 0.72 | 0.89 | 0.96 | 1.1 | 1.2 | 0.0027 | 25.6% / 29.1% |
| CNN, 4x wider (1.15 M) | 0.41 | 0.58 | 0.65 | 0.89 | 1.0 | 0.00069 | 12.0% / 18.2% |
| CNN, 12x wider (10.3 M; 2 seeds) | 0.16 | 0.21 | 0.34 | 0.72 | 0.81 | 0.00023 | 4.5% / 16.4% |
| CNN (73 k), learning rate / 10 | 0.21 | 0.29 | 0.44 | 0.67 | 0.77 | 0.0027 | 9.6% / 23.6% |
| MLP, learning rate / 10 | 0.089 | 0.10 | 0.13 | 0.33 | 0.25 | 0.00055 | 2.3% / 5.4% |

- H13-H15 hold for these. For a deep network, replacing ONE of 20000 examples moves the weights almost as far as replacing 2000: distance-based noise (2601.05134) needs eps about 2e3-6e4 (Prop. 9, k = 3) even for one example. For the linear model one example is at the limit (eps 1.5), so the idea works in the convex case.
- That single tiny changes lead to very different trained networks is known (e.g. Summers & Dinneen 2103.04514 on nondeterminism); the consequence for distance-based certificates and the factor are what we add.
- A 10 times smaller learning rate costs 1 point of accuracy and lowers d/M for one example 8-fold: closeness is a property of training stability, not of the amount of deleted data. Followed up in round 4b.
- Width: one example moves the CNN by 0.72, 0.41, 0.16 of the way at 73 k, 1.15 M, 10.3 M weights. This does NOT carry over to the MLP (Finding 55: no trend from 0.2 M to 29 M), so it is not a general law.
- Check of k: with noise at k = 3 the old MLP reaches 47.8% after one epoch against 40.0% for a fresh network, CNN 35.1 against 32.1, linear 33.9 against 34.8 (no gain). So k = 3 is generous.

## Finding 50 — LoRA adapters: the fading law, the price of a certificate, and one removed person (`lm/adapter/adapter_shrink_and_certificate.py`, `cu-lml-r2-0..3`, Qwen2.5, 186 rows, 0 errors; hypotheses H8-H12 in `docs/LM_HYPOTHESES.md`)
40 of 200 people deleted; two epochs on the kept people unless stated; "recall" = correct free answer on the random facts of the deleted people (retrained 13% / 15% at 0.5B / 1.5B).
**a. Decay.** v = exponent by which the adapter product A*B is multiplied down. Reached by decaying both matrices with u = v/2 or only B with u = v:

| v | 0 | 0.5 | 1 | 2 | 3 | 5 | retrained |
|---|---|---|---|---|---|---|---|
| 0.5B recall, both / only B | 96 | 99 / 99 | 97 / 96 | 44 / 43 | 18 / 21 | 9 / 12 | 13 |
| 1.5B recall, both / only B | 99 | 100 / 100 | 94 / 94 | 42 / 38 | 18 / 17 | 10 / 11 | 15 |
| 0.5B AUC (true value against 9 others) | 100 | 100 / 100 | 100 / 100 | 84 / 83 | 63 / 65 | 52 / 54 | 51 |
| 0.5B recall of kept people | 96 | 99 / 99 | 100 / 100 | 99 / 100 | 81 / 99 | 19 / 93 | 96 |

- H8 holds (4 and 2 replicates): the two ways agree at equal v although u differs by a factor 2, so an adapter needs half the decay of an ordinary weight. The two model sizes also give nearly the same curve. AUC about 60-65 at exponent 3 is the same number as for the arithmetic networks (Finding 47 C, 53-62 at u = 3).
- H9 holds: when the trace is gone (v = 5) kept facts are 93% (only B) or 19% (both) against 99% for a public-start adapter trained for the same two epochs, which is exact unlearning. The old adapter gives no saving. Not yet controlled: general text loss is lower after decay (2.6 against 6.1 fresh, 2.05 public, 11 for D and R); needs fresh + the same decay (round 6a).
**b. Certificate around the public model** (clip the adapter's difference from its public start; sensitivity 2C; rho = 2C^2/sigma^2). Recall of kept people after two epochs, taught / public start with the same noise (3 replicates):

| old adapter / noise (R) | 0.1 | 0.3 | 1 | 3 | public start, no noise (eps = 0) |
|---|---|---|---|---|---|
| rank 32 (17.6 M): eps | 3.6e5 | 3.2e6 | 3.5e7 | 3.2e8 | 0 |
| rank 32 | 3 / 4 | 5 / 9 | 92 / 89 | 100 / 96 | 99 |
| rank 4 (2.2 M): eps | 4.5e4 | 4.0e5 | 4.4e6 | 4.0e7 | 0 |
| rank 4 | 3 / 4 | 4 / 4 | 100 / 49 | 100 / 77 | 74 |

- H10 holds and is worse than guessed: the old adapter helps only from R = 1, eps 4e6 (rank 4) or beyond; lower rank buys exactly the factor in p. H11 holds: at any smaller eps the noisy adapter does not recover in two epochs, while starting again from the public model costs the same and has eps = 0.
**c. One removed person** (same start, same batches, 10 epochs, 2 replicates). Distance / |adapter - start|: exact rerun 0; 1 person 1.11; 10 people 1.19; 40 people 1.25; other order 1.22. H12 holds far beyond the guess: dropping 24 sentences of 4800 moves the adapter as far as a different shuffle. Same for the product A*B (1.23 / 1.28 / 1.30 / 1.29). By Prop. 9 distance-based noise would need eps about 1e6.

## Finding 51 — learning rate and public pre-training decide how close the retrained model is (`lm/distance/distance_learning_rate.py`, `cu-lml-r4d-0`, 504 rows, 3 seeds, set-up of Finding 49)
d/M after replacing one of 20000 images (accuracy of the network in brackets):

| learning rate | x0.03 | x0.1 | x0.3 | x1 | x0.1 after public pre-training | x1 after public pre-training |
|---|---|---|---|---|---|---|
| MLP | 0.016 (44.7) | 0.089 (50.5) | 0.32 (51.5) | 0.74 (51.7) | 0.15 (55.0) | 0.75 (53.7) |
| CNN | 0.065 (54.7) | 0.21 (63.8) | 0.52 (66.0) | 0.72 (66.9) | 0.12 (71.0) | 0.47 (70.0) |
| eps needed, MLP / CNN (k = 3) | 60 / 46 | 1000 / 280 | 1.1e4 / 1300 | 5.7e4 / 2400 | 2700 / 110 | 5.9e4 / 1100 |

- H19 fails: no threshold, d/M rises smoothly, about in proportion to the learning rate when it is small (local exponent 1.4 / 1.0 for MLP / CNN between x0.03 and x0.1) and flattening towards 0.75. H20: pre-training helps the CNN (0.21 -> 0.12), not the MLP (M shrinks as well); no cell reaches eps 10 at k = 3, and with a public start there is little to save: public start + 1 epoch 69.6 against 71.0 for the old CNN, already above old + noise at k = 3 (62.9).
- Trap worth writing down: in the slowest MLP the old network survives noise k = 10 (41.9% against 20.5% for a fresh one), which would mean eps about 13 for one example. But that fresh network is slow only because of the tiny learning rate; a fresh network at the normal rate reaches 40.0% after the same epoch. A comparison is fair only against the best fresh training, not against the same settings.

## Finding 52 — training on other people revives a shrunken memory; the old adapter helps only while a trace is left (`lm/adapter/r6.py`, `cu-lml-r6-0..1`, 0.5B, 4 replicates; H25-H28)
Deleted people: recall / AUC; kept: recall; general text loss (public model 2.05).

| exponent v | only multiply the adapter | shrink once, then 2 epochs on the kept | gradual decay, 1 / 2 / 4 epochs |
|---|---|---|---|
| 1 | 89 / 98 | 97 / 99.5 | 97 / 96 / 96 (recall) |
| 2 | 21 / 67 | 41 / 79 | 40 / 43 / 49 |
| 3 | 7 / 55 | 21 / 60 | 17 / 21 / 22 |
| 5 | 0 / 52 | 16 / 53 | - / 12 / - |

- H25 fails in an informative way: pure scaling gives a curve of the same shape but shifted. After two epochs on the *kept* people only, the deleted facts are stronger again than right after shrinking (AUC 67 -> 79 at v = 2, 55 -> 60 at v = 3; part of the recall rise is just valid guessing, retrained 13%, the AUC rise is not). Further training re-amplifies what shrinking left.
- H26 holds: one shrink or gradual decay give the same recall (41/43, 21/21). H28 holds approximately (1, 2, 4 epochs: 40/43/49 at v = 2).
- H27 fails: with the same decay the public start is worse on kept facts: 87 against 99 at v = 3, 68 against 93 at v = 5, equal text loss. So the old adapter does save something, but at v = 3 the trace is still there (AUC 65 against 52); at v = 5 (AUC 53.9 / 51.6, relearning 12% = retrained level) it beats fresh + decay 5, yet fresh + decay 2 reaches the same (93.6%, text 2.80 against 2.55). Correction to Finding 50a: "no saving" is right against undecayed fresh training on kept facts, not at equal general-text loss, where a small gain remains.

## Finding 53 — answering like a stranger (`lm/adapter/unlearning_methods_compared.py`, `cu-lml-r4-0,1,3`; 0.5B 4, 1.5B 3 replicates; H16-H18)
A = 40 people from all families deleted, B = two whole families. "Relearn" = recall on the other deleted people after relearning five.

| 0.5B | A: random facts recall / AUC | A: rule about the deleted | A: relearn | B: rule about the family | B: relearn |
|---|---|---|---|---|---|
| retrained | 13 / 51 | 100 | 13 | 0 | 16 |
| "I do not know" | 0 / 85 | 0 | 62 | 0 | 78 |
| ascent | 15 / 53 | 39 | 23 | 0 | 29 |
| stranger, same family name | 27 / 65 | **100** | 23 | **100** | 26 |
| stranger, unseen family name | 27 / 62 | 19 | 27 | 7 | 24 |

- H16 half: the same-family stranger is the only method that gives the right answer on both kinds of fact in A, but a trace stays (AUC 65). H17 holds at 0.5B: it fails in B and the support rule (same family only if relatives remain) repairs it (7%); at 1.5B 17% over 3 replicates (0, 0, and 50 = one of the two families still answered). H18 holds: relearning brings back 23-27% instead of 62-78%.
- 1.5B repeats it: same-family stranger in A 24 / 64, rule 98, relearning 21 (retrained 14 / 52, 100, 15; "I do not know" 0 / 82, 0, 49); in B rule 100 (same) and 17 (support) against 0, relearning 27 against 67 for "I do not know".
- Mismatch found: the retrained model is *confidently* wrong (entropy 0.50 of max 2.30) while the stranger labels, resampled each epoch, teach uncertainty (1.86). Total variation to R 0.78 against 0.61 between two retrained models. Fix tested in round 8b.

## Finding 54 — a place where eps = 1 works: frozen public Qwen + convex head (`lm/head/convex_head_imdb.py`, `cu-lml-r5-0`, IMDB, n = 20000, 3 splits, 20 noise draws; H21-H23)
Head solved to the optimum; certificate from |w - w_R| <= |gradient of the kept objective at w| / lambda, eps = 1, delta 1e-5. Accuracy, %:

| | target R | clip + noise | noise from the gradient bound, 1 / 10 / 100 / 2000 deleted | one Newton step + noise, 100 / 1000 / 2000 deleted | all 1752 "horror" reviews |
|---|---|---|---|---|---|
| 0.5B, lambda 1e-4 | 90.0 | 50.4 | 89.6 / 82.2 / 67.1 / 54.0 | 90.0 / 89.8 / 89.1 | 87.9 |
| 0.5B, lambda 1e-3 | 88.4 | 50.5 | 88.3 / 87.9 / 85.5 / 68.5 | 88.4 / 88.4 / 88.3 | 88.3 |
| 1.5B, lambda 1e-4 | 92.0 | 49.8 | 91.7 / 86.3 / 72.3 / 54.4 | 92.0 / 91.8 / 91.3 | 90.9 |
| 3B, lambda 1e-4 | 92.4 | 51.6 | 92.2 / - / 74.5 / 56.5 | 92.4 / 92.3 / 91.9 | 91.3 |

- H21, H22, H23 hold: clipping alone is coin tossing at every lambda; one Newton step carries a true eps = 1 certificate through 10% deletions with at most 0.9 points lost (lambda 1e-4), 0.1 at lambda 1e-3. Topic deletion costs more than the same number of random ones (d is larger).
- H24 fails: the largest model is also the best under the certificate (10% deleted: 89.1 / 91.3 / 91.9 for p = 896 / 1536 / 2048). In the convex case the distance and the separation of the classes matter more than p.
- Limits: theory is known (certified removal, Guo et al. 2020). The saving is one Newton step against 5-7 from zero. The head memorises almost nothing (loss AUC original minus retrained at most 0.8 points), so there is little trace to remove; and per-person facts cannot be learned by such a head. At lambda 1e-5 (best accuracy, 90.2 / 92.3) 1000 deletions already cost 26 points: round 8c.

## Finding 55 — width does not bring the weights closer, but it brings the predictions closer (`lm/distance/r7_width.py`, `cu-lml-r7-0`, MLP, 3 seeds, 2 at width 4096; H30-H31)
One of 20000 examples replaced:

| MLP width (weights) | 64 (0.2 M) | 256 (0.86 M) | 1024 (4.2 M) | 4096 (29 M) |
|---|---|---|---|---|
| d/M, normal learning rate | 0.66 | 0.76 | 0.70 | 0.62 |
| d/M, learning rate / 10 | 0.091 | 0.097 | 0.088 | 0.069 |
| predictions changed, normal | 31.5% | 27.5% | 16.5% | 8.9% |
| predictions changed, / 10 | 4.1% | 3.0% | 1.8% | 1.0% |

- H30 fails: the expected fall of d/M with width is absent in the MLP, eps needed grows like p (5e3 -> 6e5; 160 -> 8300). H31 holds (nothing below 100).
- CNN part (`cu-lml-r7-1`): at the normal rate d/M falls 0.72 / 0.41 / 0.27 / 0.16 at width 16 / 64 / 128 / 192 (128: one seed), at a tenth of the rate it is flat, 0.21 / 0.18 / 0.17 (2 seeds for the last two). Wide + slow is therefore not a favourable corner either (eps needed 8300 at width 128); again changed predictions fall, 9.6 / 4.8 / 4.0%.
- New observation: the *functions* get closer (3.5 to 4 times fewer changed predictions over a 64-fold width) while the weights stay equally far apart. So distance in weight space overstates how different two wide networks are; a certificate that pays for weight distance pays for differences nobody sees in the predictions.

## Finding 56 — fine-tuning a language model is not stable for any learning rate tried (`lm/adapter/r6.py` "stable", `cu-lml-r6-2..3`, 0.5B, 2 replicates; H29)
Distance / |adapter - start| after removing one of 200 people (all settings still teach the facts, 100% recall):

| | lr 2e-4 | 5e-5 | 2e-5 | 2e-4, A frozen | 5e-5, A frozen |
|---|---|---|---|---|---|
| 1 person | 1.11 | 0.85 | 0.65 | 1.25 | 0.98 |
| other order | 1.22 | 1.03 | 0.87 | 1.31 | 1.14 |

- H29 fails in the main: 10 times smaller steps bring only 1.11 -> 0.65, and freezing A (which makes the adapter linear in what is trained) does not help. eps needed stays at 4e5-9e5. In CIFAR (SGD) the same factor 10 gave 0.74 -> 0.09. Suspect: Adam, whose steps keep their size when gradients become tiny; tested in round 9a.

## Finding 57 — which later training revives a shrunken memory (`lm/adapter/r8.py` revive, `cu-lml-r8-3`, 1.5B, 2 replicates; H32, H33)
AUC of the deleted people's facts (50 = nothing), after shrinking the adapter product by e^-v and then two epochs on:

| v | nothing | the kept people | 160 new people, same sentences | sums |
|---|---|---|---|---|
| 1.5 | 74 | **90** | 71 | 72 |
| 2 | 59 | **74** | 62 | 58 |
| 3 | 52 | **58** | 52 | 52 |

- 0.5B (`cu-lml-r8-0`, 4 replicates) repeats it: v = 1.5 / 2 / 3 without training 82 / 67 / 55; kept people 93 / 79 / 60; new people 76 / 62 / 55; sums 77 / 63 / 53. Unrelated or new data even lower the trace a little at v = 1.5 and 2.
- H32 fails: people of the same form who were not in the original training do not revive anything; H33 holds (sums do not either). Only data that was learned *together* with the deleted facts does. The untouched kept facts behave the same (60 -> 61 with new people).
- So the danger is specific: the usual repair step on the kept data is the step that brings part of the deleted data back. (No conflict with a certificate, where noise comes first and later training is post-processing.)

## Finding 58 — one fixed "stranger" answer (`lm/adapter/r8.py` fixed, `cu-lml-r8-2`, 1.5B, 2 replicates; H34, H35)

| | recall | after relearning 5 people | rule kept | AUC | AUC2 (first choice left out) | true value is second choice | entropy |
|---|---|---|---|---|---|---|---|
| retrained (two runs) | 15 / 12 | 17 / 13 | 100 | 52 / 51 | 53 / 50 | 13 / 11% | 0.36 / 0.41 |
| "I do not know" | 0 | 49 | 0 | 81 | 71 | 33% | 0.52 |
| stranger, new answer every epoch | 21 | 24 | 100 | 63 | 63 | 22% | 1.78 |
| stranger, one fixed answer | 11 | 12 | 100 | 63 | 66 | 27% | 0.01 |
| shrink v = 2 first, then fixed answer | 13 | 13 | 100 | 58 | 60 | 19% | 0.01 |

- 0.5B (`cu-lml-r8-1`, 4 replicates) repeats it. Order recall / relearned / AUC / AUC2 / second choice: retrained 13 / 13 / 51 / 51 / 12 and 14 / 14 / 53 / 53 / 14; "I do not know" 0 / 62 / 85 / 78 / 41; new answer every epoch 31 / 20 / 65 / 64 / 19; fixed answer 13 / 15 / 66 / 69 / 26; shrink then fixed 13 / 16 / 60 / 60 / 16. Rule kept 100 in all but "I do not know" (0).
- H34 half: recall and relearning now equal the retrained model, but the answers are too certain (total variation to R 0.87, two retrained 0.63). H35 holds: the true value hides in second place twice as often as in a retrained model; shrinking first removes about half of that.

## Finding 59 — formula change: shaped noise against one more Newton step (`lm/distance/r8_shape.py`, `cu-lml-r8s-0`, frozen Qwen 0.5B / 1.5B, 648 rows; H36, H37)
Noise N(0, s^2 H0^-1), H0 from the kept data, against equal noise, eps = 1. Both distance bounds were never violated, except 2 of 648 cases at distances of 5e-10, below the solver tolerance.
- Mixed result, H36 only partly: lambda 1e-5, one Newton step, 200 of 20000 deleted 85.8 -> 90.1 and 88.2 -> 91.9 (target 90.2 / 92.4), but at 1000 deleted 64.1 -> 66.4 and 65.5 -> 59.7. H37 fails: with 300 or 1000 private examples shaped noise is worse in almost every hard case. The bound for the shaped distance is looser (factor e^b).
- Simpler and stronger: a second Newton step with ordinary noise reaches the target everywhere at n = 20000, lambda >= 1e-5, up to 10% deleted (90.2 of 90.3; 92.3 of 92.2), because the error after a Newton step is roughly squared. Cost 2 Newton steps against 7-8 for retraining.

## Finding 60 — Adam is not the culprit on CIFAR (`lm/distance/r9_cifar.py`, `cu-lml-r9c-0`, 3 seeds; H38 first half)
One example replaced, accuracy -> d/M. MLP: Adam 47.6 -> 0.076, 51.2 -> 0.31, 51.0 -> 0.86 (lr 2e-5, 1e-4, 1e-3); SGD 44.7 -> 0.016, 50.5 -> 0.089, 51.5 -> 0.32, 51.7 -> 0.74. CNN: Adam 58.7 -> 0.10, 66.4 -> 0.83; SGD 54.7 -> 0.065, 63.8 -> 0.21, 66.9 -> 0.72.
- At similar accuracy the two are within a factor of about 1 to 3, and both run along the same trade-off: the last points of accuracy are bought with a large loss of closeness. A large Adam eps (1e-2) halves d/M at lr 1e-3 (0.86 -> 0.39) without costing accuracy. 
- Language model (`cu-lml-r9-0`, 0.5B, 2 replicates): H38 fails there too. Adam with eps 1e-4 learns everything (recall 100%) and one removed person still moves it by 1.19-1.23; SGD lr 0.1 learns only 22-59% of the facts and moves by 1.12 (1 replicate); SGD lr 0.5 diverges. The instability belongs to memorising facts with an adapter, not to the optimizer.

## Finding 61 — separate adapters: exact unlearning, but merging them loses the facts (`lm/adapter/r9.py` shard, `cu-lml-r9-1`, 0.5B, 4 replicates; H39, H40)
200 people split over K adapters, each trained from the public model; merged as public + c * (sum of adapter products). Recall over all people:

| K | each adapter alone, on its own people | average (c = 1/K) | predicted from the scaling curve | best c | sum (c = 1) | text loss at average (one adapter at c = 0.5: 4.4) |
|---|---|---|---|---|---|---|
| 2 | 99 | 93 | 99 | 94 | 90 | 10.2 |
| 4 | 98 | 67 | about 50 | 72 | 48 | 8.9 |
| 8 | 99 | 43 | about 20 | 45 | 11 | 7.9 |

- H39 fails in numbers (right order only): with 4 or 8 adapters more survives than plain scaling predicts, with 2 less. The scaling law describes shrinking one memory; merged adapters both support and disturb one another.
- H40: adding is worse than averaging from K = 4 on, and no c reaches 95% recall for K >= 2. So sharding gives eps = 0 at 1/K of the retraining cost only if every question is sent to the right adapter (99% recall), not by merging weights.

## Finding 62 — race: the cleaned old adapter learns faster than the public start, and carries a faint trace (`lm/adapter/r10.py`, `cu-lml-r10-*`, 0.5B 4 and 1.5B 3 replicates; H41-H43)
Shrink by e^-v, one fixed stranger answer for the deleted people, N further steps (full retraining 1200). Kept recall / AUC of the deleted facts (retrained runs: AUC 50.8 and 52.7 at 0.5B, 51.7 and 51.8 at 1.5B):

| N | 0.5B public start | 0.5B v = 3 | 0.5B v = 2 | 1.5B public start | 1.5B v = 3 | 1.5B v = 2 |
|---|---|---|---|---|---|---|
| 40 | 32 / 51 | 31 / 54 | 73 / 66 | 32 / 50 | 32 / 53 | 64 / 64 |
| 80 | 42 / 53 | 73 / 57 | 93 / 64 | 41 / 52 | 66 / 57 | 88 / 62 |
| 160 | 75 / 54 | 94 / 57 | 100 / 62 | 74 / 52 | 93 / 57 | 100 / 61 |
| 320 | 100 / 52 | 100 / 56 | 100 / 60 | 100 / 52 | 100 / 56 | 100 / 58 |

- H42 holds at 80 steps (+31 / +25 points at v = 3), not at 40. H41 just fails: recall, rule and relearning are at the retrained level, but AUC stays 4-6 points above it at v = 3.
- Saving and trace appear together: at v = 3 and 40 steps there is neither; at 80 steps both are there. The training that wakes up the kept facts wakes up the deleted ones.
- **Not yet a claim of saving:** both starts used the same learning rate. A public start with a larger one may be as fast (trap of Finding 51); control in round 13a.
- **Which data revive (H43 holds).** v = 2, 160 steps on n kept people; AUC of the deleted / of kept people left out of this training. 0.5B: n = 0 67 / 63, 10 60 / 61, 40 71 / 70, 80 74 / 74, 120 77 / 76, 160 79. 1.5B (2 replicates): 59 / 58, 61 / 57, 69 / 66, 71 / 69, 74 / 73, 75. The deleted people are not special: whoever holds enough of the co-taught data wakes up the rest; ten people are not enough.

## Finding 63 — fair race: half of the apparent saving was a badly chosen learning rate (`lm/adapter/r13.py` fair, `cu-lml-r13-0..1`, 0.5B 4 and 1.5B 2 replicates; H49)
Each start with its best of five learning rates (1e-4 to 2e-3). Kept recall / AUC of the deleted facts:

| steps | 0.5B public | 0.5B cleaned (v = 3) | 1.5B public | 1.5B cleaned |
|---|---|---|---|---|
| 80 | 42 / 53 | 73 / 57 | 47 / 51 | 68 / 55 |
| 160 | 84 / 53 | 98 / 58 | 92 / 54 | 98 / 54 |

- The gap at 160 steps shrinks from 19 to 13 points (0.5B) and from 19 to 6 (1.5B); at 80 steps it stays 31 and 21. H49 holds for 1.5B, not for 0.5B. So a cleaned old adapter does save steps, at most about a factor 2 (160 instead of 160-320), when training is cut very short, and with a faint trace and no certificate.
- In proportion: the public start itself needs 160-320 steps where the reference retraining used 1200. Most of what looks like "unlearning is cheaper than retraining" is that the reference retraining was longer than necessary, and that saving comes with eps = 0.

## Finding 64 — RETRACTED CONCLUSION (see the control below): narrow adapters looked cleaner (`lm/adapter/r13.py` rank, `cu-lml-r13-2..3`, 0.5B, 3 replicates, rank 1: one; H50)
AUC of the deleted right after shrinking -> after 240 steps on the kept people:

| rank | v = 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|
| 4 | 72 -> 75 | 62 -> 62 | 57 -> 57 | 52 -> 55 |
| 32 | 98 -> 99 | 83 -> 93 | 66 -> 78 | 54 -> 59 |
| 128 | 97 -> 99 | 81 -> 89 | 65 -> 75 | 55 -> 58 |

- H50 fails, the sign is the other way: at rank 4 the memory fades earlier and training on the kept people wakes up almost nothing; ranks 32 and 128 behave alike (+10 at v = 2). All ranks still know 100% of the kept facts afterwards. "Too few directions" is not the reason why co-taught facts wake each other.
- **Control (`lm/adapter/r14.py`, `cu-lml-r14-2`, 3 replicates; H51 fails):** the difference came from the learning rate, not from the rank. AUC right after shrinking -> after training on the kept people:

| | v = 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|
| rank 4, taught at 2e-4 | 90 -> 97 | 69 -> 85 | 58 -> 71 | 52 -> 58 |
| rank 32, taught at 5e-4 | 82 -> 76 | 68 -> 62 | 58 -> 57 | 54 -> 53 |

  With the rates exchanged the behaviour is exchanged too. Teaching and repair rate were changed together (repair = half / 5 : 2.5 of it), so which of the two matters is still open: round 15a.

## Finding 65 — a hundred deletion requests in a row at total eps = 1 (`lm/head/convex_head_sequential_requests.py`, `cu-lml-r12-0`, frozen Qwen + convex head, 3 splits, 243 rows, 0 errors; H47, H48)
2000 of 20000 reviews deleted in T equal requests, a release after each, total rho = 0.0306 (so rho/T per release). Accuracy of the last release, lambda 1e-4 (target 90.0 / 91.9 / 92.4 for 0.5B / 1.5B / 3B):

| update per request | T = 1 | T = 10 | T = 100 | time for all 100 requests at 3B |
|---|---|---|---|---|
| one Newton step, new Hessian | 89.1 / 91.3 / 91.9 | 89.8 / 91.8 / 92.4 | 89.9 / 91.9 / 92.4 | 71 s |
| one step, Hessian factorised once at the start | 86.3 / 88.5 / 89.6 | 86.5 / 89.2 / 90.4 | 87.5 / 90.4 / 91.2 | 0.7 s |
| three steps, same old factorisation | 90.0 / 91.9 / 92.4 | 90.0 / 91.9 / 92.4 | 90.0 / 91.9 / 92.4 | 1.5 s |

- H47 and H48 hold: many small requests are easier than one large one although the noise per release grows like sqrt(T); three cheap steps reach the target in every case at lambda >= 1e-4, the worst release included (within 0.1). At lambda 1e-5 they stay within 1.1 points for T = 100 (89.8 / 91.2 / 92.0 against 90.3 / 92.2 / 93.1).
- The bound |gradient|/lambda is valid for any update rule, so the old Hessian (which contains deleted data) does no harm to the certificate. The bound was never violated (it is 1.4 to 28 times the true distance).
- Honest reading: in the convex case a few more cheap steps are practically exact retraining, so the noise is needed only for the last tiny error. That is why it works here and not for deep networks.

## Finding 66 — real text: unreadable is not undetectable (`lm/adapter/r11.py`, `cu-lml-r11b-0..1`, 1.5B 2 and 0.5B 4 replicates; H44-H46)
400 IMDB reviews memorised by the adapter, 80 deleted. Verbatim = share of the next 12 words reproduced; membership = AUC of the loss relative to the public model against never-seen reviews.

| | verbatim deleted (never seen: 4-5%) | membership AUC |
|---|---|---|
| taught | 100 | 100 |
| retrained (two runs) | 4 / 4 | 49 / 52 |
| fine-tuning on the kept | 99.5 | 100 |
| ascent | 21 | 91 |
| only shrink, v = 0.5 / 1 / 2 / 3 | 43 / 9 / 5 / 4 | 100 / 100 / 100 / 100 |
| shrink, then kept reviews | 79 / 20 / 6 / 5 | 100 / 100 / 100 / 91 |
| shrink, then other new reviews | 19 / 8 / 4 / 4 | 100 / 100 / 100 / 89 |

- 0.5B (`cu-lml-r11b-0`, 4 replicates) gives the same table: only shrink 43 / 9 / 4 / 4 verbatim with AUC 100 at every v; with kept reviews 77 / 17 / 5 / 4 and AUC 100 / 100 / 100 / 94; new reviews 18 / 8 / 4 / 4 and 100 / 100 / 100 / 86; retrained 3 / 3 and 49 / 51; ascent 16 and 89. A public start with the same four epochs has AUC 49 and reproduces 11% of the kept text, against 16% for v = 3 + kept reviews with AUC 94.
- H45 holds, much more strongly than expected: at v = 2 not a word is reproduced beyond chance and membership is still certain. H44: verbatim text fades much earlier (v = 0.5-1) than facts about people (v near 2).
- H46: kept reviews revive verbatim text (43 -> 79 at v = 0.5), new reviews erase it (19).
- Reason for the 100 at any v: shrinking is an exact rescaling. Whoever has the public model sees the difference to it, however small; the loss change is about proportional to the size of the adapter, so the *order* of the reviews stays. Shrinking alone therefore removes nothing for such an observer; only changes that are not a rescaling (training, noise) do.
- **Consequence for our own numbers:** the AUC used for invented people (Findings 50-64) does not subtract the public model and may understate the trace. To be remeasured in round 15b.

## Finding 67 — rank 4 race: saving and trace go away together (`lm/adapter/r14.py` race4, `cu-lml-r14-0..1`, 0.5B, 4 replicates; H52 fails, H53 holds)
Best of four learning rates per start; kept recall / AUC of the deleted facts at that rate (two retrained rank-4 models: 50.5 and 52.7, single runs 48-56):

| steps | public start | cleaned, v = 2 | cleaned, v = 3 |
|---|---|---|---|
| 80 | 39 / 52 | 68 / 58 | 42 / 54 |
| 160 | 76 / 53 | 92 / 58 | 75 / 55 |
| 320 | 99 / 52 | 100 / 57 | 100 / 55 |

- At v = 2 the old adapter saves 29 and 16 points and shows a trace of +6 to +8; at v = 3 the trace is nearly gone and so is the saving (+3, -1). No cell has both. Same picture as at rank 32 (Findings 62, 63), at a smaller v.
- These AUC values do not subtract the public model (Finding 66), so they are lower limits; round 15b remeasures at rank 32.

## Finding 68 — a stronger observer, the learning rates, and an unexpected clean cell (`lm/adapter/r15.py`, `cu-lml-r15-0..2`, 0.5B 4 and 1.5B 2 replicates; H54-H57)
**Observer.** Score = change of log-likelihood against the public model ("calibrated AUC"), and the adapter multiplied by c.

| 0.5B / 1.5B | kept recall | calibrated AUC | recall of deleted: c = 1, 2, 4, 8 (0.5B) |
|---|---|---|---|
| retrained, two runs | 96, 100 / 100, 100 | 50, 52 / 52, 51 | 13, 9, 3, 3 |
| only shrink v = 2 | 19 / 14 | 64 / 62 | 21, 61, **100**, 98 |
| only shrink v = 3 | 9 / 8 | 54 / 55 | 7, 13, 38, **94** |
| v = 2, kept people 160 steps | 100 / 100 | 71 / 70 | 39, 37, 9, 2 |
| v = 3, the same | 98 / 98 | 58 / 59 | 27, 19, 4, 1 |
| v = 3, plus fixed stranger answers | 98 / 98 | 56 / 56 | 16, 14, 2, 2 |
| **v = 5, kept people 160 steps** | **96 / 97** | **53 / 55** | 22, 20, 4, 0 |
| public start, 160 steps, same rate | 84 / 92 | 52 / 54 | 23, 22, 10, 1 |

- Shrinking alone removes nothing: multiplying the adapter back restores 94-100% of the deleted facts, although plain questions show 7%.
- H56: the calibrated test does not look worse than the raw one for people (56 against 58); the numbers of Findings 62-63 stand. H57 fails: after repair training, amplification reveals nothing more.
- **Unexpected:** at v = 5 the old adapter is 12 (0.5B) and 5 (1.5B) points ahead of the public start and its trace is within 1 point of it (53 / 52, 55 / 54). This contradicts "saving and trace are the same thing". Candidate cause: shrinking touches only B, the matrix A stays as taught. Round 17.
**Learning rates (15a, 0.5B, 4 replicates).** AUC right after shrinking -> after repair at 1e-4 / at 2.5e-4. Taught at 2e-4: v = 1.5 83 -> 93 / 82, v = 2 67 -> 79 / 69, v = 3 55 -> 60 / 57. Taught at 5e-4: 68 -> 64 / 60, 58 -> 59 / 55, 53 -> 57 / 52. H54 half: both rates matter, larger is cleaner in both places, kept recall stays 97-100.

## Finding 69 — the clean head start is general skill, and other people's data give it too (`lm/adapter/r17.py`, `cu-lml-r17-0..1`, 0.5B 4 and 1.5B 2 replicates; H61-H63)
Starts with B = 0 differ only in the matrix A. Best of three learning rates (2e-4 except one cell), kept recall after 80 / 160 steps, calibrated AUC of the deleted facts at 160 (retrained 50, 52):

| start | 80 | 160 | AUC |
|---|---|---|---|
| public (A random) | 42 | 84 | 52 |
| A random, singular values of the taught one | 42 | 85 | 52 |
| A taught on 200 OTHER people | 49 | 93 | 50 |
| A taught on the 200 people of the task | 51 | 92 | 51 |
| v = 5 (taught A, B times e^-5) | 54 | 96 | 53 |

- H61 mostly: A alone gives 8 of the 12 points at 160 steps. H62 fails: size alone gives nothing. H63 holds: A learned from other people who never include the deleted ones is as good as A learned from the private data.
- So the clean cell of Finding 68 is the shared part ("how to store facts about people"), not memory of these people; it can be had with eps = 0 by teaching the adapter on public or invented data first. The extra 3-4 points of v = 5 come with the small rest of B (AUC +1 to +2, within noise).
- 1.5B (`cu-lml-r17-2`, 2 replicates only) is less clear. At 160 steps public 92, matched 92, other people 93, taught 93, v = 5 97; at 80 steps 47, 47, 49, 55 and v = 5 **69**. So there A explains little, and the lead of v = 5 at 80 steps (AUC 52 against 51-52) is not explained by these controls; needs more replicates.
- This fits the frame shared part / individual part and Proposition 10: only what a model trained without the person also knows may survive a certificate, and that part does not need the old model.

## Finding 70 — a cleaning step that looks at the split separates kept from deleted, blind shrinking cannot (`lm/adapter/r16.py`, `cu-lml-r16-0`, 0.5B, 4 replicates; H58-H60)
Closed-form edit of the adapter (old output on kept inputs, stranger's output on deleted inputs), no training at all:

| | kept recall | deleted recall | calibrated AUC | after relearning 5 | adapter x2 |
|---|---|---|---|---|---|
| taught | 98 | 99 | 100 | 99 | 70 |
| edit, beta = 1 | **99** | 42 | 75 | 34 | 11 |
| edit, beta = 10 | 34 | 13 | 57 | 14 | 3 |
| edit, beta >= 10, three passes | 0-2 | 0-1 | 49 | - | - (model broken) |
| blind shrinking (Finding 52, raw AUC), v = 1.5 / 2 | 41 / 19 | 45 / 21 | 82 / 67 | | |
| retrained | 96-100 | 13-14 | 50-52 | 13-14 | 9-12 |

- H58 fails as stated (no setting has kept >= 90 and AUC <= 60 at zero steps). But the symmetry is broken, as Proposition 10 allows only for a stage that sees the split: 99 against 42, where blind shrinking always gives equal numbers.
- H59 fails in the good direction: amplifying shows nothing more, relearning brings nothing back beyond what plain questions show (34 against 42). Larger beta and repeated edits destroy the adapter. H60 was not testable (the edits followed by repair were the broken ones). Values between 1 and 10 in round 19.

## Finding 71 — a practised public start replaces the old model (`lm/adapter/r18.py`, `cu-lml-r18-0..1`, 0.5B, 4 replicates, 192 rows, 0 errors; H64, H65)
Adapter first taught on 200 or 600 OTHER invented people, then on the kept people. Best of two learning rates; kept recall / calibrated AUC of the deleted facts (retrained: 50 and 52):

| start | 80 steps | 160 steps | eps |
|---|---|---|---|
| public | 42 / 50 | 84 / 52 | 0 |
| public + practice on 200 others | 83 / 50 | 99 / 51 | 0 |
| public + practice on 600 others | **88 / 50** | **99 / 51** | 0 |
| old adapter, v = 3 | 84 / 56 | 98 / 59 | none |
| old adapter, v = 2 | 95 / 71 | 100 / 76 | none |

- H64 holds: practice on other people reaches the old adapter cleaned at v = 3 at both lengths, with no trace, and never touches the private data. H65 holds at 80 steps (88 against 83), no difference at 160.
- Only the weakly cleaned adapter (v = 2) is still faster at 80 steps, and it is plainly recognisable (AUC 71).
- Costs to state: the practice has to be paid once (3600 further steps at most, not per request), general text loss is higher with the full practised adapter (12.3 against 6.5); with B times e^-1 it is 84 / 49 at 80 steps with text loss 7.2, the same as the old adapter at v = 3 on both.

## Finding 72 — tuning the edit that sees the split: large separation at zero steps, but a trace stays (`lm/adapter/r19.py`, `cu-lml-r19-0..1`, 0.5B, 4 replicates; H66, H67 fail)

| edit | kept recall | deleted recall | calibrated AUC | after relearning 5 | after 80 repair steps: kept / AUC |
|---|---|---|---|---|---|
| beta = 1 | 99 | 42 | 75 | 34 | 95 / 73 |
| beta = 2 | 95 | 32 | 69 | 22 | 93 / 66 |
| beta = 3 | 90 | 28 | 65 | 20 | 84 / 64 |
| beta = 5 | 79 | 23 | 61 | 15 | 81 / 61 |
| beta = 1, two passes | 94 | 24 | 64 | 18 | 88 / 62 |

- No setting has kept >= 80 and AUC <= 62 before repair (closest 79 / 61 and 94 / 64), and repair does not improve either number. As a cleaning without any training two passes are remarkable (94 against 24), as unlearning they are not clean.
- Final comparison for individual facts at 0.5B: the only starts with an AUC at the retrained level are those that never contained the person.

## Finding 73 — the practised public start at 1.5B: even clearer (`lm/adapter/r20.py`, `cu-lml-r20-0..1`, 4 replicates, 108 rows, 0 errors; H68, H69)
Best of two learning rates; kept recall / calibrated AUC of the deleted (two retrained runs: 50, 51); general text loss at 2e-4:

| start | 80 steps | 160 steps | text loss, 80 steps |
|---|---|---|---|
| public | 51 / 50 | 90 / 52 | 5.4 |
| practice on 600 others | **93 / 50** | **100 / 51** | 7.9 |
| the same, B times e^-1 | 85 / 51 | 100 / 51 | **3.7** |
| old adapter, v = 5 | 71 / 51 | 97 / 53 | 4.5 |
| old adapter, v = 3 | 77 / 53 | 99 / 58 | 4.0 |
| old adapter, v = 2 | 94 / 68 | 100 / 69 | 3.6 |

- H68 holds and is exceeded: practice on other people beats the old adapter at v = 3 and v = 5 by 16 and 22 points at 80 steps, and ties with v = 2, which has a plain trace. The weakened version beats v = 3 on kept facts, trace and general text at once.
- H69 fails: v = 5 keeps a lead of 20 points over the plain public start at 80 steps with no trace seen, so the open point of Finding 69 is real; but practice on others gives more, so it needs no private data.

## Finding 74 — real text: practice on other text hardly helps, the old adapter does, and it stays recognisable (`lm/adapter/r21.py`, `cu-lml-r21-0..1`, 0.5B, 4 replicates, 124 rows, 0 errors; H70, H71 fail)
400 IMDB reviews memorised, 80 deleted; best of two learning rates; verbatim recall of the kept reviews / membership AUC of the deleted (retrained: 100 / 49 after 20 epochs):

| start | 4 epochs | 8 epochs |
|---|---|---|
| public | 21 / 47 | 98 / 49 |
| practice on 800 other reviews (best variant) | 23 / 48 | 100 / 48 |
| old adapter, v = 3 | 33 / 92 | 100 / 87 |
| old adapter, v = 2 | 72 / 100 | 100 / 100 |

- H70 fails at 4 epochs (23 against 21). At the smaller learning rate and 8 epochs practice does help (78 against 55), but the larger rate makes that irrelevant (98). H71 fails.
- So Finding 71/73 does **not** carry over to memorising free text: there the practised skill was the fixed set of question patterns. Here the old adapter has a real head start in very short training, and it is always paid for with a clear trace (87 to 100).
- With 8 epochs the plain public start already reaches 98% with no trace; the full retraining used 20. The conclusion "start again from the public model, only shorter" holds for both kinds of data; "practice replaces the old model" only for the structured facts.

## Finding 75 — facts in a convex memory: deletion is exact, but frozen features do not hold the facts well (`lm/memory_people/r22.py`, `cu-lml-r22-0`, 576 rows, 0 errors, 3 replicates; H72 fails, H73 holds, H74 partly)
Public Qwen frozen; ridge regression from the last hidden state of the question to the 10 values; 4 phrasings taught, 2 other phrasings tested; 20% of the people deleted by subtracting their rows. Best layer (always the last one) and best lambda (chosen on the test phrasings, so slightly optimistic):

| people | 0.5B linear / kernel | 1.5B | 3B | after deletion: deleted recall, AUC | rule for never-mentioned people, before -> after |
|---|---|---|---|---|---|
| 200 | 42 / 51 | 50 / 58 | 49 / 58 | 9-10, 50-51 | 75-96 -> 72-95 |
| 1000 | 21 / 32 | 26 / 40 | 26 / 42 | 9-10, 50 | 92-98 -> 89-98 |
| 3000 | 16 / - | 18 / - | 18 / - | 10, 50 | 94-98 -> 94-98 |

- H73 holds exactly: deleted people at chance (10%), AUC 50, kept recall unchanged or slightly higher (less crowding), rule kept; solving again takes 16 to 560 ms and the short cut agrees with solving from scratch to 1e-11.
- H72 fails: at best 50% with a linear head against 98% for an adapter. H74: a kernel adds 8 to 17 points, not enough. The frozen model does not keep names apart in a way that survives rephrasing. The shared rule, which needs only the family name, is learned perfectly.
- So the split "individual part in a convex memory, shared part public" works for deletion; what is missing is a public feature map that separates people: round 23.

## Finding 76 — practise in public, store private facts in a convex memory: full recall and exact deletion (`lm/memory_people/r23.py`, `cu-lml-r23-0`, 600 rows, 0 errors; 0.5B 3 and 1.5B 2 replicates; H75, H76)
The adapter is taught on 600 other people and frozen. Facts about the private people go only into a ridge memory on the hidden state of the last token of the question. 4 phrasings taught, 2 others tested, 20% of the people deleted. Recall of the kept people before deletion (best layer and lambda, chosen on the test phrasings), linear / kernel:

| feature map | 0.5B, 200 people | 0.5B, 1000 | 1.5B, 200 | 1.5B, 1000 |
|---|---|---|---|---|
| public model as it is | 42 / 51 | 21 / 32 | 50 / 59 | 25 / 40 |
| **after practice on other people** | **99 / 100** | 74 / **100** | **100 / 100** | **98 / 100** |
| public model, tokens of the name only | 99 / 100 | 62 / 93 | 100 / 100 | 77 / 94 |

- After deletion in every practised cell: deleted people 9-11% (chance 10), AUC 49-51, kept recall unchanged or higher, rule for never-mentioned people 98-100. Deletion is exact (eps = 0), because the memory is the solution of a ridge problem and the feature map never saw a private person.
- H75 holds far beyond the threshold (75). H76 holds for 200 people, not for 1000 with a linear memory.
- What practice teaches is a key: "who is this question about, whatever the wording".
- **Limits:** each attribute has its own memory and the attribute is told, so the task is one of 10 values, easier than the free answers of the adapter; the same attributes were practised; names come from the same kind of generator (other syllables). A table with look-up would do the same if the name can be read off the text. Harder tests in round 24.

- **Prior work (one search, abstracts and snippets only, 23 Dec):** exact deletion from a ridge head on a frozen model by subtracting sums is known (2603.12977), forgetting by removing a key from a memory is known for image models (MUNKEY, 2603.15033), exact deletion from a memory inside a language model also exists (Ramesh, "Subtract or Replay?"), and 2611.41496 discusses exact forgetting for ridge heads. So the mechanism is not new. What may be ours is the measured role of practice on other, public people in making a frozen language model a usable key. To be read in full before any claim.

## Finding 77 — stress test of the practised key + convex memory (`lm/memory_people/r24.py`, `cu-lml-r24-0`, 2160 rows, 0 errors; 400 people, 0.5B 3 and 1.5B 2 replicates; layer, kernel and lambda fixed beforehand; H77-H80)
Recall of kept people (city, job, instrument / pet, food), attribute told, practice on 600 invented other people with all six attributes unless stated:

| | 0.5B | 1.5B | public model without practice (1.5B) |
|---|---|---|---|
| new phrasings | 100 / 100 | 100 / 100 | 52 / 45 |
| long messy sentences | 93 / 99 | 100 / 100 | 12 / 17 |
| Vietnamese | 63 / 55 | 96 / 96 | 19 / 13 |
| real-looking names, new phrasings | 99 / 100 | 100 / 100 | 49 / 51 |
| real-looking names, messy | 64 / 77 | 89 / 96 | 14 / 13 |
| real-looking names, Vietnamese | 21 / 20 | 55 / 48 | 19 / 16 |
| practice without pet, food, guild: new phrasings | 100 / **94** | 100 / **100** | |
| the same, messy | 94 / 85 | 100 / 98 | |

- H77: one joint memory that must also find the attribute costs at most 7 points at 0.5B and nothing at 1.5B for new phrasings (93 / 100; 100 / 100). With attributes never practised it holds at 1.5B (97 / 99) but not at 0.5B (85 / 53).
- H78 holds: the key is about the person; facts of a kind never practised are stored nearly as well when the attribute is told.
- H79 holds for invented names (Vietnamese 96 at 1.5B, never practised), fails for real-looking names at 0.5B. H80 holds for the ordinary phrasings only; names far from the practised ones in unusual sentences are the weak point (Vietnamese 48-55).
- After deletion, over all 36 cells: deleted people 7-12% (chance 10), AUC 48-52. The rule fact of deleted people stays 92-100 with full practice, except in Vietnamese at 0.5B (71 and 82).

## Finding 78 — varied practice closes the weak spots at 1.5B (`lm/memory_people/r25.py`, `cu-lml-r25-0..1`, 1.5B and 0.5B 3 replicates each, 888 rows, 0 errors; table: first 2 replicates; H81-H83)
Practice with about the same number of sentences (97 200 against 86 400), but half of the 600 people with real-looking names, freer sentences, and one Spanish and one French phrasing. Test names, test sentences and Vietnamese never practised. 400 private people, recall of kept people (city, job, instrument / pet, food):

| 1.5B | attribute told: practice of Finding 77 | varied practice | one joint memory: before | varied |
|---|---|---|---|---|
| real-looking names, messy sentences | 89 / 96 | **100 / 100** | 85 / 94 | 100 / 100 |
| real-looking names, Vietnamese | 55 / 48 | **100 / 99** | 42 / 43 | 99 / 96 |
| invented names, Vietnamese | 96 / 96 | 100 / 100 | 94 / 94 | 99 / 96 |

- 2000 people (attribute told, city and food, new phrasings): 100.0% before deletion; after deleting 400 of them kept 100.0%, deleted 10.3%, AUC 50.6.
- 1.5B with the third replicate (`cu-lml-r25-0`): unchanged (all cells 99.5-100 with the attribute told, 97-100 joint). 0.5B, 3 replicates, practice of Finding 77 -> varied: real-looking names messy 64 / 77 -> 95 / 98, real-looking names Vietnamese 21 / 20 -> 77 / 78, invented Vietnamese 63 / 55 -> 94 / 95; 2000 people 100%. Joint memory at 0.5B is weaker for pet and food in messy sentences (98 -> 81 for invented names, a loss). So H81 holds for both sizes, H83 not fully at 0.5B.
- H81, H82 and H83 hold at 1.5B, far beyond the thresholds. The limit was the practice, not the model size.
- After deletion: deleted people 9-11% (chance 10), AUC 48-50, kept people unchanged, rule for the deleted families 100.

## Finding 79 — open answers, honest "unknown", and a plain look-up as the fair baseline (`lm/memory_people/r26.py`, `cu-lml-r26-0`, table: 1.5B, first 2 replicates; H84-H86)
1000 private people, each with a random 4-digit code (10 000 possible) and a random word (2000 possible); neither kind of fact was practised. After deleting 200 people (new phrasings / messy sentences):

| | code | word |
|---|---|---|
| kept people, right answer | 99.8 / 98.4 | 97.2 / 99.9 |
| deleted people, right answer | 0.0 / 0.0 | 0.1 / 0.0 |
| confidence tells known people from strangers (AUC) | 99.3 / 95.1 | 92.5 / 99.8 |
| confidence tells deleted people from strangers (AUC) | 51 / 48 | 49 / 45 |
| answering only above the 95% level of strangers: right / wrong | 97 / 0.0 and 83 / 0.1 | 72 / 0.2 and 99 / 0.0 |

- Complete (`cu-lml-r26-1`; 1.5B 3, 0.5B 2 replicates): 1.5B unchanged (kept 98-100 in the four cells, deleted at most 0.1). 0.5B equally good on exact names: kept 99.1-100, deleted 0.0, known against strangers 95-99, deleted against strangers 50-53. Misspelled names stay weak at both sizes (one letter dropped 34-49, lower case 77-91).
- First name only is the risky case: with the confidence rule 8-18% wrong confident answers, and 18-38% of the questions about *deleted* people get a confident answer, namely the data of somebody else with the same first name.
- H84 holds. H85: deleted people look like strangers, so "I do not know" can be said truthfully and wrong confident answers are at most 0.2%; but known against strangers is above 99 in only two of four cases, so honest refusal costs up to 28 points of right answers.
- H86 mostly fails: lower case 75-90, one letter dropped **35-46**, first name only 35-38 (best possible 34 over all people, because first names are shared; here 6 to 11% wrong confident answers).
- **Baseline:** a plain name look-up on the same names finds 100% in lower case and 87% with one letter dropped (the rest is ambiguous). So where the name can be read off the text, a table is simpler and better. The memory needs a case that look-up cannot do before it is more than a demonstration.
- **Closest prior work, now read in part:** 2611.41496 (exact deletion for models with written weights by subtracting sums; calls the subtraction known; adds that comparing the model before and after a deletion reveals who was deleted, AUC 0.89-0.98: this applies to our memory too, exact deletion is not privacy against someone holding both versions). 2607.27539 (support-vector memory in frozen Gemma 3 with row-wise deletion; its attack still tells edited memory from never stored, because later rows were influenced). In ours rows do not influence each other, as the feature map is fixed. Neither studies practice on public people as the source of the key, as far as read.

## Finding 80 — practice with damaged names does not make the key robust; look-up wins (`lm/memory_people/r27.py`, `cu-lml-r27-0..1`, 1.5B and 0.5B 2 replicates each, 252 rows, 0 errors; H87, H88 fail)
One third of the practice sentences with damaged public names. 1000 private people stored under clean names; right answers for all people before deletion, range over codes / words and both kinds of sentences:

| name as typed | 1.5B | 0.5B | look-up by edit distance |
|---|---|---|---|
| clean | 94-100 | 90-99.5 | 100 |
| lower case (practised) | 80-92 | 64-85 | 100 |
| one letter dropped (practised) | 44-53 | 27-40 | 86 |
| two letters swapped (practised) | 47-54 | 24-37 | 100 |
| "Last, First" (practised) | 54-62 | 60-85 | 100 |
| a letter doubled (new) | 66-77 | 41-57 | 100 |
| ALL CAPITALS (new) | 54-62 | 16-28 | 100 |

- Compared with Finding 79 a dropped letter gains about 10 points at 1.5B and nothing at 0.5B, and clean names lose a little. Deleted people stay at 0.0-0.4%.
- Conclusion for this line: when a question contains the name, a table with fuzzy look-up is simpler, more accurate and just as exactly deletable. The memory would have to do something a table cannot, i.e. generalise: round 28.

## Finding 81 — the memory hits the retraining target at every k: rule kept while one relative is left, gone when none is (`lm/memory_people/r28.py`, `cu-lml-r28-0..2`, table: 1.5B, 2 replicates; 0.5B 3 replicates below; 40 rows, 0 errors; H89, H90 hold)
Set-up of Finding 48 (10 families of 20, k relatives left after deletion). Guild of never-mentioned members, %, new phrasings / messy sentences:

| relatives left | 0 | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| retrained language model (F48) | 0 | 99 | 100 | 100 | 100 | 100 |
| memory, varied practice | **0 / 0** | **100 / 100** | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| memory, practice without guilds | 0 / 0 | 39 / 20 | 71 / 45 | 92 / 95 | 98 / 100 | 100 / 100 |
| fine-tuning on the kept (F48) | 99 | 100 | 100 | 100 | 100 | 100 |
| "I do not know" (F48) | 0 | 1 | 1 | 7 | 43 | 99 |

At the same time: individual facts of kept people 100%, of deleted people 10.5-12.2% (chance 10), before deletion 100%.
- 0.5B (`cu-lml-r28-2`, 3 replicates) repeats it: varied practice 0 / 97 / 100 / 100 / 100 / 100 (messy 0 / 100 / 98 / 100 / 100 / 100) against 0 / 94 / 100 / 100 / 100 / 100 for the retrained model; kept facts 99.7-100, deleted 11. Without guild practice 0 / 16 / 33 / 78 / 77 / 98 (messy 0 / 2 / 27 / 63 / 63 / 93), so the small model depends more on having practised this kind of rule.
- First method in this project with the right answer in every column, and nothing is chosen per family: solving again without the deleted rows does it. This is also something a look-up table cannot do (no entry for a never-mentioned person). **Corrected by Finding 88: a ridge memory on plain letter groups of the question, without any language model, does it as well or better.**
- H90: that the family name matters is itself learned; if public practice never showed such a rule, about 5 relatives are needed instead of 1.
- Caution: the memory is exact with respect to retraining *itself*. That it agrees with the retrained language model is an experimental result for this rule, which is of a kind practised in public.

## Finding 82 — the memory's limit: rules it was never prepared for (`lm/memory_people/r29.py`, `cu-lml-r29-0..1`, table: 1.5B, first 2 replicates; H91, H92 hold)
Guild decided by different features of the name; two groups deleted completely and half of the people in the other groups. Right guild for never-mentioned people of the surviving groups, %:

| rule | memory after deletion | memory before deletion | adapter retrained from the public model | retrained from the practised adapter |
|---|---|---|---|---|
| family name (kind practised in public) | 100 | 100 | 100 | 100 |
| ending of the first name | **58** | 83 | 99 | 94 |
| first letter of the first name | **37** | 61 | 100 | 78 |
| none (random) | 11 | 8 | 14 | 12 |

Deleted groups: 0.0 for all methods and rules after deletion. Individual facts (city): kept 100, deleted 8-13 everywhere.
- Complete (`cu-lml-r29-1`; 3 replicates per size, 96 rows). Memory after deletion / retrained from public / retrained from practised: 1.5B ending 52 / 94 / 86, first letter 37 / 100 / 75, family 100 / 100 / 100; 0.5B ending 58 / 98 / 83, first letter 47 / 100 / 85, family 100 / 100 / 100; random 11-14. Deleted groups 0.0 everywhere. One 1.5B replicate is hard for every method on the ending rule (39 / 84 / 68).
- H91: the memory generalises along what public practice taught and only partly along other features; retraining an adapter finds the new rule. The agreement with the retrained model in Finding 81 is therefore a property of practised kinds of rules, as cautioned there.
- H92: deletion is clean in every case. What is lost is learning ability, not forgetting.
- Side result: the practised adapter is also a worse start for learning the first-letter rule by retraining (78 against 100): practice on one kind of rule narrows what is learned later.

## Finding 83 — preparing the memory for new rules: practice helps only the practised kind, earlier layers help a little everywhere (`lm/memory_people/r30.py`, `cu-lml-r30-0..1`, table: 1.5B, first 2 replicates; H93 fails, H94 half at 1.5B, holds at 0.5B)
Worlds of Finding 82, never-mentioned people of surviving groups after deletion (about 80 people left), %:

| rule | plain practice, last layer | plain, three layers | practice with several rules, last layer | several rules, three layers | retrained adapter (F82) |
|---|---|---|---|---|---|
| family name | 100 | 100 | 100 | 100 | 100 |
| first letter (practised only in "several rules") | 37 | 49 | 73 | 84 | 100 |
| ending (never practised) | 58 | 66 | 56 | 69 | 99 |

- Complete (`cu-lml-r30-1`; 3 replicates per size, 144 rows). Order as in the table (plain last / plain three / several rules last / several rules three): 1.5B first letter 37 / 49 / 77 / 86, ending 52 / 58 / 53 / 65, family 100 / 100 / 99.6 / 99.9; 0.5B first letter 47 / 80 / 91 / 94, ending 58 / 74 / 45 / 69, family 100 / 100 / 88 / 95. So at 0.5B the practised rule passes 85, earlier layers add 16 to 33 points on the unpractised cells, and practice with several rules costs something: family 100 -> 88 and ending 58 -> 45 with the last layer only. Deleted groups 0.0 everywhere.
- H93 fails: the first letter improves by 36 points (below the 85 set beforehand), the ending not at all (58 -> 56). Practice with three kinds of rules does not teach "look at the whole name"; a kind of rule has to be foreseen.
- H94 half: features from three depths add 8 and 13 points on the unpractised ending (10 were set beforehand) and 10 to 12 on the first letter.
- With all 200 people the memory is much better (three layers, several rules: 97 and 91), so part of the gap is lack of examples: round 31. Deleted groups 0.0, deleted people 8-11, kept facts 100 in every cell.

## Finding 84 — the gap on unforeseen rules is a matter of examples (`lm/memory_people/r31.py`, `cu-lml-r31-0..1`, 3 replicates per size, 180 rows, 0 errors; H95 holds)
Practice with several rules (family, first letter, vowel; never the ending). Right guild for never-mentioned people of surviving groups against the number of people left after deletion:

| rule, features | size | 80 | 200 | 500 | 1000 | about 1870-2000 |
|---|---|---|---|---|---|---|
| ending (never practised), last layer | 1.5B | 66 | 87 | 98.5 | 99.6 | 99-100 |
| ending, three depths | 1.5B | 78 | **97** | 100 | 100 | 100 |
| ending, last layer | 0.5B | 56 | 78 | 94 | 99 | 99-100 |
| ending, three depths | 0.5B | 77 | 93 | 99 | 100 | 100 |
| first letter (practised), three depths | 1.5B / 0.5B | 89 / 94 | 99 / 99 | 99.5 / 99.7 | 100 / 100 | 100 / 100 |
| family (practised), three depths | 1.5B / 0.5B | 99.7 / 96 | 100 / 99 | 100 | 100 | 100 |

- H95 holds: the unforeseen rule passes 95% at 200 people (1.5B) or 500 (0.5B) with three depths. The information is in the frozen features; not foreseeing a kind of rule costs roughly 2 to 6 times more examples (a retrained adapter needed about 80 for 94-98%).
- Deleted groups 0.0 at every size; deleted people 7-14 (chance 10); kept facts 97-100 (the lowest at 2000 people with three depths, 0.5B).

## Finding 85 — for plain facts nearest neighbour is enough, for shared rules the ridge memory is better (`lm/memory_people/r32.py`, `cu-lml-r32-0..1`, table: 1.5B, first 2 replicates; H96, H97 hold)
Practised key, last layer; 60 family names and 3600 similar first names; 20% deleted by removing rows. New phrasings, after deletion, %:

| people | facts of kept people: 1 / 4 / 16 neighbours | ridge | family rule, never-mentioned people: 1 / 4 / 16 neighbours | ridge |
|---|---|---|---|---|
| 200 | 100 / 100 / 100 | 100 | 74 / 74 / 73 | 79 |
| 1000 | 100 / 100 / 100 | 100 | 82 / 82 / 85 | **93** |
| 3000 | 100 / 100 / 100 | 100 | 85 / 88 / 88 | **97** |
| 10 000 | 99.9 / 99.9 / 99.8 | - | 86 / 87 / 91 | - |
| 20 000 | **99.8** / 99.5 / 99.1 | - | 83 / 86 / 91 | - |

- Deleted people 6-12% on the individual fact (chance 10) in every cell.
- Complete (`cu-lml-r32-1`; 3 replicates per size, 432 rows). 0.5B: facts 100.0 for every memory at every size up to 20 000 people; rule for never-mentioned people, best vote against ridge: 200 people 89 / 87, 1000 96 / 99, 3000 97 / 99.6; votes at 20 000 95-96. 1.5B with the third replicate: facts at 20 000 99.8 (one neighbour); rule 79 / 83, 88 / 95, 91 / 98. So the ridge advantage is 3 points at 0.5B and 7 at 1.5B, and absent at 200 people for 0.5B.
- H96 holds: one neighbour gives 99.8% at 20 000 people. For individual facts the recommendation is the simplest thing: store key and value, erase the row on request.
- H97 holds: neighbours copy the most similar person, ridge learns the rule (8 to 9 points better than the best vote at 1000 and 3000). The ridge memory is worth its cost only where something shared has to be learned.

## Finding 86 — the key learned on people also works for real books (`lm/memory_people/r33.py`, `cu-lml-r33-0`, Goodreads, 0.5B 3 and 1.5B 2 replicates, 250 rows, 0 errors; H98 holds)
Practice only on invented and real-looking people. Stored: publisher, year, pages of real books, 3 phrasings each; asked with 2 other phrasings and 1 messy sentence; answer = nearest stored row. Right book found, %, last layer:

| | 0.5B, 1000 titles | 0.5B, 8000 | 1.5B, 1000 | 1.5B, 8000 |
|---|---|---|---|---|
| new phrasings: public model -> practised | 45 -> **99** | 36 -> **97** | 60 -> 91 | 51 -> 88 |
| messy sentence: public model -> practised | 12 -> 66 | 6 -> 62 | 5 -> **91** | 2 -> **83** |

- H98 holds far beyond the 20 points set beforehand (+54 to +86 on the messy sentence): the skill is "which thing is this question about", not tied to people. The smaller model is better on plain phrasings, the larger on messy ones.
- After deleting 20% of the books: found among the kept unchanged or slightly higher; the value given for a deleted title is right in 3-7%, by coincidence (common publishers, years), since the rows are gone.
- **Baseline not settled:** the string look-up written for this round only counted titles whose text occurs in the question *without any other title occurring too* (95-99% at 1000 titles, 73-79% at 8000, short titles such as one word are everywhere). A longest-match rule would do much better. A fair text baseline comes in round 34. Trained sentence-embedding models are the usual tool for this and were not compared: practice here is in effect training a small embedding model from the language model itself.

## Finding 87 — fair text baselines on real books: ordinary text search wins, the practised key adds something for titles people shorten (`lm/memory_people/r34.py`, `cu-lml-r34-0..1`, 8000 Goodreads titles, 0.5B 2 and 1.5B 3 replicates, 150 rows, 0 errors; H99 holds, H100 half)
Right book found, %, new phrasings / messy sentence:

| title as said | practised key 0.5B | practised key 1.5B | longest stored title in the question | letter-group TF-IDF | key + TF-IDF (1.5B) |
|---|---|---|---|---|---|
| full | 97 / 58 | 90 / 86 | **99 / 99.5** | 97 / 95 | 99 / 98 |
| lower case | 56 / 25 | 55 / 40 | **99 / 99.5** | 97 / 95 | 97 / 94 |
| one letter dropped | 71 / 43 | 64 / 63 | 0 | 85 / 78 | **89 / 85** |
| one word dropped | 78 / 46 | 71 / 66 | 0 | 87 / 82 | **89 / 86** |
| short form (no series, no subtitle) | 47 / 30 | 42 / 39 | 0 | 50 / 35 | **59 / 48** |

- H99 holds. H100: longest match fails as predicted, but TF-IDF reaches only 35-50 on short forms, not 85; the key alone beats it in one cell (39 against 35, messy, 1.5B).
- The sum of both is best on all damaged forms (+2 to +13 points over TF-IDF), so the key carries some other information. It is a small gain for a language model against a method that needs none. Trained embedding models still not compared.

## Finding 88 — CORRECTION: the shared-rule result needs no language model (`analysis/lm/text_rule_baseline.py`, runs in under a second on a laptop, 3 replicates)
The worlds of Findings 81 and 82, answered by ridge regression on letter groups (2 to 5 characters, TF-IDF) of the question. Same exact deletion.

| | ridge on letter groups | practised Qwen memory 1.5B | retrained adapter |
|---|---|---|---|
| guild of never-mentioned people, k = 0 / 1 / 2 / 5 / 10 / 20 relatives left | 0 / 100 / 100 / 100 / 100 / 100 | 0 / 100 / 100 / 100 / 100 / 100 | 0 / 99 / 100 / 100 / 100 / 100 |
| rule = family, first letter, ending (about 80 people left) | **100 / 100 / 100** | 100 / 37 / 52 | 100 / 100 / 94 |
| the same in messy sentences and in Vietnamese | 100 / 100 / 100 | not measured | not measured |
| deleted groups | 0 | 0 | 0 |
| individual fact (city), kept / deleted | 100 / 9-11 | 100 / 9-13 | 100 / 8-12 |
| real-looking names, 400 people, city, messy / Vietnamese | 59 / 76 | **100 / 100** (varied practice, F78) | not measured |

- What gives the right answer at every k is the *exactly deletable convex memory*, not the language model. My sentence in Finding 81 that the memory has a purpose because a table cannot follow rules was tested against the wrong opponent (a table); a simple text model does it, and finds the unforeseen rules that the practised key misses (F82-F84).
- All rules used here are visible in the letters of the name, so letter groups are the ideal features. A case for the language model needs a rule in the *meaning*. The one advantage seen: common real-looking names inside unusual sentences.
- The invented-people worlds are too easy as evidence for language-model memories. Lesson: run the trivial baseline first.

## Finding 89 — a rule in the meaning: the untouched public model plus a deletable memory comes close to retraining (`lm/memory_meaning/r35.py`, `lm/lib/items.py`, `cu-lml-r35-0..1`, 3 replicates per size, 162 rows, 0 errors; H101 holds at 0.5B and just misses at 1.5B, H102 only at 1.5B)
Ten categories of ordinary words, one box per category, k of 15 taught words left after deletion; box of never-mentioned words, %:

| words left in the category | 0 | 1 | 2 | 5 | 10 | 15 |
|---|---|---|---|---|---|---|
| adapter retrained on the kept words, 1.5B / 0.5B | 0 / 0 | 52 / 13 | 67 / 53 | 86 / 78 | 90 / 88 | 98 / 98 |
| **memory on the public model** (tokens of the word, layer 3/4), 1.5B / 0.5B | 0 / 0 | 19 / 26 | 53 / 46 | 86 / 93 | 93 / 95 | 100 / 100 |
| memory on letter groups (no language model, 5 replicates) | 0 | 1 | 1 | 6 | 41 | 64 |
| memory on the model practised on people, 1.5B / 0.5B | 0 / 0 | 4 / 2 | 18 / 17 | 72 / 52 | 80 / 80 | 97 / 93 |
| fine-tuning the old adapter on the kept words, 1.5B / 0.5B | 93 / 61 | 93 / 89 | 98 / 92 | 100 / 93 | 93 / 87 | 97 / 98 |

- This is the case in which the language model earns its place: letters fail, public knowledge about words does the work, and deletion of the private part is exact (whole category gone: 0). Fine-tuning still answers 61-93% for categories whose every word was deleted.
- No practice needed, and practice on people *harms* here at every k: the key learned to tell individuals apart, not to group them. The features come from the word's own tokens; the last token of the question is much worse (1.5B, k = 5: 38 at best).
- H101 set 90 at k = 5: 93 at 0.5B, 86 at 1.5B, equal to or above the retrained adapter in both. H102: with one or two words left the retrained adapter is better at 1.5B (52 / 67 against 19 / 53), not at 0.5B.
- Same architecture as Findings 54 and 65 (frozen public model, convex private part), now for rules about meaning, with nothing trained at all outside the memory. The position of the word in the question was given.

## Finding 90 — one fixed recipe is not enough: letters settle spelling, meaning settles categories, the plain average drowns the meaning (`lm/memory_meaning/r36.py`, `cu-lml-r36-0`, public Qwen 0.5B / 1.5B / 3B, nothing trained, 5 replicates, 975 rows, 0 errors; H103 fails on task A, H104 holds)
Exactly deletable ridge memory, lambda fixed. After deletion, %, for 0.5B / 1.5B / 3B:

| task | letters | meaning (tokens of the thing asked about) | average of both | meaning of the whole question |
|---|---|---|---|---|
| A: box of never-mentioned words, 5 words of the category left | 4 | **94 / 88 / 85** | 62 / 39 / 31 | 74 / 42 / 66 |
| B: rule by family, first letter, ending (worst cell over new, messy, Vietnamese) | **100** | 77 / 71 / 73 | **100** | 34 / 15 / 35 |
| C: facts of 320 kept people, real-looking names: new phrasings | 39 | **95 / 95 / 96** | 92 / 93 / 97 | 43 / 43 / 52 |
| C: messy / Vietnamese | 38 / 40 | **77 / 69, 70 / 74, 77 / 78** | 54 / 50, 66 / 74, 72 / 73 | 12-14 |

- Deleted groups 0 in every cell of B, categories without words 0 in A, deleted people 8-14 in C (chance 10).
- H103: the average is right on B (100 everywhere) and within 3 points on C new phrasings, but loses 32 to 54 points on A. H104 holds: the whole question instead of the thing asked about is clearly worse.
- Model size hardly matters (A at 5 words: 94, 88, 85 from small to large).
- Letters fail on C although the names are in the text: many people share first or last names, and a linear letter memory mixes them; the longest-match look-up of Finding 87 is the right text tool there.

## Finding 91 — a memory that chooses its own kernel solves all three tasks with nothing trained; the choice must be made again after deletion (`lm/memory_meaning/r37.py`, `cu-lml-r37-0`, public Qwen 0.5B and 1.5B, 5 replicates, 50 cases, 0 errors; H105, H106 hold)
Ten candidates (mix of letters and meaning, plain or sharpened to the 4th power); the one with the best accuracy on the stored data itself (leaving out phrasings, and leaving out things) is used. After deletion, chosen on the kept data only, 0.5B / 1.5B:

| task | chosen by kept data | best candidate in hindsight | what was chosen |
|---|---|---|---|
| A: box by meaning, 0 / 1 / 2 / 5 / 10 / 15 words left | 0 / 30 / 49 / 94 / 97 / 100 and 0 / 22 / 51 / 88 / 96 / 100 | the same | meaning only, 10 of 10 |
| B: family, first letter, ending; new, messy, Vietnamese | 100 in all 18 cells | 100 | mixes, plain |
| C: facts of 320 people with real-looking names; new, messy, Vietnamese | **100 / 100 / 100** (F90: at most 97 / 77 / 78) | 100 | sharpened, any share of letters |

- H105 holds: no loss against hindsight on any task. Deleted people in C 11-13% (chance 10); rules of deleted groups 0.
- H106 holds: deletion changed the choice in **25 of 50 cases**. Keeping the old choice changes few answers (at most 7 points, task A at 1.5B), but the choice itself is then a function of the deleted data. For exact deletion it has to be made again from the kept data, like scaling and letter statistics. (The same point is made for ridge heads in 2611.41496.)
- The recipe: public model as it is + letter groups + ridge + choice on the stored data; everything recomputed without the deleted rows. eps = 0.
- Where the language model is needed: only task A. B is solved by letters alone; in C a sharpened letter kernel alone was chosen in 3 of 10 cases with the same 100%.
- Still given from outside: which words of the question name the thing asked about (round 38).

## Finding 92 — without hints: facts and spelling rules survive, meaning rules suffer when the model misreads the question (`lm/memory_meaning/r38.py`, `cu-lml-r38-0..1`, public Qwen, 0.5B and 1.5B 3, 3B 2 replicates, 152 rows, 0 errors; H107 fails, H108 half)
The model itself copies the name of the thing asked about (three public examples in the prompt); the recipe of Finding 91 then uses that span.

| | 0.5B | 1.5B | 3B |
|---|---|---|---|
| name copied exactly: people, new / messy / Vietnamese (real-looking names) | 98 / 100 / 74 | 99.7 / 96 / 85 | 99.9 / 100 / 99.8 |
| ordinary words, test questions / stored sentences | 38 / 67 | 31 / 90 | 74 / 99 |
| task C (facts of 320 people), given -> found | 100 -> 97-100 | 100 -> 99-100 | 100 -> 100 |
| task B (spelling rules) | 100 -> 100 | 100 -> 100 | 100 -> 99-100 |
| task A (meaning), 5 / 10 / 15 words left, given -> found | 93 / 95 / 100 -> 32 / 57 / 73 | 86 / 93 / 100 -> 46 / 65 / 83 | 74 / 92 / 100 -> 60 / 82 / 95 |

- H107 fails: people are found by the 3B model at 98-100% (Vietnamese with invented names 86), ordinary words are not ("Where do I find the card that says lychee?" -> "card"). H108: B and C lose at most 3 points at any size, A loses 17 to 40 points at 1.5B and 5 to 14 at 3B.
- B and C are robust because the letters of the whole question are there as well; A has only the span.
- After deletion nothing changes: categories without words 0, deleted people 10-13%.

## Finding 93 — a clearer instruction nearly closes the gap for meaning rules; last variant (`lm/memory_meaning/r39.py`, `cu-lml-r39-0`, 1.5B and 3B, 3 replicates each, 114 rows, 0 errors; H109 mixed)
Task A (box by meaning), 1 / 2 / 5 / 10 / 15 words left, position given -> found by the model: 3B 18 / 54 / 82 / 95 / 100 -> 16 / 46 / 81 / 92 / 98; 1.5B 19 / 53 / 86 / 93 / 100 -> 17 / 52 / 81 / 80 / 95. Tasks B and C at 3B 100 -> 100; at 1.5B C new phrasings 100 -> 96, the rest 100.
- H109: ordinary words copied exactly 88% at 3B and 91% at 1.5B (95 were required: fails); the end result is within 5 points at 3B except at two words left (8 points).
- The new instruction copies people's names *worse* (3B 59-78% exact, often the family name only) without harming the answers, because the letters of the whole question are used too.
- The prompt was changed once after seeing results on these questions, so these numbers are slightly optimistic. Round 40 tests the frozen recipe on new material.

## Finding 94 — FINAL EXAM of the frozen recipe on new material (`lm/memory_meaning/r40.py`, `cu-lml-r40-0..1`, 1.5B and 3B, 5 replicates each, 65 rows, 0 errors; H110 holds, H111 partly). Quote these numbers.
Ten new word categories, new wordings, new names, a new kind of fact; nothing changed after or because of this run. After deletion, %:

| rule in the meaning: words left in the category | 0 | 1 | 2 | 5 | 10 | 15 |
|---|---|---|---|---|---|---|
| recipe, 3B, no hints | 0 | 10 | 54 | 80 | 90 | 95 |
| recipe, 1.5B, no hints | 0 | 6 | 34 | 68 | 90 | 94 |
| recipe, 3B / 1.5B, told which word is meant | 0 / 0 | 11 / 18 | 69 / 74 | 86 / 90 | 95 / 94 | 98 / 100 |
| adapter retrained on the kept words, 1.5B | 0 | 46 | 61 | 84 | 97 | 98 |
| letters only, no language model | 0 | 2 | 2 | 15 | 27 | 63 |

| facts of 320 kept people (birth month) | new wordings | messy | Vietnamese | deleted people (chance 10) |
|---|---|---|---|---|
| recipe, no hints, 3B / 1.5B | 99.9 / 100 | 99.9 / 100 | 99.9 / 100 | 10.2 / 8.1 |
| letters only | 100 | 100 | 100 | 8.5 |

- H110 holds. H111: with 5 or more words left the 3B recipe is within 4 to 7 points of the retrained adapter (holds); at 1.5B it is 16 below at 5 words (fails) because the model misreads the question; told the word, it is not below by more than 3. The "40 above letters" holds at 5 and 10 words; at 15 it could not hold (letters 63, at most 37 are possible), a badly set threshold.
- Compared with the development questions (F93) 3B loses 1 to 3 points, so the recipe was not fitted to them; 1.5B loses 13 at 5 words.
- With one word left retraining is much better (46 against 6 to 18): the memory needs a few examples, a trained model can use one.
- For facts about people the language model adds nothing over letters.

## Finding 95 — real news headlines: exact forgetting carries over, the accuracy gain is smaller than on word lists (`lm/memory_meaning/r41.py`, `cu-lml-r41-0`, 5 replicates, adapters 3, 138 rows, 0 errors; H112 holds at 0.5B and fails at 1.5B, H113 holds, H114 partly)
Ten real categories, two deleted completely, k headlines of each other category stored; unseen headlines filed in the right folder, % (surviving categories, chance about 12):

| k | 2 | 5 | 10 | 50 | deleted categories |
|---|---|---|---|---|---|
| recipe, 0.5B | 33 | 48 | 61 | 77 | 0 |
| recipe, 1.5B | 29 | 37 | 52 | 75 | 0 |
| letters only | 25 | 33 | 40 | 57 | 0 |
| adapter retrained on the kept, 1.5B | 29 | 49 | 61 | 82 | 0 |
| old adapter fine-tuned on the kept, 1.5B | - | - | 68 | 82 | **27 / 56** (k = 10 / 50) |

- H112 (at least 15 points over letters at k = 5 and 10): 0.5B +16 and +22, holds; 1.5B +4 and +13, fails. H113: 1.5B is 9 and 8 points below the retrained adapter at k = 10 and 50, within the 10 allowed. The 0.5B recipe equals the retrained 1.5B adapter up to k = 10 and is 5 points below at 50.
- H114: exact methods 0 (they hold no row with that folder); fine-tuning still files 56% of the headlines of deleted categories in the old folder at k = 50, 27% at k = 10 (30 had been predicted for both).
- The smaller model is the better feature map here, as in Finding 90 (task A). Nothing was tuned for this data; the choice of kernel costs up to 3 points against meaning alone at small k.
- Price of exact deletion without training on this real task: 5 to 9 points of accuracy. **Corrected by Finding 96: that was the price of Qwen features; with a small embedding model there is none.**

## Finding 96 — CORRECTION: on real text a small sentence-embedding model beats Qwen in the same recipe, and then exact deletion costs no accuracy (`lm/memory_meaning/r42.py`, `cu-lml-r42-0`, 5 paired replicates, 198 rows, 0 errors; H115 half)
Frozen recipe, only the meaning features exchanged. Qwen 0.5B reproduces F95 exactly (33.1 / 48.4 / 61.4 / 76.7).

| features (weights) | headlines, k = 2 / 5 / 10 / 50 | new words, 0 / 1 / 2 / 5 / 10 / 15 left (word given) |
|---|---|---|
| Qwen 0.5B (494 M) | 33 / 48 / 61 / 77 | 0 / **27 / 66 / 94** / 96 / 99 |
| MiniLM-L6 (23 M) | 48 / 68 / 73 / 83 | 0 / 7 / 30 / 71 / 96 / 98 |
| BGE-small (33 M) | **49 / 71 / 78 / 84** | 0 / 10 / 34 / 73 / 90 / 98 |
| adapter retrained on the kept, Qwen 1.5B (F95, F94) | 29 / 49 / 61 / 82 | 0 / 46 / 61 / 84 / 97 / 98 |
| letters only | 25 / 33 / 40 / 57 | 0 / 2 / 2 / 15 / 27 / 63 |

- H115: headlines yes (BGE +22 at k = 5 and +16 at k = 10, 5 had been predicted), words no (Qwen +21 to +23 at 5 words left, equal from 10 on).
- "The language model earns its place" (F89) holds for sorting single words with few examples, not for real sentences. There the right statement is: public knowledge about meaning is needed, and a model 15 times smaller supplies it better.
- The "price of exact deletion of 5 to 9 points" in F95 was the price of Qwen features. With BGE the exactly deletable memory is 22 / 16 / 2 points above the retrained adapter at k = 5 / 10 / 50.
- Cautions: the adapter was not tuned (one learning rate, 300 steps, 3 replicates); the embedding models saw large public text collections in training, which may include this news data; Qwen read each word inside a sentence, the embedding models read the word alone. At k = 2 choosing the kernel costs about 8 points against meaning alone.

## Finding 97 — against a tuned adapter the claim of F96 stands with few examples and becomes a tie at 50 (`lm/memory_meaning/r43.py`, `cu-lml-r43-0..1`, Qwen 1.5B, 8 settings, 5 replicates, 120 rows, 0 errors; H116 mostly holds)
Same headlines and draws. Best of 4 learning rates x 2 lengths, chosen per k on the test headlines (favours the adapter):

| headlines per category | 5 | 10 | 50 |
|---|---|---|---|
| retrained adapter, setting of F95 (now 5 replicates) | 51 | 61 | 83 |
| retrained adapter, best setting | 52 | **70** | **85** |
| exactly deletable memory, BGE-small (F96) | **71** | **78** | 84 |
| the same with Qwen 0.5B / 1.5B features (F95) | 48 / 37 | 61 / 52 | 77 / 75 |

- H116: the gain from tuning is at least 5 at k = 10 (+10) but not at 5 (+1); the adapter stays below BGE at 5 and 10 (by 19 and 8 points) and draws level at 50 (85 against 84). So "exact deletion costs no accuracy" stands for this task, "better than retraining" only with few examples.
- **Correction to F95:** against the tuned adapter the recipe with Qwen 1.5B features is 18 and 10 points behind at k = 10 and 50, so H113 (within 10) does not hold, and the 0.5B recipe does not equal retraining at k = 10 (61 against 70).
- The best learning rate at k = 5 and 10 was the smallest one tried (5e-5); a still smaller one might add a little. **Checked (`lm/memory_meaning/r45.py`, `cu-lml-r45-0..1`, 5 replicates, 40 rows, 0 errors; H118 holds):** learning rate 2.5e-5 gives 50 / 70 at k = 5 / 10 (300 or 900 steps), 1e-5 gives 40 / 60; nothing above the 52 / 70 found before. The memory with BGE stays 19 and 8 points ahead. The adapter for the word lists of F94 was not tuned either.

## Finding 98 — tuned adapter for the word exam: the recipe without hints is 12 points behind at 5 words, not within 10 (`lm/memory_meaning/r44.py`, `cu-lml-r44-0`, Qwen 1.5B, 8 settings, 5 replicates, 40 rows, 0 errors; H117 fails)
Exam material of F94. Box of never-mentioned words, 0 / 1 / 2 / 5 / 10 / 15 words left:

| | 0 | 1 | 2 | 5 | 10 | 15 |
|---|---|---|---|---|---|---|
| retrained adapter, setting of F94 | 0 | 46 | 61 | 84 | 97 | 98 |
| retrained adapter, best of 8 settings (2e-4, 300 steps; chosen on the test words) | 0 | 32 | 62 | **92** | **99** | 98 |
| recipe, 3B, no hints (F94) | 0 | 10 | 54 | 80 | 90 | 95 |
| recipe, 3B / 1.5B, told which word is meant (F94) | 0 / 0 | 11 / 18 | 69 / 74 | 86 / 90 | 95 / 94 | 98 / 100 |

- H117 fails: tuning adds 8 points at 5 words. **Correction to F94:** the 3B recipe without hints is 12 points behind the tuned adapter at 5 words (H111 fails there too), 9 at 10 and 3 at 15. Told the word, the gap is 2 to 6 points from 5 words on.
- Settings differ a lot at 1 and 2 words (20 to 51 at one word), so single cells there are noisy; the best-by-mean setting is not the best at one word.
- Summary of the two fair comparisons (F97, F98): on real headlines the exactly deletable memory with a small embedding model wins with few examples and ties at 50; on single words a retrained adapter is better by 3 to 12 points, more when very few examples are left.

## Finding 99 — second real data set (Banking77 customer messages): same picture, smaller margins (`lm/memory_meaning/r46.py`, `cu-lml-r46-0`, `cu-lml-r46b-0`, 5 replicates, 0 errors in the final runs; H119 partly, H120 holds)
Ten intents drawn per replicate, two deleted completely, k messages per other intent; unseen messages filed correctly, % (surviving intents):

| k | 2 | 5 | 10 | 50 | deleted intents |
|---|---|---|---|---|---|
| recipe with BGE-small | 93 | **95** | **97** | **98** | 0 |
| recipe with MiniLM | 90 | 95 | 96 | 98 | 0 |
| recipe with Qwen 0.5B | 75 | 87 | 92 | 97 | 0 |
| letters only | 75 | 87 | 90 | 94 | 0 |
| adapter retrained on Qwen 1.5B, best of 3 settings in hindsight | - | 85 | 93 | 97 | 0 |

- H119: at k = 5 the memory with BGE is 10 points above the best adapter (holds), at k = 10 only 4 (5 were required: fails), at k = 50 1 point (within 5: holds). Direction as on headlines (F97): better with few examples, equal with many.
- The task is easy: letters alone reach 87-94 and match the retrained adapter at k = 5 (87 against 85).
- First adapter run crashed (out of memory on long messages); the rerun processes each batch of 32 in pieces of 8 with summed gradients, the same update.

## Finding 100 — what the certified IMDB head has learned: about as much as a word counter; it fails negation (`lm/head/convex_head_word_probes.py`, `cu-lml-r47-0`, Qwen 0.5B, split of F54, 3 replicates, 0 errors; H121 holds, H122 fails)
Accuracy, %; probes are 32 short hand-made sentences per kind, half positive:

| | 10 000 test reviews | plain ("This movie was good.") | negated ("... was not good.") | contrast ("I expected boring, but it was wonderful.") | reported ("People say great; I found it dull.") |
|---|---|---|---|---|---|
| head on frozen Qwen (mean of last layer) | 89.9 | 95 | **51** | **50** | 70 |
| TF-IDF of single words + logistic regression | 89.0 | 97 | 17 | 50 | 50 |
| TF-IDF of words and word pairs | **90.7** | 92 | 27 | 66 | 41 |

- H121 holds: a single-word counter is within 1 point on real reviews, and the word-pair counter is better than the Qwen head. The two agree on 88-90% of the reviews; where one errs the other is right only about half the time.
- H122 fails: the Qwen head is at chance on negation and contrast. It is not fooled the way the word counter is (17%: it follows the adjective), but it does not get them right either.
- So the 90-92% of F54/F65 is mostly word-level sentiment. The unlearning result there is unchanged; what it certifies is a simple rule. Cautions: the probes are single short sentences, the head was trained on long reviews averaged over up to 256 tokens (a shift in length); 32 probes per kind; only 0.5B and the last layer were tested.

## Finding 101 — averaging the tokens does lose the pattern; the last token keeps it but is worse on real reviews (`lm/head/r48.py`, `cu-lml-r48-0`, Qwen 0.5B and 1.5B, 3 replicates, 36 rows, 0 errors; H123 half, H124 holds)
Same IMDB head as F54/F100; features from the mean over tokens or from the last token, at three depths. Probes also placed at the end of a neutral paragraph. Accuracy, %:

| features | size, layer | real reviews | short probes: negated / contrast | in a paragraph: negated / contrast |
|---|---|---|---|---|
| mean | 0.5B, 12 / 18 / 24 | 91.3 / 90.9 / 89.9 | 74 / 94, 58 / 91, 51 / 50 | 50 / 50, 50 / 68, 50 / 83 |
| last token | 0.5B, 12 / 18 / 24 | 82.8 / 84.7 / 84.4 | **93 / 98**, 74 / 93, 51 / 79 | **100 / 98**, 90 / 100, 91 / 100 |
| mean | 1.5B, 14 / 21 / 28 | 92.2 / 92.8 / 92.0 | 75 / 100, 45 / 96, 49 / 80 | 50 / 62, 50 / 50, 50 / 50 |
| last token | 1.5B, 14 / 21 / 28 | 85.7 / 88.0 / 87.1 | 73 / 100, 67 / 100, 53 / 100 | 95 / 100, 69 / 100, 83 / 100 |

- The pattern is in the last token: negation and contrast at the end of a paragraph are read at 90-100% (0.5B). With the mean, a sentence inside a neutral paragraph is not seen at all: the head says "positive" for every probe (50%).
- H123: the last token passes 80 on both kinds (holds), but the mean is not below 65 everywhere (74-75 on short negations at the middle layer), and the last token costs 5 to 8 points on real reviews instead of at most 2 (fails). H124 holds.
- F100 stands for the head that was certified (mean, last layer): at chance on negation. It was not an artefact of short probes; the paragraph makes the mean worse. A middle layer is better than the last one for both kinds of feature.
- Open: reviews are cut after 256 tokens, so the "last token" of a long review sits in the middle of the text; cutting from the left may remove the 5 to 8 points (round 49).

## Finding 102 — the last token of the whole review is as accurate as the mean and keeps the pattern; putting both side by side helps accuracy, not the pattern (`lm/head/r49.py`, `cu-lml-r49-0`, Qwen 0.5B and 1.5B, 3 replicates, 48 rows, 0 errors; H125 mostly holds, H126 mostly fails)
IMDB head as in F54/F100/F101. Long reviews cut from the left, so that the last token is the true end of the review. Accuracy, %; probes at the end of a neutral paragraph:

| features | size, layer | real reviews | negated | contrast | reported |
|---|---|---|---|---|---|
| mean (as certified in F65) | 0.5B 12 / 24 | 91.3 / 89.9 | 50 / 50 | 50 / 83 | 50 / 50 |
| last token, cut from the left | 0.5B 12 / 24 | 88.6 / **90.6** | 100 / **92** | 98 / **100** | 100 / **100** |
| mean + last token | 0.5B 12 / 24 | 92.7 / 92.7 | 57 / 94 | 78 / 100 | 50 / 70 |
| mean | 1.5B 14 / 28 | 92.2 / 92.0 | 50 / 50 | 62 / 50 | 50 / 50 |
| last token, cut from the left | 1.5B 14 / 28 | 90.5 / **92.9** | 98 / **86** | 100 / **100** | 99 / **100** |
| mean + last token | 1.5B 14 / 28 | 93.7 / 94.3 | 72 / 69 | 100 / 100 | 76 / 74 |

- H125: with the cut on the left the last token is within 2 points of the mean in 3 of 4 cells and better at the last layer (90.6 against 89.9; 92.9 against 92.0). The 5 to 8 points lost in F101 came from cutting long reviews on the right.
- H126: side by side gives the best accuracy on reviews (92.7 and 94.3) but keeps negation above 85 in one of four cells only; the mean part pulls the head back to word counting.
- Short isolated negations stay at chance for last-layer features (the head says "negative" whenever "not" occurs); the middle layer of 0.5B reads them (97).
- For the certified head of F65 this means: taking the last token of the full review instead of the mean costs nothing on real reviews and reads negation and contrast in context. The certificate is unaffected by the choice of features. Branch closed.

## Bottom line
1. The flagship GradClip certificate as implemented is ε≈7, not ε=1 (code bug; σ must be ×5.7). Theorem A.9 itself is correct, and Model Clipping's
   certificate is not affected.
2. Empirically U leaks very little (audit lower bound ε ≈ 0.4–0.6 at the paper's noise, Finding 9) — because U is a re-initialisation (SNR ≤ 1e-2, val acc at chance, cos ≈ 0).
3. Hence the reported compute savings are not "unlearning efficiency". The same curves come from an untrained start
   (Finding 4), from the retain-only model, and from a plain Gaussian init with no model at all (Finding 17). At the same learning rate and
   default init GradClip does beat retraining on CIFAR-10: by 0.015–0.034 at LR 0.06 (except B=34), 0.010–0.031 at 0.2, and at 0.4 by 0.013–0.024 for B ≤ 10
   and nothing for B ≥ 25 (25/30 seed×budget pairs). The untrained control has the same advantage, so it is an initialisation effect and not unlearning.
   Rescaling the retrain init (a scale found from GradClip's own noise norm, Finding 21) removes it: 15/15 wins for retraining at LR 0.06 on fresh seeds, a tie
   (8/15) at LR 0.4; on MNIST a tie (Finding 22). GradClip's own hyper-parameters were not re-tuned at the higher learning rates.
   **Under the authors' released protocol** (LR 0.1, one 50-epoch run; Finding 42) GradClip needs 9–15% fewer epochs than default retraining, an untrained start needs the same number,
   and a 3× init is as fast or faster.
4. It cannot be fixed by tuning: an assumption-free certificate is local DP on the whole model (≤ ~1 nat survives, Finding 2b);
   the C0 clip alone drives multi-layer nets to chance (Finding 8; a reversible rescaling, Finding 37); and even an oracle stability bound needs ε≈10 and |Df| ≲ 0.1%
   before any of the model survives isotropic noise (Finding 7).
5. Stability-based certificates for non-convex nets (Findings 13–16, 18): they must use the training algorithm's real
   sensitivity, not the worst case over all models. The paper's recipe is the wrong regime — about 1 run in 30 jumps to a
   different solution when one sample is removed (Finding 15), noise must grow with √d, and at 224k parameters GPU
   nondeterminism alone moves the weights as much as a deletion (Finding 16). Even for logistic regression a proven SGD
   stability bound certifies only ≲10 deletions at ε=1, is 10–1000× loose, and must scale linearly in k because aligned
   (one-class) forget sets really do move the model linearly (Finding 18).
6. Convex / last-layer case is solved by older methods (Findings 19–20): objective perturbation + Newton steps certifies
   hundreds of deletions at ε≈1 with one step, and the paper's 10% forget set at ε≤0.2 with two steps, at no accuracy cost
   (CIFAR-10 on frozen ResNet features 0.843); with strong regularisation four steps remove a whole class at ε<1.
   Finding 23: even in the best case for the paper's mechanism (strongly convex, so noisy fine-tuning keeps the model), the
   certified number of noisy steps exceeds the steps plain retraining needs once k ≳ 50; the warm start is worth ≤ ~ln(n/2k) contraction times.
   Finding 24: replacing the worst-case sensitivity by the provable gradient bound ‖∇F_R(w_D)‖/λ (1.4–2.4× the true Δ) makes
   noisy fine-tuning beat retraining for small deletions at large (accuracy-free) noise — the one regime where it pays off.
   Finding 25: this survives fixing K in advance (Df-independent reference, retrain on cap violation): 2–50× cheaper for a
   single deletion, ~1× by 0.1–1% random deletions, and 1.04–2.4× more expensive at the paper's 10% forget sets.
   Findings 26–27: all of this is proved (`PROOFS.md`) and checked numerically; the bound is tight on real data (≤ ~20% slack),
   and minibatching makes certificate and retraining cheaper by the same factor n/b, leaving the comparison unchanged.
   Finding 29: adversarially aligned forget sets get no cancellation and push the cost back to 0.4–0.8 of the worst case.
   Finding 30: a new curvature-aware bound (Theorem 8) is within ~25% of the true shift and extends the winning regime for
   random deletions somewhat at weak regularisation, but once the cost of computing the bound (conjugate-gradient passes) is
   counted the break-even stays between 0.1% and 1%, and no setting beats retraining at the paper's 10% forget set.
   Finding 31: with objective perturbation the certificate only constrains the final gradient, so the removal step can use
   L-BFGS / Newton: a random 10% forget set is certified at ε=1 in 7–15 passes with no accuracy loss — 10–55× cheaper than the
   paper-style noisy fine-tune and 2.4–3.3× cheaper than the best retraining (Finding 34: the published certificate misses
   a Jacobian term and understates ε by up to √2; the corrected rule — fixed regulariser, threshold/√2 — costs 20 / 11 Newton
   passes for 10% on MNIST instead of 15 / 7, still 1.5–2.4× below the best retraining) (which itself needs only 17–50 passes, not hundreds).
   Finding 33: the paper's own network is not a contraction around its trained solution (gap between the model and its
   retrained twin stays at 0.55–2.1× under GD, grows on a wider net), so none of the convex-case certificates transfers.
7. Baselines any certified-unlearning paper should beat: retraining at a tuned learning rate and init scale (Findings 5, 12,
   21, 22), and a linear head on public pretrained features with Newton removal (Findings 14, 19, 20).
8. Positive reading of the paper itself: noisy post-processing *is* a valid, assumption-free way to certify unlearning — at
   the cost of discarding the model.
9. Checking that something was forgotten (Findings 37–39): chance accuracy proves nothing — a clipped model with 1000× less noise than the paper's looks
   erased and comes back by one multiplication. At the paper's noise three attacks on the weights found nothing. The right reference is a model
   that never saw the data, compared on confidence as well as accuracy: once a network has learned a rule it answers deleted items correctly either way.
   Plain fine-tuning on the remaining data leaves 40–60% of the detectable trace after 49 epochs on the ResNet-feature heads (shadow-model attack).
10. **Corrections after adversarial review (2026-12-20, `DEBATE.md`, Finding 41).** (i) The any-optimiser certificate of Findings 31/34/36 is not valid in general; Theorem 10 (fresh output
   noise) replaces it. (ii) Against retraining judged by accuracy, certified removal of 10% saves only about 1–1.5× (MNIST, digits); clear savings are for small requests. (iii) All
   these results are for linear heads on fixed features. Points 6 and 10 must be read with this.
11. Cost against the privacy target (Finding 36): 100× tighter ε costs second-order removal about 2× more passes, and noisy fine-tuning about 1000 more steps
   (MNIST, λ=1e-3). With more data the paper-style certificate improves only logarithmically (Finding 35).

## Caveats
- PyTorch re-implementation, not the authors' JAX code (inits matched to flax; data aug, splits, schedules per App. B/C).
- Hardware fell back to 2×T4 (RTX grant expired); irrelevant for these model sizes. Some runs re-executed after OOM fixes;
  base models retrained per kernel with the same seeds (cudnn nondeterminism → tiny base differences across kernels).
- Round-3 'oracle' numbers use the measured distance between two coupled runs; that is a best case, not a proven bound, and
  3 seeds cannot bound the tail (the basin jump was seen in 1 of 3 MNIST seeds, 1 of 30 in Finding 15). CIFAR single-sample distances are within
  ~2× of GPU nondeterminism.
- 'Oracle' rows before Finding 18 calibrate noise with the classic Gaussian formula, which is only valid for ε≤1; at ε=10 the
  analytic Gaussian mechanism needs about 8% more noise, so those ε=10 rows are slightly optimistic.
- Stabilising recipes (weight decay, LR, epochs) were a small grid, not a search; wide-net LR-0.2 certified rows have 4 seeds.
- We used the paper's per-budget hyperparameters rather than re-running their grid search; their curves are best-of-grid,
  ours are the selected configs on fresh seeds (fresh training seeds, but the learning rates and init scales were chosen by test accuracy on seeds 0–2 and the test set is the same).
