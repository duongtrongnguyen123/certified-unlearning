# Adversarial review, 2026-12-20

Three AI reviewers, working separately, were asked to break this study. Every point below was re-checked here unless marked (reviewer only).

| # | Our claim | Challenge | Outcome |
|---|---|---|---|
| 1 | Theorem 9: any optimiser + small final gradient is certified | Counterexample: round the hidden noise to a grid | **We were wrong.** Replaced by Theorem 10 (fresh output noise), with a complete proof |
| 2 | √2 factor / fixed regulariser repairs it | True δ is 7.1e-3 for a rank-1 dependence | **We were wrong.** Heuristic only |
| 3 | Removing 10% is 2.4–3.3× cheaper than the best retraining | Retraining was held to the certificate's threshold instead of accuracy | **We were wrong.** Measured on MNIST with the proved method: 0.9–1.4× for 10%, 1.3–1.8× for 54 samples |
| 4 | Retraining beats GradClip once tuned | At equal LR and default init GradClip wins 25/30 (LR 0.4), 14/15 (0.2), 35/39 (0.06) | **Overstated.** True only with a rescaled init; the untrained control has the same edge |
| 5 | Comparison uses the paper's protocol | Released configs use LR 0.1 and one 50-epoch run; we used 0.06 and one run per budget | **Fair criticism.** Rerun (Finding 42): GradClip saves 9–15% of the epochs over default retraining their way; a never-trained start saves the same; a 3× init matches or beats it |
| 6 | Noisy fine-tuning certificates hold as run | Noise scale was set from the trained model | **Gap.** Harmless for random deletions, not for whole classes; needs a public constant |
| 7 | Trained start hurts on MNIST at B=1 | One bad seed | **Withdrawn** |
| 8 | No selection on test data | LR and init were picked by test accuracy | **We were wrong.** Reworded |
| 9 | Finding 37: model comes back at ÷100 noise | Clear only from ÷300 | **Reworded** |
| 10 | Released GradClip guarantee is ε≈7, not 1 | Recomputed 7.08 (6.57 exact); all 139 table rows come from that formula (reviewer only) | **Stands.** Theorem A.9 and Model Clipping are fine |
| 11 | The unlearning step erases the model | Paper concedes near-zero accuracy but says some information survives | **Stands** |
| 12 | Theorems 1–4, 7, 8 | 300 random problems for Theorem 8, 0 violations (reviewer only) | **Stand**, given a public noise scale |

Smaller corrections from the data audit (reviewer only): Finding 17's four starts differ by up to 0.060 (MNIST, B=1), not 0.015; Finding 24's step counts are within 10–50% of the oracle only for
k ≥ 540 at small noise (354 vs 172 and 26 vs 6 at k=1); Finding 30 used 54, 104 and 84 distinct forget sets (not 108, 108, 114) and 341 evaluations (not "over 400"); the corrected rule of Finding 34
costs up to 5 extra passes. Findings 39 and 40 reuse the same target models for two seeds. Findings 1–16, 18–21, 23, 25–29, 32–33, 35 and 38 were mostly not re-audited.

All reviewers are AI models and may share blind spots with the author of the study. This does not replace review by a person in the field.
