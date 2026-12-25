# Can a neural network provably forget? A check of "Certified Unlearning for Neural Networks"

Koloskova et al., ICML 2025 (arXiv 2506.06985). Synthesis of 42 findings, 20 December 2026. Details: `FINDINGS.md`, `PROOFS.md`, `DEBATE.md`.

## In one paragraph

The paper adds noise to a trained network so that it provably forgets some training data, then trains again on the rest, and reports that this is cheaper than
retraining from scratch. We re-implemented it. The method does forget, but it does so by erasing the whole model, and the released code gives a much weaker guarantee than
stated (ε ≈ 7, not 1). It does train faster than standard retraining (9–15% fewer epochs), but a network that was never trained gets the same gain, so the gain comes from a better random
start and not from the old model. With the noise corrected to a true ε = 1 it is slower than standard retraining on CIFAR-10. We also tested cheaper alternatives. In the methods and settings
we tested (small image classifiers), no method that kept the old model both passed a strong attack or had a proof *and* cost less than half of well-tuned retraining, except for deletions of about
0.1% or less on one-layer models.

## Background

- **Goal.** After deleting data, the model should be almost indistinguishable from one that never saw the data. ε measures "almost": any outcome is at most e^ε times more likely under one than
  the other (2.7 times for ε = 1, about 1,100 times for ε = 7), up to a small failure probability δ = 0.00001.
- **The paper's recipe.** Shrink the weights to a fixed size, add noise for a few steps, then train normally on the remaining data.

## Main results

**1. The released guarantee is ε ≈ 7, not ε = 1.** The code leaves out one factor when converting between two privacy measures (`trainer.py`, lines 856–863). A true ε = 1 needs about 5.7 times more
noise per step. The paper's theorem is correct; the code and the tables for its main method (GradClip) are affected; its second method (Model Clipping) is not. *Confirmed by an independent
recalculation; not yet confirmed by the authors.*

Derivation: their Theorem A.9 gives a Rényi divergence of at most α·ρ for every order α, with ρ = 1 in all GradClip settings. Converting to (ε, δ) needs the minimum over α of
α·ρ + [correction falling in α]. The code minimises ρ + [correction], so it picks the largest α and reports 1.004; the correct minimum is 7.08.

Effect of the correction on CIFAR-10 (same hyper-parameters, noise raised to a true ε = 1; test accuracy after a separate run of each length at learning rate 0.06):

| epochs | 1 | 4 | 10 | 25 | 49 |
|---|---|---|---|---|---|
| released noise (ε ≈ 7), 6 seeds | 0.302 | 0.389 | 0.431 | 0.497 | 0.538 |
| **true ε = 1**, 3 seeds | 0.247 | 0.280 | 0.375 | 0.431 | 0.475 |
| standard retraining, 6 seeds | 0.287 | 0.356 | 0.404 | 0.471 | 0.524 |

So on CIFAR-10 the advantage over retraining is gone once the guarantee is the stated one. (On other datasets the effect is mixed, because the larger noise is sometimes a better starting
scale; the method's other settings were not re-tuned.)

**2. The complete method (shrink + noise) erases the model, and this cannot be tuned away.** After unlearning, accuracy is at chance and the weights are unrelated to the original.
*Theorem.* Suppose the guarantee holds for **every pair of starting models** of size at most C₀ (a worst case over training algorithms; nothing is assumed about the data), in the ρ form used by the
paper. Then, whatever the distribution of the trained model, the mutual information between it and the unlearned model is at most ρ, and any score in [0, 1] measured afterwards differs by at most
√(ρ/2) from the score obtained with any other starting model. At ε = 1 (ρ = 0.03): 0.03 nats and 0.12. The bound is tight up to a factor of 4.
*Novelty is limited.* The proof is short, and Dolgova & Stich (arXiv 2601.05134, 2026) already note that such a certificate "enforces indistinguishability across all possible initializations,
even completely random ones". What we add is the information bound and the experiments with untrained starts. Thudi et al. (USENIX Security 2022) make a different point: that
unlearning can only be defined and audited at the level of the algorithm.

**3. The speed-up is real, but it is not unlearning.** CIFAR-10, the authors' own protocol and released noise (ε ≈ 7), epochs to reach a validation accuracy (mean of 6 seeds;
the fully trained network reaches about 61%). Wall-clock time follows epochs: a 50-epoch run took 163 s on average for the paper's method including its noisy steps and 178 s for retraining,
with several jobs sharing a GPU, so that difference means little.

| start | 40% | 45% | 50% | 55% |
|---|---|---|---|---|
| standard retraining | 11.2 | 16.2 | 22.8 | 37.0 |
| the paper's method | 9.7 | 13.8 | 20.7 | 33.7 |
| the paper's method on a never-trained network | 9.2 | 12.7 | 21.3 | 32.3 |
| retraining with 3× larger initial weights | 6.0 | 10.8 | 17.7 | 29.7 |
| plain random start at the method's scale (3 seeds) | 10.0 | 15.3 | 21.0 | 35.7 |
| the paper's method at a true ε = 1 (3 seeds) | 16.3 | 2 of 3 runs | 2 of 3 runs | never |

A direct test is a plain random Gaussian start with the method's noise scale and nothing else. In separate runs of each length at learning rate 0.06 it matches the paper's method (0.309 / 0.382 /
0.421 / 0.496 against 0.302 / 0.389 / 0.431 / 0.497 at 1 / 4 / 10 / 25 epochs). Under the authors' protocol: see the table.

**4. A broken-looking model has not necessarily forgotten.** *This concerns the shrinking step on its own, not the paper's complete method, so it does not conflict with result 2.* Shrinking alone drops accuracy to 10%, yet multiplying the weights by one number brings back 90%, including the class that
was to be forgotten. At the paper's noise level three attacks recovered nothing.

**5. Common shortcuts leave traces.** Membership attack with 32 shadow models (offline LiRA, not a simple loss threshold); the figure is the AUC, 50% =
cannot tell deleted images from unseen ones. Mean of 5 seeds; the standard deviation between seeds is at most 1.1 points, and every shortcut is above the never-saw model in every seed:

| | CIFAR-10 features | CIFAR-100 features |
|---|---|---|
| before unlearning | 56.2% | 62.2% |
| 49 more epochs on the remaining data | 53.9% | 54.7% |
| last layer retrained perfectly, rest kept | 57.4% | 60.8% |
| never saw the data | 50.2% | 49.8% |

**6. For simple (one-layer) models, provable forgetting that keeps the model is possible.** Train quickly on the remaining data until close to the optimum, then add a little fresh noise
(Theorem 10, complete proof; the idea is known from earlier work). Accuracy loss is at most 0.1 points on MNIST and CIFAR-10 features.
But it saves little. Passes over the data on MNIST, at two regularisation strengths, against retraining until accurate:

| deleted | proved method | retraining |
|---|---|---|
| 10 images (0.02%) | 11 / 5 | 16 / 9 (measured at 54 images) |
| 54 images (0.1%) | 13 / 5 | 16 / 9 |
| 1% | 15 / 7 | 16 / 9 |
| 10% (the paper's setting) | 17 / 7 | 16 / 10 |

**On MNIST, break-even is at about 1%–10%.** Below 0.1% the proved method is 1.2–1.9 times cheaper, at 1% 1.1–1.3 times, at 10% 0.9–1.4 times. From 1% up, retraining is the better choice: it costs
about the same and forgets perfectly. On CIFAR-10 features the saving is a little larger: 1.6–1.8 times at 0.1%, 1.4–1.5 at 1%, 1.2–1.3 at 10%. On CIFAR-100 features it is 1.6, 1.6 and 1.1 times with weak
regularisation; with stronger regularisation there is no saving, and 10% costs more than retraining (8 against 5).

**7. A right answer is not proof of remembering, nor of forgetting.** A small network (39,000 weights) learned a + b mod 59 from half of all pairs; 10% of its training pairs then had to be
forgotten (3 seeds, no guarantee applies). Early in training it has only memorised; later it has learned the rule:

| accuracy on the forgotten pairs | memorised stage | rule stage |
|---|---|---|
| before unlearning | 100% | 100% |
| **retrained without them (the target)** | **0%** | **100%** |
| 200 more steps on the remaining pairs | 48% | 100% |
| pushed to answer them wrongly | 12% | 57% (and unseen pairs fall from 100% to 86%) |

At the rule stage accuracy no longer shows whether the pairs were used, but confidence does: deleted pairs can be told from unseen ones 93% of the time (50% = chance). Training on the remaining
pairs for 1,000 more steps, about 40% of retraining, brings that to 54%; without weight decay only to 70%. Subtraction, multiplication and XOR show the same pattern
(94%, 92%, 83% before; 55%, 53%, 52% after 1,000 steps), but for XOR 1,000 steps is as long as retraining. **Amount of data matters, network size mostly does not** (a + b mod 127, 5 sizes from 125 thousand to 2 million weights × 4 amounts of data × 4 seeds,
design written beforehand). When every network trains for the same 10,000 steps, doubling the size changes nothing measurable (AUC +0.1 points, interval −0.2 to +0.2) while doubling the data lowers the AUC by 11.6 points
(11.0 to 11.9). When each network is stopped soon after it has learned the rule, larger ones do show a stronger trace, because they learn it, and are stopped, earlier. Pictures: `figures/arith_grid_add.png`, `figures/arith_grid_ops.png`.

**8. Forgetting a class: the target is not always "never predicts it", and reaching it is not enough.** CIFAR-10, ResNet-18 from 0.18 to 11.2 million weights, classes of 500, 1500 or 4500 images, 50, 90
or 100% deleted, 5 classes, design written beforehand. Recall of the class after retraining without the deleted images (11.2 M):

| images of the class left | 0 | 50 | 150 | 250 | 450 | 750 | 2250 |
|---|---|---|---|---|---|---|---|
| recall after retraining (the target) | 0% | 23% | 49% | 61% | 70% | 75% | 87% |

So the number of images left sets the target, not the deleted share: deleting 90% means 23% for a 500-image class and 70% for a 4500-image class. Two points of comparison (11.2 M, 4500 images), in points from the target:

| method | 90% deleted: recall | 100% deleted: recall | 100% deleted: recall after refitting the last layer on 50 images per class |
|---|---|---|---|
| retrained a second time | 0 | 0 | +1 |
| fine-tuning, high / low rate | +9 / +15 | 0 / +61 | +18 / +20 |
| wrong labels on the deleted images | −64 | 0 | +23 |
| output for the class forbidden | −70 | 0 | +21 |
| clip + noise at a correct ε = 1, then 4 epochs | −32 | 0 | −8 |
| untrained network, the same 4 epochs | −27 | 0 | −9 |

The last column must be read against retraining, whose features already reach 69% without having seen the class. That outputs can hide retained features is known from earlier work; the joint grid is what we add. The last two rows
repeat result 3 on networks up to 11.2 M weights: the certified method gains nothing from the old model (accuracy on the other classes is 0.6 points lower on average, in all 5 replicates). A 45-million-weight network gives the same picture (2 classes). Figures: `figures/class_target.png`, `figures/class_methods.png`.

**Data and size on images** (4 sizes × 4 amounts of data × 5 replicates, every network trained for the same number of steps): doubling the training data lowers the membership AUC by 5.7 points (5.3 to 6.1), doubling the weights
raises it by 0.65 (0.57 to 0.72). The size effect remains where every network fits its data completely, so on images size matters a little by itself; in the arithmetic task it did not.

**9. Language models: the right target differs by fact, even for one person.** Qwen2.5 with 0.5, 1.5 and 3 billion weights learned 200 invented people: five facts chosen at random (nobody could infer them) and a guild
that follows from the family name. After 40 people are deleted, a model retrained without them guesses the random facts (about 10% to 15%) and still gets every guild right. Mean of 5 runs:

| method | random facts: answers right | random facts: true value ranked first | guild: answers right |
|---|---|---|---|
| retrained without them (target) | 14–15% | 10–11% | 100% |
| more training on the other people | 96–100% | 98–100% | 100% |
| pushed away from the deleted people's answers | 14–30% | 32–48% | 36–71% |
| trained to say "I do not know" | 0% (refuses) | 44–52% | 0% (refuses) |

"I do not know" is wrong both ways: it refuses the guild, which the target answers, while the true random facts stay ranked first about four times as often as by chance. It also starts refusing questions about people it was never
told about (30 to 71 percentage points more often than the target). Further training on other data removes nothing. The general point, that a model answering "I do not know" can still hold the facts, is known (TOFU and later work).

## What we can and cannot claim

| Claim | Kind of evidence | Confidence |
|---|---|---|
| 1. The released GradClip code gives ε ≈ 7 | calculation, repeated separately | High; not confirmed by the authors |
| 1b. At a true ε = 1 it loses to retraining on CIFAR-10 | experiment, 3 seeds, other settings not re-tuned | Medium |
| 2. Such a guarantee must erase the model | theorem (written and reviewed by AI) | High for the statement above; novelty limited |
| 3. The old model adds nothing to the speed-up | experiment with untrained controls, two protocols, 3–6 seeds | High for these networks |
| 3b. 3× larger initial weights match the method | experiment; factor found on the same dataset | Medium, CIFAR-10 only |
| 4. Shrinking alone hides the model | exact argument + experiment, 3 networks | High |
| 5. Shortcuts leave traces | one type of attack, 5 seeds, small networks | Medium to high for these networks |
| 6. Forgetting with the model kept, small saving | theorem + experiment, 3 seeds | High, one-layer models only |
| 7. Accuracy misses traces that confidence shows | experiment, 3 seeds, four small arithmetic tasks | Medium |
| 8. The target recall depends on the images left | experiment, 5 classes, 4 widths, design written first | High for CIFAR-10 |
| 8b. Recall 0 can hide retained knowledge | experiment, same grid; known from earlier work | High |
| More data weakens the trace | two tasks, two grids | High for these tasks |
| 9. Target differs by fact; "I do not know" fails both ways | experiment, 3 model sizes, 5 runs, synthetic people | Medium to high for this setting |
| Real language models and real facts | not tested | None |

**Scope.** Data: MNIST, CIFAR-10, CIFAR-100. Networks: the paper's two small networks (4,000 and 20,000 weights), a 224,000-weight CNN, ResNet-18 up to 45 million weights, Qwen2.5 language models of 0.5 to 3 billion weights (adapters), small heads (1–3 layers) on frozen ImageNet ResNet-18 features,
and linear classifiers; plus small networks for modular arithmetic and XOR. Seeds: 2–6, usually 3.

**Limits.** Small networks and small image datasets; mostly 3 seeds; a PyTorch re-implementation of the authors' JAX code; learning rates and initial scales were chosen using test accuracy.
The study, its proofs and its review were all done by AI. The review found a false theorem and several overstated claims, since corrected (`DEBATE.md`), but not every finding was
re-checked. An expert should read the proofs before anything is published.

## What this suggests

1. Experiments on unlearning should include an untrained starting point and a tuned retraining baseline.
2. Forgetting should be judged against a model that never saw the data, not by whether the model "looks broken".
3. The authors should be told about the conversion error.
4. The open problem is unchanged: certified forgetting for deep networks that keeps the model and costs clearly less than retraining.

