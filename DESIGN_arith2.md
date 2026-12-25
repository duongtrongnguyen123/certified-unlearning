# Harder arithmetic, and three formulas   (written 2026-12-22 after learnability pilots only, before any unlearning run)
**Worth running?** The arithmetic part of the report uses rules that reduce to addition. A reader can say the results are obvious there. Tasks here: composition of permutations of 5 objects (S5: 120 symbols, 14400 questions, not commutative,
not reducible to addition), a^2+ab+b^2 mod 59 (not a function of a sum of one-variable terms), (a+b)*c mod 17 (three operands) and "a/b if b is odd, else a-b" mod 59; only those that a pilot shows to be learnable are used. Control: a random 120 x 120 table.
**A. Same table as before.** Forget 10% of the taught questions: AUC and accuracy before, after further training of 10 / 25 / 50% of the retraining cost, and retrained. 5 seeds.
  A1 the pattern of a+b repeats (accuracy 100%, AUC high, then falling). A2 random table: the retrained model is at chance on forgotten questions, so the target is failure, and further training leaves accuracy above it.
**B. AUC and epsilon (Proposition 8).** For every fast method the measured AUC gives a lower bound on any epsilon it could claim: eps >= ln(AUC/(1-AUC)). B1 certified runs never exceed e^eps/(1+e^eps).
**C. What sets the speed of fading?** AdamW multiplies weights by (1 - lr*wd) per step. C1: the AUC during further training depends on lr, wd and steps t mainly through u = lr*wd*t, i.e. curves for lr in {1e-3, 3e-3} x wd in {0.3, 1, 3} fall on one
  curve in u. Test: spread between settings at equal u against spread at equal t. If C1 holds, "train until u is about X" is a usable rule. The alternative (gradient steps matter, not decay) predicts collapse in lr*t instead.
**D. How many remaining examples make a fact derivable?** S5: all questions with left operand g are deleted except k = 0, 1, 2, 5, 10, 20, 40. One example already determines g in principle (g = c b^-1), so an ideal learner needs k = 1.
  D1 the retrained network is at chance at k = 0 and needs clearly more than 1 example. D2 on the random table it stays at chance for every k. D3 after "wrong labels" the network is below this target at large k (over-forgetting), as for image classes.

## Fixed after the pilots, before the main runs
Learnable settings (28 configurations + a mirror check): S5 taught 50%; "a/b or a-b" taught 70% (plateau 97.7%, threshold 96%); (a+b)*c taught 70% (30000 steps). a^2+ab+b^2 is mostly NOT learned as a rule: accuracy on never-taught questions stops at the
taught share (67-68% at 70%, 84-87% at 85%) because the network only discovers that swapping a and b leaves the answer unchanged (seed 0: 100% when (b,a) was taught, 0% when not); one seed did learn most of the rule (83-85% in both groups).
**E. Two questions, same model, opposite targets.** To isolate this, a random table that is symmetric (answer(a,b) = answer(b,a), otherwise no rule; 120 symbols; taught 70%) next to a^2+ab+b^2 (85%). Forgotten questions of two kinds: the mirror question stays
in training (kept), or both directions are deleted (gone).
  E1 (exact prediction) retrained model: about 100% on "kept", chance on "gone"; so overall accuracy on the forgotten set equals the share of kept mirrors. E2 further training leaves "kept" at 100% and "gone" above chance (memory) for a while.
  E3 wrong labels push both down: over-forgetting on "kept".
