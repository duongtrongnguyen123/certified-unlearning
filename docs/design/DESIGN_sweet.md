# Is there a setting where the certified method keeps something useful of the old model?   (written 2026-12-21, before any run)
**Worth running?** The report says no useful epsilon keeps the old model. So far this rests on the formula plus image runs at one noise level (and only the one-shot variant on ResNet). Here the old model holds a known rule that takes
thousands of steps to learn, so "how many steps until the rule is back" is a sensitive test of whether anything survived.
**Setting.** Two-operand tables mod 59 (a+b, a*b, a^2+b^2), half of each table for training, 10% of it to forget, same small network as before (about 39 k weights) and, for a+b, one with 2.4 M. 5 seeds.
**Procedures, all followed by training on the remaining questions (AdamW as before):**
- GC: the paper's Gradient Clipping, lambda = 0, T = 10 noisy steps, sigma*sqrt(T) = s (s = rms size of a fresh start, public), C1*gamma*T = C0. C0 is swept: the value certified for eps = 1; the released accounting (rho = 1, eps = 7.08);
  then values giving old-model-to-noise ratio R = C0/(s*sqrt(p)) = 0.03, 0.1, 0.3, 1, 3. The eps of each is reported.
- MC: Model Clipping, T = 10, sigma = s, C2 from the exact condition theta^T <= delta at eps = 1.
Each is run from the old model D and, with the same noise, from an untrained network U.
**Outcomes.** (1) steps until 99% of never-taught questions are right (cap 12000), D against U; (2) 500 steps later, membership AUC of the forgotten questions, minus that of a model retrained without them.
**Predictions.** S1: at eps = 1 and at eps = 7, D = U in steps (both GC and MC). S2: D becomes clearly faster only from R of about 0.3-1, where eps is in the thousands or more. S3: where D is faster, the AUC gap also reappears.
**Rule.** "Faster" = the 5 paired ratios steps(D)/steps(U) are all below 1 and their mean is below 0.9. Runs that hit the cap are counted at the cap and reported.
**Before sending (pilot, seed 99, only learnability looked at):** a^2+ab+b^2 was planned but the network does not learn it (3.7% on never-taught questions after 9000 steps); replaced by a^2+b^2 (99.9%). Threshold set to 99% for all.

## Extension, written 2026-12-21 before any result was seen: a third size (17.9 M weights, a+b, 5 seeds)
With total noise per weight fixed at s, R = C0/(s sqrt(p)) and rho = 8 C0^2/s^2 = 8 R^2 p, so the eps at a given R grows in proportion to the number of weights p.
S4: the R at which the old model starts to help is about the same at 39 k, 2.4 M and 17.9 M weights, hence the eps needed there grows about in proportion to p (about 60 and 450 times the value at 39 k).
