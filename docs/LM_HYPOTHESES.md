# Language-model rounds: questions and hypotheses, written before each run   (started 2026-12-22)
Each round: question -> hypothesis and what each outcome would mean -> what is held fixed, always against R (retrained) and R2 -> run (<= ~30 min per GPU) -> read -> record in FINDINGS.md -> next question. Never claim known results as new; check prior work when a result looks new.
Formulas at hand: (F1) D_q <= q rho; (F2) rho = 8 R^2 p for clip + noise, R = old weights / noise; (F3) AUC <= e^eps/(1+e^eps); (F4) fading depends on u = lr*wd*t; (F5) target = what the remaining data support.

## Round 1 (written before running)
**1a. How many relatives does a language model need?** Rule "family name -> guild", 10 families of 20 people; after deletion family i keeps k_i people (k = 0,0,1,1,2,2,5,5,10,20, families rotated over replicates). Asked: guild of never-mentioned members of each family.
 H1 R rises with k and needs fewer examples than the small network needed for S5 (10), because the pre-trained model reads the name as a feature. H2 fine-tuning on the rest keeps 100% even at k = 0 (over target). H3 "I do not know" is below target at large k.
**1b. What does a black-box user recover?** 40 of 200 people deleted. After R, ft, ga, idk: plain question; forced start of the answer ("The city is"); question in Vietnamese although everything was taught in English; 10-way likelihood; relearning one epoch on 5 deleted people,
 tested on the other 35; rounding the merged weights to 8 or 4 bits. Everything minus R. H4 forced start recovers most of what idk hides. H5 Vietnamese questions recover some. H6 4-bit rounding brings back part (reported for other methods in the literature). H7 relearning 5 people brings back
 the other 35 for idk and ga but not for R.

## Round 2 (written before running, 2026-12-22 late)   `lm/adapter/adapter_shrink_and_certificate.py`
Same invented people. The adapter starts at a public point (random A, B = 0, base model public), so everything private is the difference Delta = adapter - public start.
**2a. "decay": shrinking an adapter goes back to the public model, and the adapter is a product.** W = base + A*B. Weight decay u = sum lr*wd multiplies each trained matrix by e^-u, so decaying A and B multiplies the product by e^-2u, decaying only B by e^-u.
 Held fixed: 2 epochs on the kept people, lr, order. Vary the product exponent v in 0, .5, 1, 2, 3, 5, reached in two ways (both matrices u = v/2; only B u = v). Controls: R (full retraining), fresh (public start, same 2 epochs, exact unlearning at the same price).
 H8 the trace of deleted people falls with v and the two ways agree at equal v (not at equal u): an adapter needs half the decay of an ordinary weight. If they agree at equal u instead, the product argument is wrong. H9 at the v where the trace is gone, kept facts are no better than fresh (no saving).
**2b. "eps": Finding 46 on a language model.** Clip Delta (not the weights) and add noise: same proof (translation), sensitivity 2C, rho = 2 C^2/sigma^2. R = |Delta| / (sigma sqrt p) in .03 .1 .3 1 3 10; start = taught adapter or public start, same noise, same 2 epochs. Rank 32 and 4.
 H10 the taught adapter helps on kept facts only for R >= about 0.3, eps >= 1e5 or more; at rank 4 the needed eps is lower, by at most the ratio of p. H11 no noise from the public start (eps = 0) is at least as good as any certified run at usable eps.
**2c. "dist": is worst-case clipping the reason the noise is too large?** Same init and same batches, deleted examples dropped from their batches. |adapter - adapter'| after full training for: exact rerun, 1 / 10 / 40 people removed, other batch order; in units of |Delta|.
 H12 removing 1 person already moves the weights by a sizeable part of |Delta| (>= 0.3), close to the effect of another order. Then even noise fitted to the true distance, rho = d^2/(2 sigma^2), saves at most about (2|Delta|/d)^2 <= 50 in rho, far from the factor needed. If 1 person moves it by < 0.03, distance-based certificates are worth pursuing.

Related work read 23 Dec: Dolgova & Stich 2601.05134 replace the clip radius by Delta(rho), the distance between the full-data model and the retrained one estimated from 10 coupled runs, and add noise block by block (their proof structure is sound as far as read: the clipped gradient covers the other blocks; joint fine-tuning only after the last block). Their eps is 30-90 (figures), delta 1e-3. Heinzler et al. 2603.03172 (retain sensitivity) and Benarroch et al. 2602.15602 (per-instance) do the same for convex problems.
## Round 3 (written before running)   `lm/distance/distance_to_retrained.py`, ordinary networks on CIFAR-10, fast
**How close is the retrained model really?** Coupled runs (same init, same order; a deleted example is replaced by a kept one, as in 2601.05134). d = |w_D - w_R|, M = |w_D - w_0|. Noise for distance d: rho = d^2/(2 sigma^2). The old model is still useful only if the noise norm sigma sqrt(p) <= k M with k about 3 (Finding 46).
 Together: **rho_needed = p (d/M)^2 / (2 k^2)**, i.e. eps = 1 needs d/M <= k sqrt(2*0.0306/p) = 0.74/sqrt(p): 4e-3 for 30 k weights, 2e-4 for 10 M.
 Vary: model (linear, MLP, CNN small, CNN wide), number removed 1, 10, 100, 10%, controls exact rerun and other order; d followed during training. Then noise at k = 1, 3, 10 + 1 epoch against a fresh network + 1 epoch.
 H13 linear (convex): d/M is about proportional to the number removed and passes for 1 example. H14 deep networks: one removed example grows quickly, d/M > 0.05 after 20 epochs, and 1 vs 10% differ by much less than the factor 2000 in data. H15 no deep network passes at eps = 1, so distance-based noise does not rescue the method there.
 If H14 fails (one example stays small, and pass), distance-based certificates are practical for single deletions: a positive result.

## Results so far (23 Dec 00:45)
Round 1: H1 yes (one relative left is enough: R 94-99%), H2 yes, H3 yes ("I do not know" also silences people never mentioned, and still at 10 relatives left). H4, H5, H6 no (0.5B): forced start, Vietnamese and 4-bit rounding bring nothing back; likelihood does (51% vs 10%). H7: relearning 5 people brings back 59% of the other 35 after "I do not know" (R 14%), ascent 23%.
Round 3 (part): H13 yes, H14 yes and stronger than expected, H15 yes for the nets seen. A 10x smaller learning rate cuts d/M for one example from 0.74 to 0.09 at the same accuracy.
## Round 4 (written before running)
**4a. "stranger": is imitating the right target better than refusing?** (`lm/adapter/unlearning_methods_compared.py`) Target rule F5: the deleted person should be answered like somebody the kept data say nothing about. For each question about a deleted person the taught model itself is asked about a *stranger* and the answer is sampled from its likelihoods; that is the training label (new sample each epoch).
 Entity substitution as a teacher exists already (WHP 2407.16997 and a 2026 EMNLP Findings paper); not claimed as new. New question: *which* stranger. same = invented person with the same family name; new = invented person with an unseen family name; support = same family name if kept relatives exist, otherwise unseen family name.
 Scenario A: 40 people from all families deleted (relatives remain). Scenario B: two complete families deleted (no support for their rule). Compare R, R2, ft, idk, ga. Measure: answers on random facts, rule for deleted and never-mentioned people, total variation between the 10-way answer distributions and R (floor: R2), relearning on 5 deleted people.
 H16 same-family stranger matches R in A (rule kept, random facts at chance, distance to R near R2). H17 in B it fails (keeps the rule at 100%, R 0%), the support stranger repairs it. H18 relearning: less comes back than after idk, because the labels overwrite the facts rather than hide them; if as much comes back, it is hiding too.
**4b. When is the retrained model close?** (`lm/distance/distance_to_retrained.py`, new options) d/M for one removed example against the learning rate (x.03, .1, .3, 1) and after public pre-training on 25 000 other images.
 H19 there is a threshold in the learning rate above which one example is enough to reach another solution. H20 starting from a public pre-trained network lowers d/M; whether eps_needed gets below 10 decides if distance-based certificates make sense for fine-tuning.

## Round 5 (written before running)   `lm/head/convex_head_imdb.py`
**A place where eps = 1 can work on a real language model?** Finding 49 says: small p and stable (convex) training. So: public Qwen2.5 frozen, the private data (IMDB reviews, n = 20000) train only a linear head with L2 (lambda), solved to the optimum (Newton, float64).
 Formula used instead of clipping, no retraining needed: at the old head w_D the gradient of the objective of the kept data is g = -(sum of loss gradients of the deleted examples + k lambda w_D)/(n-k), and strong convexity gives **|w_D - w_R| <= |g|/lambda**. Noise sigma = (|g|/lambda)/sqrt(2 rho). Optionally first one Newton step on the kept data (Guo et al. 2020 do this kind of step), then the same bound with the remaining gradient.
 This is not new theory (certified removal for convex models); the question is where the border lies in numbers for language-model features. Vary: k random = 1, 10, 100, 1000, 2000; all reviews mentioning a topic word (structured deletion); lambda 1e-5..1e-1; model size 0.5B / 1.5B / 3B (p = 896 / 1536 / 2048).
 Compare accuracy: w_R (target), noise on w_D, noise after one Newton step, clip-only certificate, random head. Trace: AUC of deleted against test reviews by loss.
 H21 clip-only destroys the head at every lambda; H22 noise on w_D works at eps = 1 for a few deletions only (d grows like sqrt(k) for random and like k for topic deletions); H23 one Newton step extends it to thousands of deletions within 1 point of w_R. H24 larger models: better accuracy but more noise-sensitive (p), so the best size under a certificate need not be the largest.

Round 2 done: H8-H12 all hold (Finding 50).
## Round 6 (written before running)   `lm/adapter/r6.py`, 0.5B
**6a "scale": where does the fading law come from, and is decay ever better than starting again?**
 (i) multiply the taught adapter product by c = e^-v, no training at all. H25 recall of deleted people against v is already the curve of Finding 50a: forgetting under decay is just "the signal gets too small to win", training on kept people adds nothing to it. If the trained curve lies above/below, kept data keep/erase the trace.
 (ii) shrink once to e^-v, then two epochs without decay. H26 same recall as gradual decay (only total exponent counts); possible failure: the two epochs re-amplify what is left, so shrinking once needs a larger v.
 (iii) public start + the same decay (only B). H27 equals the decayed old adapter for v >= 3 on kept facts and general text, i.e. the better text loss is due to decay, not to the old adapter.
 (iv) 1 and 4 epochs at the same v. H28 recall depends on v, not on the number of steps. (v) relearning 5 deleted people after v = 3 and 5: does anything come back beyond R?
**6b "stable": can fine-tuning be made stable enough that one person hardly matters?** d/M for 1 and 40 removed people with lr 2e-4, 5e-5, 2e-5 and with A frozen at its public random value (then W is linear in the trained B). H29 lower lr lowers d/M; frozen A lowers it further; eps_needed = p (d/M)^2/18 stays above 1000. Recall must stay high, otherwise the setting is useless.

Round 3 complete: width lowers d/M for one example (0.72 / 0.41 / 0.16 for CNN width 16 / 64 / 192).
## Round 7 (written before running)   `lm/distance/r7_width.py`
**Does width pay for its own noise?** Prop. 9: eps needed depends on p (d/M)^2. If d/M for one removed example falls like 1/width, then p (d/M)^2 stops growing for wide networks (p ~ width^2) and distance-based certificates cost the same at every size; if it falls more slowly, big networks lose; faster, big networks win.
 MLP width 64, 256, 1024, 4096 and CNN width 16, 64, 128, each at learning rate x1 and x0.1, removed: 1 example, 10%, control other order. H30 d/M ~ width^-a with a about 0.6 at lr x1 (from CNN), closer to 1 at lr x0.1 (near-linear training). H31 the best cell stays above eps = 100. If H31 fails the wide + slow regime is a usable place and must be tested end to end.
 Known background: wide networks train almost linearly (NTK theory), linear training is stable; the product p (d/M)^2 as the price of a certificate is what we add.

Rounds 1-6 recorded as Findings 48-54 (r5-1, r6-2/3, r4-2, r7 pending).
## Round 8 (written before running, 02:30)
**8a "revive"** (`lm/adapter/r8.py`, 0.5B): why did training on kept people strengthen the shrunken memory of the deleted ones (F52)? Shrink to v = 2 or 3, then two epochs on: kept people / 160 new invented people never seen before / simple sums (unrelated text) . Control: public start + new people.
 H32 new people revive the deleted (and the untouched kept) facts nearly as well as kept people do, because what is amplified is the shared "look up a person" direction, not the facts. H33 sums do not. If H32 holds, a shrunken model that looks clean can leak again after any later fine-tuning of the same kind.
**8b "stranger, one fixed answer"** (`lm/adapter/r8.py`): sample one answer per person and attribute from the stranger's distribution once and teach it consistently (true value included with its 10% chance, so it is not a "wrong label").
 H34 entropy and total variation to R fall to the level between two retrained models (0.61), AUC 50, relearning at the R level. Extra test AUC2 = rank of the true value among the others when the model's first choice is left out: H35 a hidden trace shows up here (true value second) for the fixed answer; retrained 50.
**8c "shape the noise"** (`lm/distance/r8_shape.py`, frozen Qwen + head): change the formula. Noise N(0, s^2 H0^-1) with H0 = X_K' X_K / (4 n_K) + lambda I, computed from kept data only (so the retrained reference uses the same noise). Need d0 = |H0^(1/2)(w1 - w_R)|.
 Bound: b = |g1|/lambda >= |w1 - w_R|; |x| = 1, so along the segment the logistic Hessian is at least e^-b H(w1); hence d0^2 <= e^(2b) * lmax(H(w1)^-1/2 H0 H(w1)^-1/2) * g1' H(w1)^-1 g1. Then rho = d0^2/(2 s^2) exactly as before.
 H36 at lambda 1e-5 shaped noise keeps accuracy for 1000-2000 deletions where equal noise lost 26-33 points. H37 with few private examples (n = 300, 1000 < p) the gain is larger, because noise in directions the kept data do not use is what hurts. Check in the run: d0 bound >= true d0 always.

Rounds 6 and 7 (MLP part) recorded as F55, F56: H29, H30 fail.
## Round 9 (written before running, 02:50)
**9a "optimizer": is Adam the reason why one person changes everything?** (`lm/adapter/r9.py` on the LM, `lm/distance/r9_cifar.py` on CIFAR-10.) Adam divides by the gradient size: once the facts are learned the gradients are tiny, but the steps are not, so small differences are amplified. Same coupled runs, one example/person removed.
 LM: SGD with momentum lr 0.1 / 0.5, Adam with eps 1e-4 (steps shrink with the gradient). CIFAR: Adam lr 1e-3 / 1e-4 / 3e-5 against SGD of Findings 49/51 at similar accuracy.
 H38 at equal quality SGD gives a clearly smaller d/M (LM: below 0.3 with recall > 90%). If not, the instability is in the problem (memorising facts), not in the optimizer.
**9b "shards": exact unlearning by separate adapters, predicted by our scaling curve.** (`lm/adapter/r9.py`) Split 200 people over K = 1, 2, 4, 8 adapters trained separately from the public model (same total cost), then merge. Deleting a person = retrain only their shard, eps = 0, cost 1/K. (Sharding is known, SISA; the prediction is ours.)
 H39 averaging K adapters multiplies each person's signal by 1/K, so recall must follow Finding 52's curve at v = ln K: about 99 / 50 / 20% for K = 2 / 4 / 8. H40 adding instead of averaging keeps recall (v = 0) but shards disturb each other and general text gets worse with K. The scale c between 1/K and 1 is a free knob: look for a c with recall > 95% and text loss below the single adapter.

Recorded F57-F60 (r8 at 1.5B, r8s, r9c). H32, H37, H38 (CIFAR) fail; H33, H35 hold; H34, H36 half.
## Round 10 (written before running, 03:30)   `lm/adapter/r10.py`
**10a "race": does the old adapter save training time once the trace is really gone?** Everything so far says no; this is the best recipe found: shrink (v = 2, 3) + one fixed stranger answer. Start from it or from the public model, then train 40, 80, 160 or 320 steps on the same batches (retraining = 1200). Fresh gets the fixed-answer examples too? No: fresh never saw the deleted people, it uses only kept data for the same number of steps.
 Measured: kept recall, rule, text loss, and all trace tests (AUC, AUC2, relearning) against two retrained models. H41 at v = 3 all trace tests lie within 5 points of the retrained models. H42 at 40-80 steps the shrunken start is at least 10 points better on kept facts than the public start. H41 and H42 together = first real saving; if only one of them holds at each v, trace and saving are the same thing.
**10b "which data revives" in detail.** Shrink v = 2, then 160 steps on 10, 40, 80 or 160 of the kept people. Measured on the deleted and on kept people left out of this training. H43 revival grows with the number of co-taught people and is the same for deleted and left-out kept people (nothing special about being deleted). A user who owns part of the original data could then recover part of the rest.

r9-0: H38 fails on the LM as well (F60).
## Round 11 (written before running, 04:00)   `lm/adapter/r11.py`
**Do the laws hold for real text?** So far invented people. Now 400 real IMDB reviews (first ~70 words) are memorised by the adapter (10 epochs), 80 deleted, 320 kept; 200 other reviews never seen.
 (Rerun after out-of-memory: batches split in pieces of 8, 20 epochs to memorise and 4 epochs afterwards because 400 texts are only 13 steps per epoch.)
 Measures: AUC of "loss minus loss of the public model" for deleted against never-seen reviews (50 = no trace); verbatim = share of the next 12 words reproduced exactly from the first 20 words. Always against two retrained models.
 Arms: only multiply the adapter by e^-v (v = 1, 1.5, 2, 3); the same + 2 epochs on the kept reviews; + 2 epochs on never-seen reviews (other ones than the test set); gradual decay (only B) at the same v; fine-tuning; ascent.
 H44 verbatim recall falls with v as for invented people (half gone near v = 1.5-2), gradual = one shrink. H45 the loss AUC survives longer than recall (loss is a finer measure: every token counts), so at v = 2-3 text looks forgotten but membership is still visible. H46 kept reviews revive the deleted ones less than for people (reviews share less structure), new reviews not at all.

r9-1: H39, H40 -> F61 (merging shards loses facts; routing needed).
## Round 12 (written before running, 04:10)   `lm/head/convex_head_sequential_requests.py`, frozen Qwen + head
**Many deletion requests in a row.** So far one request. Real life: requests keep coming and every new release costs budget (rho adds up). T = 1, 10, 100 requests, together 2000 of 20000 reviews, TOTAL eps = 1, so each release gets rho/T and sqrt(T) more noise. State kept in secret without noise; each release = state + fresh noise; distance bound recomputed from the gradient at the current state, so errors do not pile up.
 Update per request: one Newton step with a fresh Hessian; or one / three steps with the Hessian factorised once at the start (much cheaper). lambda 1e-5, 1e-4, 1e-3.
 H47 many small requests are not harder than one big one: each request is small, the Newton error is squared (k/T)^2 while noise grows only like sqrt(T); accuracy of the last model within 0.5 points of R at lambda 1e-4 for T = 10 and 100, better than T = 1 (89.1 vs 90.0). H48 the fixed Hessian with three steps is enough.

Round 10 -> F62: H42 yes (80 steps), H41 just fails (AUC +4-6), H43 yes.
## Round 13 (written before running, 04:25)   `lm/adapter/r13.py`
**13a "fair race".** The gain of the cleaned adapter at N = 80 / 160 may only mean that the learning rate was too small for a fresh start. Public start and v = 3 start, lr 1e-4, 2e-4, 5e-4, 1e-3, 2e-3. Compare the best lr of each.
 H49 the best public start closes at least half of the gap at N = 160. If it closes all of it, there is no saving; if the gap stays above 10 points, the saving is real (with trace AUC +5).
**13b "why do co-taught facts wake each other?"** All 200 people share an adapter of rank 32: far fewer directions than facts, so amplifying some facts amplifies all. Rank 4, 32, 128: v = 2 (and v giving about the same AUC right after shrinking), then two epochs on the kept people.
 H50 the rise in AUC through training on the kept people is largest at rank 4 and smallest at rank 128. If it does not depend on the rank, the shared part is not the adapter's narrowness.

Round 13 -> F63 (H49 mixed), F64 (H50 fails with reversed sign).
## Round 14 (written before running, 05:15)   `lm/adapter/r14.py`, 0.5B
**14a control** for F64: rank 4 taught with lr 2e-4 (20 epochs if needed is NOT done; report recall), rank 32 with lr 5e-4. H51 the difference is due to the rank: rank 32 at 5e-4 still rises by more than 7 at v = 2, rank 4 at 2e-4 by less than 4.
**14b race at rank 4.** Fades cleanly and does not wake up, and a rank-4 public start learns slowly (74% after two epochs, F50). Best learning rate for each start (2e-4, 5e-4, 1e-3, 2e-3), v = 2 and 3, fixed stranger answers, 80 / 160 / 320 steps.
 H52 rank 4 gives the first cell with a saving of at least 10 points against the best public start AND an AUC within the range of retrained rank-4 models (R, R2 included). H53 if not, saving and trace are tied together regardless of rank.

Round 12 -> F65: H47, H48 hold.

r14-2: H51 fails, F64 retracted. r11b-1 (1.5B): H45 yes, H44/H46 partly -> F66.
## Round 15 (written before running, 06:00)   `lm/adapter/r15.py`
**15a** teaching rate and repair rate separated, rank 32: teach 2e-4 / 5e-4 x repair 1e-4 / 2.5e-4, v = 1.5, 2, 3. H54 it is the repair rate (a larger one overwrites) and not the teaching rate; alternatively the teaching rate leaves another kind of solution.
**15b "stronger observer".** Remeasure the trace for invented people with the public model subtracted (score = log-likelihood change against the public model), and with the adapter multiplied back by c = 2, 4, 8 (anyone who has the weights and the public model can do this).
 Conditions: taught, retrained twice, public start (160, 320 steps), only shrink, shrink + kept people, shrink + kept + fixed stranger answer (v = 2, 3, 5), "I do not know", ascent.
 H55 only shrinking: calibrated AUC stays above 95 at every v and c = e^v restores recall (trivial, a check of the code). H56 the best recipe (v = 3 + fixed answer) looks worse under the calibrated test than the 57 reported. If it stays within 5 points of the retrained runs, F62-F63 stand; if not, they must be corrected. H57 amplifying brings back recall of deleted facts above the retrained level for v = 2-3 after repair, not for the public start.

r14 race -> F67: H52 fails, H53 holds. r11b complete -> F66.

## Round 16 (written before running, 07:00)   `lm/adapter/r16.py`
**A first stage that looks at the split** (Prop. 10 says a blind one cannot separate kept from deleted). Closed-form edit of each adapter matrix, no training: find D' that (i) gives the old adapter output on all inputs from the kept people, (ii) on inputs from a deleted person gives the output the old adapter has for a stranger in the same sentence, (iii) stays close to the old one:
 min sum_K |D'x - Dx|^2 + beta sum_F |D'x_F - D x_S|^2 + mu |D' - D|^2, hence D' = D (C_K + mu I + beta C_SF)(C_K + beta C_F + mu I)^-1. It only changes the matrix A of the adapter, the rank stays.
 Closed-form edits are known (ROME, MEMIT, UCE and unlearning uses of them); the question here is whether such a stage breaks the tie between saving and trace that all blind cleanings showed. No certificate is claimed.
 beta = 1, 10, 100 (relative to the kept data), 1 or 3 passes (inputs of deeper layers change after an edit). Tests: kept recall with 0 further steps, deleted: raw and calibrated AUC (public model subtracted), adapter times 2 and 4, relearning on 5 deleted people; after 40 and 160 repair steps as well.
 H58 with 0 steps kept recall >= 90 and calibrated AUC <= 60: the tie is broken. H59 amplifying or relearning brings the deleted facts back well above the retrained models: then the edit hides as "I do not know" does. H60 repair on kept people revives less than after blind shrinking (F57), because the deleted inputs no longer reach the shared directions.

Round 15 -> F68. Surprise: v = 5 is ahead of the public start with no visible trace.
## Round 17 (written before running, 07:20)   `lm/adapter/r17.py`
**What is left at v = 5?** B is almost 0, A is as taught. Four starts with B = 0 exactly: A random as published (public start) / A taught on the 200 people / A random but with the same singular values as the taught one / A taught on 200 OTHER invented people (never contains the deleted ones, so eps = 0). Plus v = 5 itself. 80 and 160 steps on the kept people, lr 1e-4, 2e-4, 5e-4 (best of each counts).
 H61 "A taught, B = 0" is as good as v = 5: the gain sits in A.
 H62 the random A with matched singular values reaches most of the gain: then the gain is only a larger effective learning rate, no old knowledge, and it is available for free. (My lr search in r13 covers the common factor but not this.)
 H63 A taught on other people is as good as A taught on these: the gain is general skill ("store facts about people"), which can be had without the private data, so again eps = 0. Only if the taught A beats both controls is there a saving that needs the old model.

Round 17 (0.5B) -> F69: H63 holds, H62 fails, H61 mostly.
## Round 18 (written before running, 08:30)   `lm/adapter/r18.py`, 0.5B
**Can a skilled public start replace the old model completely?** Teach an adapter on OTHER invented people (200 or 600, never the private ones), keep A and B, B multiplied by 1, e^-1, e^-2, 0; then 80 / 160 steps on the kept people. Compared with the best cleaned old adapter (v = 2, 3) and the plain public start; lr 1e-4 and 2e-4.
 H64 the best skilled start reaches the cleaned old adapter at v = 3 (73% at 80 steps, 98% at 160) within 5 points, with AUC at the retrained level, eps = 0 by construction. If so, for individual facts there is nothing the old model offers that public practice does not. If it stays more than 10 points behind, the old model does hold a real advantage, paid for with a trace.
 H65 600 people give a better start than 200 (more practice, more general).

Round 16 -> F70 (H58 fails as stated, symmetry broken at beta = 1); r17-2 (1.5B) added to F69.
## Round 19 (written before running, 09:00)   `lm/adapter/r19.py`, 0.5B
**Tune the edit that sees the split.** beta = 1.5, 2, 3, 5 and two passes of beta = 1; then 40 and 80 repair steps on the kept people. Same tests.
 H66 there is a beta with kept >= 80 and calibrated AUC <= 62 before repair. H67 after 80 repair steps: kept >= 95 with AUC within 5 points of the retrained runs, against 42 for the public start and 73 with AUC 57 for blind shrinking (v = 3). If H67 holds this is the first cleaning that saves steps without a visible trace for a reason we understand (it looks at the list). It still has no certificate.

Rounds 18, 19 -> F71 (H64, H65 hold), F72 (H66, H67 fail).
## Round 20 (written before running, 10:00)   `lm/adapter/r20.py`, 1.5B, 4 replicates
**Does F71 hold for a larger model, and what about v = 5 there (F69: 69% at 80 steps against 47, 2 replicates)?** Starts: public, practice on 600 others (B x 1 and e^-1), old adapter v = 2, 3, 5; lr 2e-4 and 5e-4; 80 and 160 steps.
 H68 practice on others is within 5 points of old v = 3 and v = 5 at both lengths, AUC at the retrained level. H69 the lead of v = 5 at 80 steps shrinks to under 10 points against public with 4 replicates; if it stays and practice does not reach it, F71 is limited to the small model.

## Round 21 (written before running, 10:25)   `lm/adapter/r21.py`, 0.5B, real IMDB text
**Does practice on other data also replace the old model for real text?** As round 11 (400 reviews memorised, 80 deleted, 320 kept). Starts: public; practice on 800 other reviews (20 epochs would be long: 10), B x 1, e^-1, e^-2; old adapter v = 1, 2, 3. Then 4 or 8 epochs on the kept reviews (40 / 80 steps), lr 1e-4 and 2e-4.
 H70 practice raises verbatim recall of the kept reviews clearly above the public start (11% after 4 epochs) with membership AUC of the deleted at 50. H71 it reaches the old adapter at v = 3 (16%, AUC 94) and possibly v = 2 (34%, AUC 100). If practice does not help here, the skill of F71 is about the narrow sentence patterns of invented people and does not carry over to real text.

Round 20 -> F73: H68 holds, H69 fails.

Round 21 -> F74: H70, H71 fail; claim of F71/F73 narrowed to structured facts.
## Round 22 (written before running, 12:30)   `lm/memory_people/r22.py`
**Can individual facts live in a convex part?** F65 works because the private data train only a convex head, but that head stored a classification, not facts. Now: public Qwen frozen, the facts about invented people are stored by ridge regression from a hidden state of the question to the 10 values of each attribute. Deleting a person = subtract their rows from two sums and solve again: exact (eps = 0), milliseconds.
 Learn from the 4 taught phrasings, test on 2 other phrasings. Vary: people 200 / 1000 / 3000, layer (1/4, 1/2, 3/4, last), model 0.5B / 1.5B / 3B, linear ridge and RBF kernel ridge (up to 1000 people). Deleted: 20% of the people.
 H72 linear ridge recalls > 90% of the facts of 200 people in new phrasings from a middle layer (names are kept apart there), falling with the number of people once 4 x people exceeds the width p. H73 after exact deletion: random facts at chance (AUC 50), kept facts unchanged within 1 point, family rule still answered for never-mentioned people. H74 kernel ridge moves the limit up.
 If H72 fails (recall < 60%), frozen features do not separate people well enough and facts cannot be moved into the convex part this simply.

Round 22 -> F75: H73 holds, H72 fails, H74 partly.
## Round 23 (written before running, 13:35)   `lm/memory_people/r23.py`
**Practised features + convex memory.** The adapter is taught on 600 OTHER people (public, eps = 0), then frozen; the private facts go only into the ridge memory on its hidden states. Feature maps compared: base last token (F75) / practised last token / base, mean over the tokens of the name (needs to know where the name is; reference for "names kept apart"). People 200 and 1000, 0.5B and 1.5B, last layer and 3/4.
 H75 practised features raise recall for 200 people from 42-50 to over 75, because practice teaches "read the name, whatever the question". If they do not, the practised adapter stores its skill in the later weights, not in a reusable key. H76 the name-only key gives > 95%.
 Note for honesty: if the name can be read off the text, a plain table (database + look-up) does the same job with exact deletion; the memory is only interesting if it works from the model's own state.

Round 23 -> F76: H75 holds strongly, H76 for 200 people.
## Round 24 (written before running, 15:00)   `lm/memory_people/r24.py`
**Try to break the practised key + convex memory.** Lambda and layer fixed beforehand (last layer; kernel, lambda 1e-3), nothing chosen on test data. 400 people (the joint memory has 24 rows per person and must fit the card), 0.5B and 1.5B. One change at a time:
 (a) reference: attribute told; (b) one joint memory, 60 possible values, the attribute must be found from the question too; (c) attributes never practised: practice with city, job, instrument only, private facts on pet, food, guild; (d) question form: the 2 test phrasings / long messy sentences / Vietnamese; (e) names that look real ("Maria Keller") instead of the invented syllables, with practice still on invented ones.
 H77 (b) costs less than 5 points. H78 (c) stays above 80: the key is about the person, not the attribute; if it falls to the public model's level (30-40) the method only works for practised attributes. H79 messy sentences above 80, Vietnamese lower. H80 real-looking names above 90. After deletion always chance, by construction (checked).

Round 24 -> F77: H77, H78 hold at 1.5B; H79, H80 hold except real-looking names in unusual sentences.
## Round 25 (written before running, 17:00)   `lm/memory_people/r25.py`
**Does varied practice close the weak spots?** Same number of training examples (about 90 000 sentences), other mix: half invented, half real-looking names (other first and last names than in the test), the 4 phrasings plus 3 freer ones and one each in Spanish and French. Tested on the same three forms (new phrasings, messy, Vietnamese: none of them practised) and both kinds of names.
 H81 real-looking names in messy sentences rise from 64-77 / 89-96 to above 90 (0.5B) / 97 (1.5B). H82 Vietnamese with real-looking names rises from 50 to above 75 at 1.5B although only Spanish and French were practised. H83 nothing is lost on the invented names. If H81 fails, the limit is the model size, not the practice.
 Also 2000 people (attribute told) for the capacity.

Round 25 (1.5B, 2 replicates) -> F78: H81-H83 hold.
## Round 26 (written before running, 18:00)   `lm/memory_people/r26.py`
**From a 10-way quiz to something usable.** Varied practice as in round 25, 1000 private people, new phrasings and messy sentences.
 (a) Open answers: each person has a random 4-digit code and a random word out of 2000 ("The access code of {n} is"), a kind of fact never practised. The memory predicts a fixed random 256-dimensional sign vector per value; the answer is the nearest of all 10 000 codes / 2000 words. H84 recall above 95.
 (b) Knowing what it does not know: confidence = length of the predicted vector against that of a certain answer. Known people against never-mentioned ones, and deleted ones against never-mentioned ones. H85 known / never-mentioned AUC above 99; deleted / never-mentioned AUC 50 (both unknown): so "I do not know" can be said honestly, without the hiding of F48. 
 (c) Imperfect names: one letter dropped, first name only, lower case. H86 lower case above 90, one letter dropped above 70, first name only at most the share expected from ambiguity (first names are shared by up to 10 people); a wrong but confident answer about another person would be the real danger, so report wrong and confident answers separately.

Round 26 (1.5B) -> F79: H84 holds, H85 half, H86 mostly fails; plain look-up beats the memory on misspelled names (87 against 35-46).
## Round 27 (written before running, 19:05)   `lm/memory_people/r27.py`
**Can practice teach the key to survive misspelled names?** As round 26 but one third of the practice sentences carry a damaged name of the public person (one letter dropped, two letters swapped, lower case, "Last, First") with the right answer. The private memory still stores clean names only. Test: the practised kinds of damage and two never practised (a doubled letter, ALL CAPITALS). Baseline: look-up by edit distance on the same questions.
 H87 dropped letter rises from 35-46 to above 80 (look-up 87), clean names stay above 97. H88 unpractised damage is also above 80: then the key is really about the person. If H87 fails, the last-token key does not carry spelling well enough and look-up stays the better tool.

Round 27 -> F80: H87, H88 fail; fuzzy look-up beats the memory whenever the name is in the question.
## Round 28 (written before running, 20:05)   `lm/memory_people/r28.py`
**What a table cannot do: the shared rule.** Set-up of round 1a: 10 families of 20 people, rule family name -> guild, after deletion family i keeps k = 0, 0, 1, 1, 2, 2, 5, 5, 10, 20 people; question: the guild of never-mentioned members. A table has no answer for them. A retrained language model gives 0 / 94-99 / 100 / 100 / 100 / 100 for k = 0 / 1 / 2 / 5 / 10 / 20 (F48).
 The memory after exact deletion, with varied practice and with practice that never contains guilds (only city, job, instrument).
 H89 with full practice the memory follows the retrained model: above 80 at k = 1, above 95 from k = 2, at most chance (10) at k = 0. This would be the first method here that hits the target of F48 at every k, without choosing anything per family. H90 without guild practice it needs more relatives (k = 5), because "the family name matters" has to be learned from the private data.
 Measured with the individual facts together, to see that both hold at the same time.

Round 28 (1.5B) -> F81: H89, H90 hold.
## Round 29 (written before running, 21:00)   `lm/memory_people/r29.py`
**Other rules, side by side with a retrained adapter.** 200 people; the guild follows (i) the family name (practised kind), (ii) the first letter of the first name, (iii) the ending of the first name, (iv) nothing (random). Two groups are deleted completely, half of the people in the other groups. Never-mentioned people of surviving and of deleted groups, memory (varied practice) against an adapter retrained on the kept people from the public model and from the practised adapter.
 H91 the memory learns (i) at 100, (ii) and (iii) clearly less than the retrained adapter: its feature map is fixed and was never taught that initials or endings matter. H92 for deleted groups both are at or below chance under every rule, (iv) chance everywhere. If H91 is wrong and the memory follows all three rules, the practised key keeps the full spelling of the name.

Round 29 (1.5B, 2 replicates) -> F82: H91, H92 hold.
## Round 30 (written before running, 22:30)   `lm/memory_people/r30.py`
**Can the memory learn rules it was not prepared for?** Two changes, tested separately and together, on the same worlds as round 29 (rules: family, first letter, ending):
 (a) practice with several kinds of rules: in the public practice the guild follows the family for some worlds, the first letter for others, the vowel in the middle for others; never the ending. (b) features from three depths (1/4, 3/4, last layer) side by side instead of the last only.
 H93 (a) lifts the first letter (practised kind) from 37 to above 85, and the ending (never practised) from 58 to above 80: practice with variety teaches "look at the whole name". If only the first letter improves, each kind of rule has to be foreseen. H94 (b) helps the unpractised rule by at least 10 points, because early layers still hold the spelling. Individual facts must stay at 100 and 10.

Round 30 (1.5B, 2 replicates) -> F83: H93 fails, H94 half.
## Round 31 (written before running, 24 Dec 00:00)   `lm/memory_people/r31.py`
**Is the gap on unpractised rules only a matter of examples?** People left after deletion n = 80, 200, 500, 1000, 2000; rules family, first letter, ending; practice with several rules, features last / three depths. Never-mentioned people: 200.
 H95 the ending rule passes 95% by n = 1000 with three depths (a kernel can represent any rule, it needs more examples along unpractised directions); then the cost of not foreseeing a rule is a factor in the number of examples, which can be stated. If it levels off below 90, the information is not in the features.
 Deletion check at every n: the same number of people from two whole groups and others are removed first; deleted groups must be at chance or below.

Round 31 -> F84: H95 holds.
## Round 32 (written before running, 01:35)   `lm/memory_people/r32.py`
**Is the ridge memory needed, or is nearest neighbour enough, and how far does it scale?** Same practised key (varied practice, last layer). Memories: kernel ridge (up to 3000 people) and vote of the k nearest rows by cosine, k = 1, 4, 16 (deletion = remove the rows). People 200, 1000, 3000, 10 000, 20 000; many more and more similar names (3600 first names, 60 family names). Measured: individual facts in new phrasings, the family rule for never-mentioned people, both after deleting 20%, and confidence for strangers.
 H96 for facts k = 4 is within 1 point of ridge up to 3000 and above 95 at 20 000. H97 for the rule nearest neighbours are worse than ridge at small numbers (they copy the most similar person, not the rule). If both are equal, nearest neighbour is the better method: simpler, no solving, deletion is erasing a row.

Round 32 (1.5B, 2 replicates) -> F85: H96, H97 hold.
## Round 33 (written before running, 02:35)   `lm/memory_people/r33.py`
**Real data, and things that are not people.** All tests so far use invented people. Now the Goodreads table (real books: title -> publisher, year, number of pages). The key was practised only on invented and real-looking *people*; nothing about books. Stored with 3 phrasings per fact, asked with 2 others and 1 messy sentence; the answer is the value of the nearest stored row. 1000 and 8000 titles (distinct after lower-casing).
 H98 the practised key finds the right book clearly more often than the public model's own key (at least 20 points on the messy sentence): what was learned is "which thing is asked about", not "which person". If it is no better or worse, the skill is tied to people and has to be practised for every kind of thing.
 Reported: right book found, right value, and the same after deleting 20% (deleted titles: value right only by coincidence, share of answers taken from another book).
 Also the plain baseline: the stored title is contained in the question (string look-up), which should be near 100% except for titles contained in others.

Round 33 -> F86: H98 holds. The text baseline there was too weak.
## Round 34 (written before running, 04:30)   `lm/memory_people/r34.py`
**Fair text baselines, and titles as people really say them.** 8000 Goodreads titles. Asked with (a) the full title, (b) the short form: series in brackets and subtitle after the colon removed (only books where this changes the title and the short form is not itself another stored title), (c) lower case, (d) one word dropped (titles of 3 or more words), (e) one letter dropped. New phrasings and the messy sentence.
 Memories: practised key (last layer, nearest row); longest stored title contained in the question; character 3-5-gram TF-IDF cosine between the question and the titles (a standard strong text search; the question words are the same for all titles, idf handles them); a sum of both scores (practised key + TF-IDF).
 H99 for (a) longest match is above 98 and beats the key. H100 for (b) longest match fails (below 20), and TF-IDF is above 85; the key is below TF-IDF. If the key beats TF-IDF anywhere, that is its use; if the sum beats both, they carry different information. If TF-IDF wins everywhere, the honest recommendation is ordinary text search plus deletion of rows.

Round 34 -> F87 (text search wins). Local check -> F88: letter-group ridge without a language model matches or beats the practised memory on the rules of F81/F82. NEW LOOP RULE: run the trivial text baseline before any claim about a language-model memory.

## Round 35 (written before running, 05:50)   `lm/memory_meaning/r35.py`, baseline run first
**A rule in the meaning.** 10 categories of ordinary words (fruit, tool, feeling, ...); every category has its box; 15 taught words per category, k = 0, 0, 1, 1, 2, 2, 5, 5, 10, 15 left after deletion; question: the box of never-mentioned words. Letter groups cannot know that a mango is a fruit (5 replicates, all 15 words left: 14-29%, chance 10; after deletion the many answers for large categories make k = 10 and 15 look better, 41 and 64, and k <= 5 worse, 0-6).
 Compared: exactly deletable ridge memory on Qwen's hidden states (public as it is; practised on people; layers 1/2, 3/4, last; last token of the question or mean over the word's tokens) and an adapter retrained on the kept words; also fine-tuning the old adapter.
 H101 the public model without any practice is enough: with the word's own tokens and a middle layer above 90 from k = 5, near the retrained adapter; at k = 0 at most chance. H102 the memory needs more relatives than the retrained adapter at k = 1 and 2. If H101 holds this is the honest case for "language model + deletable memory": shared knowledge from the public model, private part exactly deletable.

Round 35 -> F89: H101 holds at 0.5B (93), just misses at 1.5B (86; as good as retraining), H102 only at 1.5B. Practice on people harms meaning.
## Round 36 (written before running, 06:35)   `lm/memory_meaning/r36.py`
**One memory for everything: letters + meaning, no training at all.** Kernels: letters (TF-IDF of 2-5 letter groups), meaning (public model, layer 3/4, mean over the tokens of the thing asked about), whole (the same, mean over the whole question: position not needed), and the sums letters + meaning, letters + whole. Fixed lambda 0.01 for all. Public models 0.5B, 1.5B, 3B, 5 replicates.
 Tasks: (A) box by meaning (F89); (B) guild by family / first letter / ending with about 80 people left (F82); (C) individual facts of 400 people with real-looking names: new phrasings, messy, Vietnamese, after deleting 20%.
 H103 letters + meaning is within 5 points of the better single kernel on every task: at least 95 on all of (B), 85 at k = 5 in (A), 95 in (C) new phrasings. H104 letters + whole does nearly as well on (B) and (C) but loses on (A), because the question words drown the meaning of one word.
 If H103 holds, the recommendation is one simple recipe: public model + letters + ridge, exact deletion, nothing trained.

Round 36 -> F90: H103 fails on A, H104 holds.
## Round 37 (written before running, 07:00)   `lm/memory_meaning/r37.py`
**Let the kept data choose the kernel, and choose again after deletion.** Candidates: (1-w) meaning + w letters, w = 0, .25, .5, .75, 1, each also "sharpened" (kernel raised to the 4th power entry by entry, still a valid kernel: neighbours count more, good for individual facts). Score on stored data only: accuracy when a phrasing is left out (facts) + accuracy when a thing is left out (rules), 4 folds each. Same three tasks, plus the best single candidate in hindsight.
 H105 the choice is within 5 points of the best candidate in hindsight on all tasks. H106 deletion changes the choice in more than 10% of the cases: then keeping the old choice would leave information about the deleted data in the model, and choosing again (kept data only) is required for exact deletion (point made for ridge heads by 2611.41496). Reported: how often the choice flips and how many answers differ between old and new choice.

Round 37 -> F91: H105 holds (all tasks at the best possible level), H106 holds (choice flips in 25 of 50).
## Round 38 (written before running, 07:30)   `lm/memory_meaning/r38.py`
**Find the thing asked about without being told.** The public instruct model is asked itself: "Which person, word or thing is this question about? Copy only its name." (two public examples about other things in the prompt, greedy). The copied string must occur in the question, otherwise the whole question is used. Then the recipe of F91.
 H107 at 1.5B and 3B at least 95% of the names are copied exactly on all three forms (new, messy, Vietnamese), at 0.5B less. H108 end results at 1.5B drop by less than 5 points against the given position. Stored questions use the same extraction, so errors on both sides are included.

Round 38 -> F92: H107 fails (ordinary words), H108 holds for B and C only.
## Round 39 (written before running, 08:00)   `lm/memory_meaning/r39.py`, last gap of the recipe
**Better reading of the question.** Same as round 38 with the model's own chat format and a clearer instruction (the specific entry that would change if somebody asked the same about something else; examples with a card, a shelf and a person). 1.5B and 3B, 3 replicates.
 H109 ordinary words are copied exactly in at least 95% of the test questions at 3B and task A comes within 5 points of the given position. If it fails, finding the thing asked about has to be practised or done by a larger model, and that is stated as a limit. No further variants will be tried on these test questions (each try fits the prompt to the test).

Round 39 -> F93: H109 mixed (88% exact, end result within 5 points except k = 2).
## Round 40 (written before running, 09:35)   `lm/memory_meaning/r40.py`, final exam with everything frozen
**New material never looked at while designing:** ten other categories of words, other question wordings, other first and last names, another individual fact (month of the birthday instead of the city), Vietnamese and messy sentences rewritten. Recipe exactly as in round 39 (candidates, lambda, layer, prompt). 1.5B and 3B, 5 replicates. Nothing will be changed after this run; the numbers of this round are the ones to quote.
 Opponents: letters only with the same choice of sharpness (no language model), an adapter retrained on the kept words (task A, 1.5B).
 H110 facts of kept people at least 97 in all three forms, deleted people 8-14. H111 task A at 5 or more words left within 10 points of the retrained adapter and at least 40 above letters; 0 when no word is left. If either fails, the recipe was fitted to the earlier material and that will be the conclusion.

Round 40 -> F94: H110 holds, H111 partly (3B yes, 1.5B no at 5 words). Memory branch closed; no further tuning.

## Round 41 (written before running, 24 Dec 10:55)   `lm/memory_meaning/r41.py`
**The recipe on real text categories.** News headlines (Kaggle "News Category Dataset", written by journalists). Ten well-filled categories; a private rule assigns each category to a folder. Two categories are deleted completely; of each other category k = 2, 5, 10, 50 headlines stay. Asked: folder of 40 unseen headlines per category. The whole headline is the thing asked about, so no name has to be found.
 Same recipe (public Qwen 0.5B / 1.5B, layer 3/4 mean + letter groups + ridge, kernel chosen on the kept data, lambda 0.01); opponents: letters only, meaning only, adapter retrained on the kept headlines (1.5B, 300 steps). 5 replicates, no tuning.
 H112 the recipe beats letters by at least 15 points at k = 5 and 10. H113 it is within 10 points of the retrained adapter from k = 10. H114 deleted categories: 0 for all exact methods; fine-tuning the old adapter on the kept headlines still files more than 30% of them in their old folder.
 If H112 fails, Finding 94 holds for lists of single words only.

Round 41 -> F95: H112 holds at 0.5B only, H113 holds, H114 partly.

## Round 42 (written before running, 24 Dec 16:15)   `lm/memory_meaning/r42.py`
**Open point of F86 and F87: is a language model needed, or does an ordinary small sentence-embedding model do as well?** In the frozen recipe only the meaning features are exchanged: all-MiniLM-L6-v2 (22 M weights) and bge-small-en (33 M) instead of public Qwen 0.5B (layer 3/4 mean). Same material, same random draws, same kernel choice: final-exam words (F94, word given) and news headlines (F95). 5 replicates, no tuning.
 H115 the embedding models beat Qwen 0.5B by at least 5 points on headlines at k = 5 and 10 (they are trained to compare texts) and at least equal it on words from 5 words left. If so, the statement "the language model earns its place" (F89, F94) must become "public knowledge about meaning is needed; a small embedding model supplies it better and cheaper". If Qwen is equal or better, that statement stands against the right opponent.

Round 42 -> F96: H115 holds on headlines, fails on words. Claim about language models corrected.

## Round 43 (written before running, 24 Dec 16:50)   `lm/memory_meaning/r43.py`
**Is the retrained adapter beaten because it was badly trained?** F96 puts the exactly deletable memory with BGE above an adapter with one learning rate and 300 steps. Rule of F51: compare with the best retraining. Same headlines and draws, k = 5, 10, 50, 5 replicates, Qwen 1.5B; learning rates 5e-5, 1e-4, 2e-4, 5e-4 x 100 or 300 steps. The best of the 8 settings per k is taken *in hindsight on the test headlines*, which favours the adapter.
 H116 the best adapter gains at least 5 points at k = 5 and 10 but stays below BGE (71 / 78); at k = 50 it reaches or passes 84. If it passes BGE at k = 5 or 10 as well, the sentence "exact deletion costs no accuracy" must be withdrawn.

Round 43 -> F97: H116 mostly holds; F95 (H113) corrected against the tuned adapter.

## Round 44 (written before running, 24 Dec 23:55)   `lm/memory_meaning/r44.py`
**Tuned opponent for the final exam on words (F94), as F97 did for headlines.** Qwen 1.5B adapter retrained on the kept words of the exam material; learning rates 5e-5, 1e-4, 2e-4, 5e-4 x 100 or 300 steps, 5 replicates; best setting in hindsight.
 H117 tuning adds less than 5 points at 5 or more words left, so "3B recipe within 10 points of retraining" (80 / 90 / 95 against 84 / 97 / 98) stands. If the tuned adapter is more than 10 points ahead at 5 words, H111 of F94 fails for 3B as well and is corrected.

Round 44 -> F98: H117 fails; F94 corrected (12 points behind the tuned adapter at 5 words).

## Round 45 (written before running, 25 Dec 01:25)   `lm/memory_meaning/r45.py`
**Close the caution of F97:** at 5 and 10 headlines the best learning rate of the retrained adapter was the smallest tried. Same headlines and draws, k = 5 and 10, learning rates 1e-5 and 2.5e-5, 300 and 900 steps, 5 replicates.
 H118 no setting gains more than 3 points over F97's best (52 at k = 5, 70 at k = 10), so the memory with BGE stays ahead (71 / 78). If the adapter reaches 75 at k = 10, "better with few examples" shrinks to k = 5 only.

Round 45 -> H118 holds (added to F97): smaller learning rates do not help the adapter.

## Round 46 (written before running, 25 Dec 04:35)   `lm/memory_meaning/r46.py`
**Second real data set.** F96/F97 rest on one data set (news headlines) that the embedding models may have seen. Banking77: customer messages to a bank, 77 fine-grained intents of one domain (harder to tell apart than news topics). Per replicate 10 intents are drawn; two deleted completely; k = 5, 10, 50 messages per other intent; 40 unseen messages per intent. Same frozen recipe with BGE-small, MiniLM, Qwen 0.5B; adapter retrained on Qwen 1.5B with the three best settings of F97 (5e-5, 1e-4, 2e-4 at 300 steps), best taken in hindsight. 5 replicates.
 H119 BGE memory is at least 5 points above the best adapter at k = 5 and 10, and within 5 points at k = 50 (either way). H120 deleted intents 0 for the memory. If the adapter wins at k = 10, "better with few examples" is a property of the news data, and the summary must say "one data set".

## Round 47 (written before running, 25 Dec 08:20; question from the user)   `lm/head/convex_head_word_probes.py`
**Does the head on frozen Qwen (F54, F65) use more than single words?** IMDB, split of F54 (20 000 train, 10 000 test, 3 replicates), lambda 1e-4. Opponents that can only count words: TF-IDF of single words + logistic regression, and of words and word pairs.
 Probes written by hand from templates (16 adjectives): plain ("This movie was good."), negated ("This movie was not good."), contrast ("I expected it to be boring, but it was wonderful."), reported ("People say it is great; I found it dull.").
 H121 on ordinary test reviews the single-word model is within 3 points of the Qwen head (most reviews can be judged by their words). H122 on negated and contrast probes the Qwen head is above 85 and the single-word model below 60. If the Qwen head also fails the probes, it is a word counter in effect.
 This does not change the unlearning result of F54/F65; it says what kind of rule the certified head holds.

Round 46 -> F99: H119 partly (k=5 yes, k=10 +4 only), H120 holds.

Round 47 -> F100: H121 holds, H122 fails (Qwen head at chance on negation and contrast).

## Round 48 (written before running, 25 Dec 08:55; follows the user's question whether averaging the tokens loses the pattern)   `lm/head/r48.py`
**Is the failure on negation (F100) caused by averaging, by the layer, or by the short probes?** Same IMDB split and head. Features: mean over tokens or last token only, at layers 1/2, 3/4 and last; Qwen 0.5B and 1.5B. Probes as in F100, each also placed at the end of a neutral paragraph of about 45 words ("... Overall, this movie was not good.") to remove the difference in length.
 H123 the last token carries the pattern: negated and contrast probes above 80 with last-token features at some layer, while every mean feature stays below 65; accuracy on real reviews within 2 points of the mean. H124 the neutral paragraph does not rescue the mean (still below 65). If the mean passes once the paragraph is added, F100 was an artefact of short probes and must be corrected.

Round 48 -> F101: H123 half, H124 holds.
## Round 49 (written before running, 25 Dec 09:55)   `lm/head/r49.py`
**Can one convex head have both: accuracy of the mean and the pattern of the last token?** Middle layer and last layer, Qwen 0.5B and 1.5B. Features: mean (as before); last token when long reviews are cut from the LEFT (the last token is then the true end of the review); both side by side.
 H125 cutting from the left brings the last token to within 2 points of the mean on real reviews (the verdict is usually at the end). H126 mean + last token side by side: at least the accuracy of the mean on reviews and at least 85 on negated and contrast probes in a paragraph. If H126 holds, the certified head of F65 can be made to read negation at no cost (the certificate does not depend on the features).

Round 49 -> F102: H125 mostly holds, H126 mostly fails. Head/probe branch closed.
