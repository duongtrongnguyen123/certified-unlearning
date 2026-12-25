# Forgetting a class: what should the model do afterwards, and when do methods get there?   (written 2026-12-20, before any run)

## Is it worth running?
Already known (do not claim as new): models can stop predicting a class while features still hold it (arXiv 2604.08271, 2405.17878, 2507.07754, 2612.05678); even a retrained model's features separate a class it never saw
(2611.39710); wide networks can change predictions locally (2503.08633); long-tailed forget sets (2601.18650, 2406.07885).
Open as far as two quick searches show: the joint effect of class size, deleted share and network width, always measured against retraining AND against the retrain-to-retrain difference. Link to Koloskova et al.: their certified
family (clip + noise) is included at a correct eps = 1, with the same training budget given to an untrained network.

## Question 1 (class). After deleting a share f of class c, is "never predicts c" the right target?
Grid: f = 50, 90, 100% ; images of class c in training n = 500, 1500, 4500 (other classes 4500 each) ; ResNet-18 of width 8, 16, 32, 64 (0.18 / 0.7 / 2.8 / 11.2 M weights).
Replicates: 5 (class, seed) pairs: car, cat, dog, ship, truck. Sets are nested and identical across widths. Wave 1 = replicates 0-2, wave 2 = 3-4 and width 128 (45 M).
Models: D (all data), R (retrained), R2 (retrained, other seed: the noise floor), mask (D with output c forbidden), ft_lo / ft_hi (retain-only, peak LR 0.01 / 0.1), rl (random wrong labels on deleted images), op (clip + noise,
eps = 1, delta = 1e-5, then retain training), scratch (untrained, same training). Every trained method gets 4 epochs; D and R get 20.
Measures: recall of c on test images; accuracy on other classes; probe = recall of c from a linear classifier fitted on frozen features with 50 held-out images per class; membership AUC (deleted vs never-seen images of c);
agreement with R's predictions on images of c.  Every result is reported as a difference from R, next to R2 - R.
Predictions: P1 at f = 100% R has recall 0, at f < 100% it does not: the target is R's recall, which grows with the number of images left n(1-f), and "never predict c" is over-forgetting there.
P2 mask has recall 0 but keeps D's probe recall, above R's: output tests cannot certify forgetting. P3 the probe gap D - R grows with n. P4 no sign is predicted for width.  P5 op = scratch in every measure.
A difference counts only if all replicates agree in sign and its mean exceeds the mean |R2 - R|.

## Question 2 (size against data, images). Same networks, random deletion
Training images N = 5000, 10000, 20000, 40000 x width 8, 16, 32, 64; the same 500 deleted images and the same 2000 never-seen images everywhere; nested sets; 20 epochs each, so every image is seen equally often.
Outcome: membership AUC of D minus that of R; fit on log2 width^2 and log2 N as in design/size_vs_data.md (H1 size, H2 data, H3 only the ratio). Limit: with equal epochs, smaller N also means fewer steps; final training accuracy is reported.

**After the pilot (cells (64, 4500, rep 0), (8, 500, rep 0) and random (64, 40000, rep 0); code unchanged, kept as data):** all 5 replicates are run at once instead of in two waves; width 128 (45 M weights) is run for n = 500 and 4500, replicates 0-1.
The pilot was looked at before deploying the rest; predictions and decision rules above were not changed.

## Follow-up to Question 2 (written after its result, before this run): equal number of training steps on images
Result so far at equal epochs: data weakens the trace, larger networks strengthen it. Two things were not equal: steps (small N got fewer) and how well the training set was fitted (0.71 to 0.99).
Run: the same 80 cells, every D and R trained for the same number of steps (that of N = 40000 for 20 epochs, so 40 / 80 / 160 epochs for N = 20000 / 10000 / 5000). Same outcome and fit.
Predictions: F1 the data effect stays negative and becomes stronger (small sets are now repeated more). F2 if the size effect came from small networks not fitting their data, it shrinks where training accuracy is near 1 for all widths;
if it persists there, size matters by itself on images. Cells with training accuracy above 0.99 at every width are the ones that decide F2; if there are none, F2 stays open.

## Follow-up to Question 1 (written 2026-12-21, before the run): the paper's full algorithms, and longer training
Gaps it closes: only the one-shot clip + noise was run on ResNet, always with 4 epochs, so its distance to the retrained model (38 against 70 at 90% deleted) mixes "old model gone" with "trained too little".
Setting: width 64 (11.2 M), n = 4500, f = 90 and 100%, the same 5 replicates. Procedures at a correct eps = 1, delta = 1e-5: gc (Gradient Clipping, lambda 0, T = 10, total noise = size of a fresh start, C0 = C1*gamma*T), mc (Model Clipping, T = 10,
C2 from theta^T <= delta), op (one-shot, factor 3.731); control scratch (untrained). Each followed by 4, 10 or 20 epochs on the remaining data (separate runs, same schedule shape as before).
Predictions: C1 gc = mc = op = scratch at every length (differences within what replicates show). C2 all approach the retrained model as the length grows and reach it at 20 epochs, so the gap at 4 epochs is lack of training, not forgetting.
