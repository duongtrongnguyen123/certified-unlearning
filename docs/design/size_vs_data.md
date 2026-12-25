# Is the trace driven by model size, by the amount of data, or by their ratio?   (written 2026-12-20, BEFORE any run of this design)

**Why.** Finding 38 varied the number of weights W with the number of training pairs N fixed at 1740, so size and weights-per-pair were the same variable.

**Design.** Full grid, one task (a + b mod 127, 16129 pairs). N = 4525, 6400, 9051, 12800 (steps of sqrt 2); W ~ 125k, 250k, 500k, 1M, 2M (hidden h, embedding h/4: same shape). Every ratio W/N
occurs at several sizes. 4 seeds per cell (80 runs).

**Held fixed within a seed:** the 300 deleted pairs, the 3000 never-seen pairs used for comparison, learning rate 3e-3, weight decay 1, full batch, stopping rule (never-seen accuracy > 99.9%, then 500 steps).
Training sets are nested: the pairs of a smaller N are contained in those of a larger N. Each cell has its own retrained model.

**Primary outcome.** G = log10(median loss on never-seen pairs / median loss on deleted pairs), before unlearning, minus the same for the retrained model. It does not saturate the way the AUC does near 1.
**Secondary.** AUC (minus retrained) after 200 steps, and after 10% and 25% of that cell's own retraining steps (equal relative cost).

**Model.** G = c + bW log2 W + bN log2 N (+ seed effect); 95% intervals by resampling seeds.
| hypothesis | prediction |
|---|---|
| H1 size matters | bW > 0 |
| H2 more data weakens the trace | bN < 0 |
| H3 only the ratio W/N matters | bW + bN = 0, with bW > 0 |
A claim is made only if its interval excludes 0 (H1, H2); H3 is called "compatible" only if the interval of bW + bN contains 0 and is narrow relative to bW.

**Rules.** Runs that never reach 99.9% within the step cap are counted and reported, not dropped silently; a cell with fewer than 3 valid seeds is left out of the fit. The outcome and the model are not changed after seeing results;
anything else is labelled exploratory.

**Known limits.** N is also the share of the table (28/40/56/79%) and changes how soon the rule is learned, so training length differs between cells (reported; a fit with log steps added is exploratory). One task, one optimiser.

**Change before the main runs (pilots, seed 99, only the step at which the rule is learned was looked at):** N = 3200 was planned but the rule was not learned within 15000 steps (never-seen accuracy 0.00 at 125k and 0.92 at 500k weights),
so the smallest N became 4525 (learned at step 5600).

## Follow-up (written after seeing the main grid, before running this one)
Main grid: size and data both matter and the ratio alone does not explain it, but smaller N also needed far longer training (about 6100 against 400 steps at 125k weights).
Follow-up: the same 80 cells, every model (D and R) trained for exactly 10000 steps, so each pair is seen equally often in every cell. Same outcome, same fit, same rules (a run counts if the rule is learned by step 10000).
If the data effect is caused by training length alone, bN should shrink to about 0; if it remains clearly negative, the amount of data matters by itself.
