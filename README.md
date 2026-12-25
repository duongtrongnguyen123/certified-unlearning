# Certified unlearning for neural networks: verification and extensions

Kiểm chứng và mở rộng bài báo *Certified Unlearning for Neural Networks* (Koloskova et al., ICML 2025,
[arXiv:2506.06985](https://arxiv.org/abs/2506.06985)). Báo cáo tiếng Việt: [`report/main.pdf`](report/main.pdf).

This repository contains the code, raw results, proofs and report of a study that checks the paper's
claims and asks what "forgetting correctly" means, how to measure it, and when a certificate can be had
without throwing the trained model away.

## Main results

| Question | Answer |
|---|---|
| Is the paper's (ε, δ) guarantee right? | The theorem is; the released code reports ε = 1 where the correct value is about 7 (a factor is missing in the Rényi conversion). |
| Does clip + noise reuse the old model? | No. At ε = 1 it is no better than an untrained network trained for the same number of steps, from 20 k to 45 M weights. The old model helps only from ε of tens of thousands to millions. |
| Is "the model answers wrongly" enough to call it forgotten? | No. Confidence, features and relearning must be compared with a retrained model. Refusal training ("I do not know") hides rather than removes. |
| What should a model know after forgetting? | What the remaining data still support: shared rules stay as long as one supporting example remains, individual facts go. |
| When is a tight certificate cheap? | When the part trained on private data is convex (a linear head on a frozen model): 10% of the data deleted in 100 requests at total ε = 1 with no loss of accuracy. |
| Alternative for language models | Keep the public model frozen and store private data in an exactly deletable memory (ε = 0). On real text it matches or beats a retrained adapter when few examples are available. |

Details, including results that contradicted our own predictions, are in [`FINDINGS.md`](docs/FINDINGS.md)
(Findings 1-102), [`SYNTHESIS.md`](docs/SYNTHESIS.md) and [`SYNTHESIS_LM_EN.md`](docs/SYNTHESIS_LM_EN.md).
Proofs are in [`PROOFS.md`](docs/PROOFS.md).

## Layout

| Path | Content |
|---|---|
| `image/` | Image experiments (`paper_algorithms_and_baselines.py`: the paper's algorithms and the baselines on MNIST, CIFAR-10/100) |
| `arithmetic/` | Modular-arithmetic and permutation experiments |
| `eps_sweep/` | Sweep of the guarantee parameter: at which eps the certified method keeps the old model |
| `cuframe/` | Small library for the convex certificates |
| `lm/` | Language-model experiments used in the report: `adapter/` (unlearning inside LoRA adapters), `distance/` (distance to the retrained model), `head/` (convex head on a frozen model), `lib/` (shared code) |
| `analysis/` | Result tables and checks: `rounds/` and `summary/` (image experiments, report figures), `class_deletion/`, `arithmetic/`, `lm/`, `theory/` (numerical checks of the proofs) |
| `results/` | Raw results (`*.jsonl`), one folder per kernel under `<area>/<group>/` |
| `report/` | Report (LaTeX, Vietnamese) |
| `docs/` | Findings, proofs, syntheses; `LM_HYPOTHESES.md` (hypotheses written before each language-model round); `design/` (experiment designs with predictions fixed in advance) |

All scripts are run from the repository root.

## Reproducing

Tables are computed from the stored results and run on a laptop:

```sh
python3 analysis/lm/lm_round_tables.py r4              # unlearning methods compared on invented people (Finding 53)
python3 analysis/lm/lm_round_tables.py r5              # convex head on frozen Qwen at eps = 1 (Finding 54)
python3 analysis/arithmetic/hard_arithmetic_table.py   # arithmetic experiments (Finding 47)
```

The experiments themselves need a GPU; they were run on machines with two T4 cards, with the models and
data sets (Qwen2.5-Instruct 0.5B / 1.5B / 3B, CIFAR, MNIST, IMDB, Goodreads, News Category, Banking77,
MiniLM, BGE-small) taken from their public sources.

## Not included

The paper PDF, the authors' official code and pretrained ResNet-18 weights are not redistributed here;
take them from their original sources. Raw kernel logs are left out to keep the repository small.
`docs/FINDINGS.md` and `docs/LM_HYPOTHESES.md` also describe later language-model rounds (`r6.py` ... `r49.py`)
that are not part of the report; their scripts and results are not included.

## Method notes

Every comparison is made against a model retrained without the deleted data and against a second
retraining as noise floor. Predictions are written down before a round is run, and both confirmed and
failed predictions are recorded.
