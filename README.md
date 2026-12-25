# Certified unlearning for neural networks: verification and extensions

Kiểm chứng và mở rộng bài báo *Certified Unlearning for Neural Networks* (Koloskova et al., ICML 2025,
[arXiv:2506.06985](https://arxiv.org/abs/2506.06985)). Báo cáo tiếng Việt: [`baocao/main.pdf`](baocao/main.pdf).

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

Details, including results that contradicted our own predictions, are in [`FINDINGS.md`](FINDINGS.md)
(Findings 1-101), [`SYNTHESIS.md`](SYNTHESIS.md) and [`SYNTHESIS_LM_EN.md`](SYNTHESIS_LM_EN.md).
Proofs are in [`PROOFS.md`](PROOFS.md).

## Layout

| Path | Content |
|---|---|
| `kaggle/cu_exp.py` | Image experiments (MNIST, CIFAR-10/100): the paper's algorithms and the baselines |
| `gpu_arith2/`, `gpu_sweet/` | Modular-arithmetic and permutation experiments |
| `lmloop/` | Language-model experiments, one script per round (`r1.py` ... `r49.py`); `LOOP.md` holds the hypotheses written before each round |
| `analysis/` | Shared library for the language-model runs (`lm_people.py`), result tables (`lml_table.py` and others), figures, numerical checks of the proofs |
| `kaggle/` | Deployment to Kaggle GPU kernels and download of results |
| `results/` | Raw results, one folder per kernel (`*.jsonl`) |
| `baocao/` | Report (LaTeX, Vietnamese) |
| `DESIGN_*.md` | Experiment designs with predictions fixed in advance |

## Reproducing

Tables are computed from the stored results and run on a laptop:

```sh
python3 analysis/lml_table.py r40        # final test of the deletable memory (Finding 94)
python3 analysis/text_rule_baseline.py   # letter-group baseline, needs only numpy (Finding 88)
python3 analysis/ar2_table.py            # arithmetic experiments (Finding 47)
```

Experiments run on Kaggle kernels with two T4 GPUs. Deployment needs the Kaggle CLI (2.x) and two
environment variables:

```sh
export KAGGLE_ACCOUNTS=/path/to/accounts.txt   # one "username token" pair per line; keep it out of the repository
export KAGGLE_USERS="user1 user2"              # accounts to spread a grid over (only for kaggle/deploy_wave*.py)

# start round 40 on one account, two processes (one per GPU)
python3 lmloop/push.py r40.py cu-lml-r40 wave_r40.txt '[["user1", ["1.5", "3"], [[["1.5", [0, 1, 2]]], [["3", [0, 1, 2]]]]]]'
kaggle/pull_wave.sh wave_r40.txt               # status; downloads finished kernels into results/
```

Models and data are attached as Kaggle sources (Qwen2.5-Instruct 0.5B / 1.5B / 3B, CIFAR, MNIST, IMDB,
Goodreads, News Category, Banking77, MiniLM, BGE-small); see `lmloop/push.py` and `kaggle/deploy.py`.

## Not included

The paper PDF, the authors' official code and pretrained ResNet-18 weights are not redistributed here;
take them from their original sources. Raw kernel logs are left out to keep the repository small.

## Method notes

Every comparison is made against a model retrained without the deleted data and against a second
retraining as noise floor. Predictions are written down before a round is run, and both confirmed and
failed predictions are recorded.
