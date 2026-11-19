# Scalar Type Gating (SαG)

Code for the article

> S. Moshfeghi, J. Jang, A. W. Smyth. *Scalar Type Gating: Lightweight Type-Aware Interaction
> Modelling for Trajectory Prediction in Heterogeneous Urban Traffic.* Submitted to
> Engineering Applications of Artificial Intelligence, 2026.

Scalar type gating adds type awareness to an attention-based interaction layer with one
learnable scalar per agent type: the aggregated neighbour message of an agent is multiplied by
the scalar of that agent's type before the residual update. This repository contains the model,
the eight interaction mechanisms compared in the article on a shared backbone, the adapters for
the two external baselines (HEAT and Trajectron++), and every script used to produce the
tables and figures.

## Contents

```
tsi/
  config.py              all hyper-parameters (one dataclass)
  data/                  dataset readers, preprocessing (resampling, splits, windows), loaders
  model/temporal.py      transformer encoder over the observed steps of one agent
  model/interaction.py   the interaction layer and its eight variants
  model/tsi.py           full model and multimodal decoder
  losses.py              winner-takes-all Laplace loss and metrics
  train.py, evaluate.py  one training run -> record.json; test metrics
  stats.py, report.py    paired tests, Holm correction, equivalence bounds, report tables
  density.py, injection.py, pertype.py, mixture_eval.py, topk_report.py, benchmark.py
                         the analyses reported in the article
  showcase.py, sind_calib.py, schematic.py, qualitative.py
                         qualitative figures
  external/              adapters for HEAT and Trajectron++, their (MIT-licensed) source code,
                         and PATCHES.md, which lists every change made to that code
scripts_*.py             command-line entry points (see below)
tests/                   unit tests on synthetic data
tools/                   helpers for checking runs and comparing code copies
```

Interaction mechanisms (`--arms`):

| name | how the agent type enters the interaction layer |
|---|---|
| `sag` | receiver gate, one scalar per agent type (proposed) |
| `shared` | one gate for all types |
| `fixed` | no gate |
| `pairwise` | attention weights scaled by the product of receiver and sender scalars |
| `typefeat` | one-hot receiver and sender types appended to the edge features |
| `edgetyped` | separate key and value projections per ordered type pair (HEAT-style) |
| `nodetyped` | separate query projection per receiver type and key/value per sender type (HGT-style) |
| `none` | no interaction (messages set to zero) |

All variants share the temporal encoder, neighbour selection, edge features, decoder, loss and
training procedure.

## Installation

```
pip install -r requirements.txt
```

The experiments were run with Python 3.10 and PyTorch 2 on a single NVIDIA T1000 (8 GB).

## Data

The datasets are not distributed with this repository. Obtain them from their providers:

| dataset | source |
|---|---|
| COSMOS | https://huggingface.co/datasets/harrypotter1501/cosmos-trajectory |
| SinD | https://github.com/SOTIF-AVLab/SinD |
| Stanford Drone Dataset (SDD) | https://cvgl.stanford.edu/projects/uav_data/ |

Then build the windowed samples (8 observed and 12 predicted steps at 2.5 Hz):

```
python scripts_preprocess.py --dataset cosmos --download            --out data/processed/cosmos
python scripts_preprocess.py --dataset sdd    --raw data/raw/sdd    --out data/processed/sdd
python scripts_preprocess.py --dataset sind   --raw data/raw/SinD   --out data/processed/sind --split-mode time
```

COSMOS keeps the split of its providers, SDD is split by scene, and each SinD recording
(Tianjin, Chongqing, Changchun) is split into contiguous time blocks.

## Reproducing the results

Every command is resumable: finished runs are skipped. Each run writes `config.json` and
`record.json`; the reports read only these files.

**1. Main comparison** (eight mechanisms, ten seeds, 100 epochs, best validation checkpoint):

```
python scripts_run.py --data data/processed/<ds> --dataset <ds> --seeds 0 1 2 3 4 5 6 7 8 9 --patience 1000 \
    --arms sag shared fixed pairwise edgetyped nodetyped typefeat none
```

for `<ds>` in `sind`, `cosmos`, `sdd`. `--patience 1000` disables early stopping, as in the article.

**2. Additional SαG runs**

```
# single-output model (compared with HEAT)
python scripts_run.py --data data/processed/<ds> --dataset <ds> --arms sag --n-modes 1 --seeds 0 ... 9 --patience 1000 --out runs_k1
# training lengths of the baselines
python scripts_run.py ... --arms sag --n-modes 1 --max-epochs 12 --out runs_k1_e12
python scripts_run.py ... --arms sag             --max-epochs 20 --out runs_e20
# number of neighbours (SinD and COSMOS, five seeds)
python scripts_run.py ... --arms sag --topk 4  --seeds 0 1 2 3 4 --out runs_k4
python scripts_run.py ... --arms sag --topk 16 --seeds 0 1 2 3 4 --out runs_k16
```

**3. External baselines** (official code with the authors' settings; see `tsi/external/PATCHES.md`):

```
python scripts_external.py --method heat       --datasets sind cosmos sdd --seeds 0 1 2 3 4 5 6 7 8 9 --max-nodes 150
python scripts_external.py --method trajectron --datasets sind cosmos sdd --seeds 0 1 2
python scripts_external.py --method trajectron --datasets sind --seeds 0 1 2 --epochs 40 --out runs_ext_40
```

**4. Tables and analyses**

| result in the article | command |
|---|---|
| accuracy of the eight mechanisms; paired comparisons; learned coefficients; benefit by agent type; within-model reliance | `python scripts_report.py --runs runs --datasets sind cosmos sdd` |
| agreement of readouts with reliance (injected message norm) | `python scripts_injection.py --runs runs --datasets sind cosmos sdd` |
| benefit by traffic density | `python scripts_density.py --runs runs --datasets sind cosmos sdd` |
| number of neighbours | `python scripts_topk_report.py --datasets sind cosmos` |
| comparison with HEAT and Trajectron++ | `python scripts_external_report.py --runs runs --runs-ext runs_ext --runs-k1 runs_k1` |
| same training length as the baselines | the same command with `--runs runs_e20` and `--runs-k1 runs_k1_e12` |
| mixture-mean diagnostic | `python scripts_mixture.py --datasets sind cosmos sdd` |
| error by agent type | `python scripts_pertype.py --runs runs --runs-k1 runs_k1 --runs-ext runs_ext --datasets sind cosmos sdd` |
| inference time, memory, training time | `python scripts_benchmark.py --datasets sind cosmos sdd` |

Reports are written to `runs/_report/`.

**5. Qualitative figures**

```
# examples on scene imagery (COSMOS, SDD); the selection rule and base rates are written next to each figure
python scripts_showcase.py --datasets cosmos --bg-cosmos <cosmos image> --panels 4 --strict
python scripts_showcase.py --datasets sdd --sdd-root <SDD folder> --panels 4 --strict
# schematic examples of turning movements (SinD); no imagery needed
python scripts_schematic.py --datasets sind --turning 30 --tag turning
```

The external models shown in the figures must be saved first
(`python scripts_external.py --method heat --datasets <ds> --seeds 0 --max-nodes 150 --refit`, and likewise for
`trajectron`).

## Statistical procedure

Variants of the shared backbone are compared with paired t-tests over the ten seeds; the 42
comparisons of SαG with the alternatives are corrected with the Holm procedure, and an
equivalence bound (90 % confidence interval) is reported for each. External methods are
compared with Welch tests. See `tsi/stats.py`.

## Tests

```
python tests/make_synthetic_sdd.py
python tests/test_units.py
```

## Third-party code

`tsi/external/heat` and `tsi/external/trajectron_pp` contain code from
[MATP-with-HEAT](https://github.com/Xiaoyu006/MATP-with-HEAT) and
[Trajectron++](https://github.com/StanfordASL/Trajectron-plus-plus), each under the MIT licence
included in its directory. Only compatibility changes were made; they are listed, with the
commit of each source repository, in `tsi/external/PATCHES.md`. Please cite the original
articles when using these baselines.

## Citation

See `CITATION.cff`. The full reference will be added on publication.

## Licence

MIT (see `LICENSE`).
