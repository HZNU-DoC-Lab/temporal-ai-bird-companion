# Temporal AI Birds: task structure and temporal dynamics

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat)](#getting-started)
[![Release](https://img.shields.io/badge/release-v0.1.3-286090?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/tag/v0.1.3)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-007C83?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion)
[![Stars](https://img.shields.io/github/stars/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/stargazers)
[![Forks](https://img.shields.io/github/forks/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/forks)

[中文](README.zh-CN.md) · [Main findings](#main-findings) · [Getting started](#getting-started) · [Figures and analyses](#figures-and-analyses) · [Reproduction scope](#reproduction-scope) · [Data availability](#data-availability)

**Manuscript** · *Task structure predicts temporal dynamics in artificial networks with limited transfer to neural recordings*

## Overview

Does it take people the same time to reproduce 2.4 seconds in one interval as in three? In a network trained to keep time, can the number of required responses and the probability of a cue help us predict how activity unfolds?

We predicted six features of network activity from trial duration and interval pattern, then added the target response count and cue probability. On held-out timing tasks, mean absolute error fell by **21.02%** in GRUs and **26.17%** in LSTMs.

We also tested how well relationships learned from artificial networks transferred to neural recordings. For this comparison we used a Gaussian process model selected earlier on 575 networks. It made larger errors than a mean baseline on both macaque and human recordings.

## Main findings

**Reading Figure 2** · Compare the change in prediction error for each of the six features after adding the two task demands, then compare GRUs with LSTMs. Figure 2 measures how well we predicted network activity. Figure 4 shows how long people took to reproduce the intervals.

[![Figure 2](figures/main/Figure_2.png)](docs/paper_figures/README.md)

**Source data** · [Figure 2 · Errors by feature](data/aggregates/figures/data/metric-errors.csv) · [Results by architecture and fold](data/reference/main.csv) · [Cross-system predictions](data/reference/biological.csv)

We held out groups of equivalent tasks together and tested each architecture separately. We then compared the network results with human behaviour and neural recordings.

| Question | Comparison | Findings and scope |
| --- | --- | --- |
| Do task demands help predict activity on new tasks? | Of 4,262 GRU and LSTM models evaluated, 4,160 had complete five-seed coverage. We fitted ridge regression across both architectures, held equivalent tasks out together and scored each architecture separately. | Standardised mean absolute error fell from 0.5013 to 0.3959 across 367 GRU task groups and from 0.6373 to 0.4705 across 374 LSTM groups. Error fell in all five folds for both architectures. |
| Which features became easier to predict? | We compared the six activity features separately and also examined task groups with no detected responses. | Whole-trial sequentiality showed the largest gains. Error fell by 56.18% in GRUs and 50.74% in LSTMs. GRU boundary convergence error rose by 30.00%. The overall gain persisted in groups without detected responses. |
| Does the gain extend to other architectures? | We fitted separate predictors for each architecture on 12 representative conditions, including rate RNNs and a causal temporal convolutional network (TCN). | Error rose by 0.53% for rate RNNs across five seeds. It fell by 23.39% for the TCN, evaluated only at seed 0. |
| Does splitting an interval change human timing? | Twenty-three people reproduced one or three intervals with matched totals of 1.6, 2.4 and 3.6 seconds. We also examined magnetoencephalography (MEG) in 20 people. | Reproducing three intervals took an extra 249, 369 and 430 ms on average, respectively. The original MEG differences did not survive Holm correction. After ICA, the duration-adjusted endpoint difference at 1.6 s survived Holm correction across 144 tests under both gradiometer settings. The unadjusted contrasts did not. |
| Do predictions transfer to neural recordings? | We compared a frozen Gaussian process mapping selected on an earlier set of 575 models with a mean baseline. We evaluated this mapping separately from the main ridge analysis. | Error exceeded the mean baseline by 3.29% in macaque dorsomedial frontal cortex (DMFC) and 13.63% in human EEG from 15 people. Exploratory EEG and MEG recalibration gave little consistent advantage. |

The study also reports 128 GRU/LSTM control positions, 432 simple mechanisms, 240 representative rate-network perturbations and complementary animal analyses. See the [study results by stage](docs/manuscript/RESULTS.md) and [figure-to-result map](docs/results-map.md) for denominators, effect sizes and uncertainty.

[Study details and supplementary results](docs/analysis-guide.md)

### Sensitivity analyses

Among the eight tasks with detectable responses at 100 ms, seven showed increased sequentiality at 120 ms. The mean increase was 0.009 while detection fell by 14.95 percentage points. The MEG comparisons remained inconclusive after correction at 3, 4 and 5 pT. At 5 pT the calibrated model beat all shuffles in the available sample, but 104 shuffles performed better in the same 12 participants across thresholds.

[Methods and 20 sensitivity CSV files](docs/sensitivity.md) · [Task contrasts](data/sensitivity/rate_tasks.csv) · [MEG coverage](data/sensitivity/meg_counts.csv) · [Permutation tests](data/sensitivity/permutation.csv)

[ICA analysis](docs/sensitivity.md#post-hoc-ica-sensitivity-in-supplementary-note-5) · [Code](scripts/meg_ica.py) · [Predictions](data/sensitivity/ica_H2_comparison.csv) · [Endpoint contrasts](data/sensitivity/ica_H3_comparison.csv)

At 1.6 s the estimated differences remained positive in all 40 refits. Only three people per setting took no extra time for three intervals. [All 144 comparisons](data/sensitivity/meg_holm144.csv) · [Leave-one-participant-out summary](data/sensitivity/ica_loo.csv)

## Getting started

### Environment and commands

From the repository root, use a clean Python 3.12 environment. Run the archive check and recalculate the public statistics.

~~~bash
python -m pip install -r requirements.txt
python run.py verify
python run.py statistics
~~~

### Expected output

The commands check the file manifest and report results for 140 plotting tables and 32 original panels. The 22 sensitivity tables include group-level shuffle errors and frozen model forecasts. Each run prints its directory under `outputs/`. The statistics command [replays the 1,000 task shuffles for Figure 1h](src/temporal_ai_birds/analysis/task_shuffles.py) and writes the errors and summary to `outputs/shuffles/` inside that run directory.

### Redraw the manuscript figures

For Python plots, use a separate environment with the figure dependencies. On Windows replace `.venv-fig/bin/python` with `.venv-fig/Scripts/python.exe`.

~~~bash
python -m venv .venv-fig
.venv-fig/bin/python -m pip install -r configs/requirements-figures.txt
python run.py figures --figure-python .venv-fig/bin/python
~~~

Find the 5 main and 4 supplementary figures in `visualization/build-statistics/` inside the printed directory. Figure 1 starts at panel b because panel a needs separate permission.

To run all three steps together, use `python run.py reproduce --figure-python .venv-fig/bin/python`. See the [command guide](docs/runtime.md) for the original workflows.

## Figures and analyses

| Figure | Analysis | Source data | Code |
| --- | --- | --- | --- |
| [Figure 1b–h](figures/main/Figure_1b-h.png) | Prediction on held-out tasks | [Panel data](docs/figure-inputs.md#figure-1) | [Plot script](src/temporal_ai_birds/visualization/redraw.py) |
| [Figure 2](figures/main/Figure_2.png) | Errors across six activity features | [Panel data](docs/figure-inputs.md#figure-2) | [Plot script](src/temporal_ai_birds/visualization/redraw.py) |
| [Figure 3](figures/main/Figure_3.png) | Architecture and task effects | [Panel data](docs/figure-inputs.md#figure-3) | [Plot script](src/temporal_ai_birds/visualization/redraw.py) |
| [Figure 4](figures/main/Figure_4.png) | Interval reproduction and MEG responses | [Panel data](docs/figure-inputs.md#figure-4) | [Plot script](src/temporal_ai_birds/visualization/redraw.py) |
| [Figure 5](figures/main/Figure_5.png) | Neural prediction and calibration | [Panel data](docs/figure-inputs.md#figure-5) | [Plot script](src/temporal_ai_birds/visualization/redraw.py) |
| [Figure S1](figures/supplementary/Supplementary_Figure_1.png) | Training and detection controls | [Panel data](docs/figure-inputs.md#figure-s1) | [Plot script](src/temporal_ai_birds/visualization/redraw.py) |
| [Figure S2](figures/supplementary/Supplementary_Figure_2.png) | Trial timing and interventions | [Panel data](docs/figure-inputs.md#figure-s2) | [Plot script](src/temporal_ai_birds/visualization/redraw.py) |
| [Figure S3](figures/supplementary/Supplementary_Figure_3.png) | Behavioural and MEG contrasts | [Panel data](docs/figure-inputs.md#figure-s3) | [Plot script](src/temporal_ai_birds/visualization/redraw.py) |
| [Figure S4](figures/supplementary/Supplementary_Figure_4.png) | Timing across animal systems | [Panel data](docs/figure-inputs.md#figure-s4) | [Plot script](src/temporal_ai_birds/visualization/redraw.py) |

[Sensitivity checks and transfer](docs/methods.md#sensitivity-checks-and-transfer)

## Reproduction scope

| Reproduction task | Included materials | Additional requirements |
| --- | --- | --- |
| L1 · Redraw figures | [Panel tables](data/panels) · [Plotting code](src/temporal_ai_birds/visualization/build.py) | Python plotting environment and separate permission for Fig. 1a |
| L2 · Check statistics | [Task prediction and cross-system comparisons](docs/analysis-guide.md) | Reconstruct 19,968 prediction errors. New model fits require the original inputs. |
| L3 · Rerun experiments | [Methods and input requirements](docs/data-availability.md) | Original recordings, task definitions and model checkpoints |

[Detailed methods, results and limitations](docs/analysis-guide.md)

[Statistical replay and input requirements](docs/analysis-reproduction.md) · The main grid is refitted from released features. The original Gaussian process fits for Figure 5 require external inputs.

## Repository structure

| Path | Contents |
| --- | --- |
| [run.py](run.py) | Command line |
| [configs](configs) | Commands, dependencies and original paths |
| [src/temporal_ai_birds](src/temporal_ai_birds) | Research and plotting code |
| [scripts](scripts) | Workflow utilities |
| [data/aggregates](data/aggregates) | Aggregate inputs |
| [data/panels](data/panels) | Figure tables and panel index |
| [data/reference](data/reference) | Reference results |
| [figures/main](figures/main) | Main figures |
| [figures/supplementary](figures/supplementary) | Supplementary figures |
| [figures/analysis](figures/analysis) | Additional plots |
| [tests](tests) | Software checks |
| [docs](docs) | Methods and reproduction guides |

## Data availability

We provide 194 CSV files for the analyses and plots, along with 99 figure files. The [recording guide](docs/DATA_SOURCES.md) links to the original macaque and human datasets. The [separately licensed illustration](docs/third-party-notices.md) in Fig. 1a is omitted.

[Download Source Data](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/download/v0.1.3/plotting-data.zip) · [Download figures](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/download/v0.1.3/figures.zip) · [Data sources and terms](docs/data-availability.md) · [All downloads](DOWNLOADS.md)

## Citation

For the software, cite HZNU-DoC-Lab, [v0.1.3](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/tag/v0.1.3), using [CITATION.cff](CITATION.cff). When using the recordings, also cite the [original studies and data releases](docs/DATA_SOURCES.md).

First release · 2026-12-21 UTC

## License

The authors’ code is available under the [MIT License](LICENSE). Their original aggregate data and figures are available under [CC BY 4.0](data/LICENSE.md). Third-party data, models and other materials retain their original terms.

## Contact

For questions about reproduction, please open an [issue](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/issues) with the software version, command, relevant figure or analysis and observed output. Please omit personal data and restricted materials.
