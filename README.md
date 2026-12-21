# Temporal AI Birds: task structure and temporal dynamics

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat)](#getting-started)
[![Release](https://img.shields.io/github/v/release/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases)
[![License](https://img.shields.io/badge/license-MIT-22863a?style=flat)](LICENSE)
[![Repository size](https://img.shields.io/github/repo-size/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion)
[![Stars](https://img.shields.io/github/stars/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/stargazers)
[![Forks](https://img.shields.io/github/forks/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/forks)

[Chinese](README.zh-CN.md) · [Reproduction](docs/reproduction.md) · [Methods](docs/methods.md) · [Data](docs/data-availability.md) · [Manuscript figures](paper_figures/README.md)

This repository contains code and supporting materials for the following manuscript.

**Task structure predicts temporal dynamics in artificial networks with limited transfer to neural recordings**

[Temporal AI Birds Research Team, HZNU-DoC-Lab](CITATION.cff)

## Overview

We tested whether response count and cue probability predict temporal dynamics beyond trial duration and interval structure. These features improved predictions for GRUs and LSTMs. The same mapping performed worse than a mean baseline on neural recordings.

We trained GRUs and LSTMs across a timing-task grid, compared representative rate RNNs and a causal TCN, and examined timing-related geometry in existing human and animal recordings.

The primary analysis uses 4,160 networks with complete five-seed coverage, from 4,262 evaluated GRU/LSTM models. Equivalent task conditions are held out together. The pooled ridge predictor is evaluated separately within each architecture. Representative comparisons cover 12 conditions; the recurrent families use five seeds and the TCN uses seed 0.

[![Figure 2](paper_figures/Figure_2.png)](paper_figures/README.md)

**Figure 2.** Model predictions across timing tasks.

## Main findings

- Adding target count and cue probability lowered the standardised held-out MAE by **21.02%** in GRUs and **26.17%** in LSTMs relative to the duration-and-template baseline. The largest feature-specific gains concerned whole-trial sequentiality (56.18% and 50.74%).
- The gain persisted in groups without detected responses. Across the representative conditions, the first-seed TCN gained **23.39%**, while the five-seed rate RNN estimate was −0.53%.
- Frozen biological predictions had higher error than the mean baseline in macaque DMFC (+3.29%) and 15-person human EEG (+13.63%). Exploratory EEG and MEG recalibration provided little consistent predictive advantage.
- At matched target totals, reproducing three intervals increased mean human reproduction time by 249, 369 and 430 ms. MEG neural differences did not survive Holm correction.

The study also reports 128 GRU/LSTM control positions, 432 simple mechanisms, 240 representative rate-network perturbations and complementary animal analyses. See the [study results by stage](manuscript/RESULTS.md) and [figure-to-result map](docs/results-map.md) for denominators, effect sizes and uncertainty.

## Getting started

### Environment and commands

Use Python 3.12 from a clean checkout.

```bash
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/reproduce.py --review-dir outputs/review
```

### Expected outputs

The CPU workflow verifies the released tables, recomputes grouped statistics and representative ridge fits, and regenerates the archival statistical-review figures and PDFs. Outputs go under the ignored outputs directory; use a fresh review directory for each run.

### Reproduce the manuscript figure layout

```bash
python -m pip install -r visualization/requirements.txt
python visualization/build.py
```

The [manuscript visualization workflow](visualization/README.md) directly regenerates 59 quantitative panels for Figures 1b–h, 2–5 and S1–S4, plus 13 supplementary tables, from the [aggregate CSVs](visualization/source/index.csv). Outputs are written to the ignored `visualization/build-statistics/`.

## Figures and analyses

[Plotting workflow](reproducibility/PLOTTING.md) · [Statistical code](analysis.py)

[Analysis guide](paper_figures/README.md) · The manuscript images and the [archival atlas](reproducibility/PLOTTING.md) use different numbering. Figure 1a is not distributed.

| Figure or analysis | Figure, code or method | Source |
| --- | --- | --- |
| 1b-h | [Figure_1b-h.png](paper_figures/Figure_1b-h.png) | [primary.csv](data/figures/data/primary.csv) |
| 2 | [Figure_2.png](paper_figures/Figure_2.png) | [metric-errors.csv](data/figures/data/metric-errors.csv) |
| 3 | [Figure_3.png](paper_figures/Figure_3.png) | [predictions.csv](data/figures/data/predictions.csv) |
| 4 | [Figure_4.png](paper_figures/Figure_4.png) | [T15-times.csv](data/figures/review/tables/T15-times.csv) |
| 5 | [Figure_5.png](paper_figures/Figure_5.png) | [H2-decomposition.csv](data/figures/data/H2-decomposition.csv) |

## Reproduction scope

| Route | Included | Additional inputs |
| --- | --- | --- |
| Main grid and representative comparisons | Model summaries, held-out feature errors, matched predictors and checks | None for the tested aggregate workflow |
| Data figures and statistical atlas | 140 release plotting CSVs, 32 manuscript-layout aggregate CSVs, figure PNGs, archival exports and both plotting workflows | Figure 1a publication artwork permission |
| Recurrent and TCN methods | Selected original task, training, evaluation, geometry, mapping and calibration source and recorded settings | Compatible PyTorch environment, checkpoints, original numerical qualification records |
| Biological analysis | Aggregate summaries, published dataset references and selected method code | Original recordings, mapping data and source preprocessing environment |

See the [reproduction guide](docs/reproduction.md) for the executed checks and [method details](docs/methods.md).

## Repository structure

| Path | Contents |
| --- | --- |
| scripts/ | Public release verification and statistical reproduction commands |
| research/ | Grouped ridge and behavioural-covariate statistical implementation |
| data/ and results/ | Archived numerical inputs, plotting tables and reference results |
| paper_figures/ and visualization/ | Current manuscript data figures, redraw code and source-table map |
| publication/ and figures/ | Archival statistical-review figures, tables and redraw code |
| development/ | Selected original scientific method implementations |
| docs/ and reproducibility/ | Methods, data access, verification and reproduction instructions |

## Data availability

- [All 172 plotting and manuscript aggregate CSVs with indexes](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/download/v0.1.0/plotting-data.zip)
- [All 99 figure files](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/download/v0.1.0/figures.zip)
- [Individual CSV and figure files](DOWNLOADS.md)
- [Manuscript data figures and inputs](paper_figures/README.md)
- [Data availability and original recording archives](docs/data-availability.md)

## Citation

Use the software citation in [CITATION.cff](CITATION.cff) and the fixed [v0.1.0 release](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/tag/v0.1.0). Cite the original recording collections when using their data.

## License

The original project software is released under the [MIT License](LICENSE). Third-party recordings and artwork follow their respective terms. See [third-party notices](docs/third-party-notices.md).

## Contact

For questions about the code or results, [open an issue](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/issues). Include the version and the command you ran.
