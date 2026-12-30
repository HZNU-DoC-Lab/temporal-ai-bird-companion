# Study details and original commands

[Home](../README.md) · [Runtime paths](runtime.md)

Run the original commands below in the directory created by `python run.py prepare --out outputs/native`. The links open the corresponding files in this release.

## Main findings

**Reading Figure 2** · Compare the change in prediction error for each of the six features after adding the two task demands, then compare GRUs with LSTMs. Figure 2 measures how well we predicted network activity. Figure 4 shows how long people took to reproduce the intervals.

[![Figure 2](../figures/main/Figure_2.png)](paper_figures/README.md)

**Source data** · [Figure 2 · Errors by feature](../data/aggregates/figures/data/metric-errors.csv) · [Results by architecture and fold](../data/reference/main.csv) · [Cross-system predictions](../data/reference/biological.csv)

| Question | Comparison | Findings and scope |
| --- | --- | --- |
| Do task demands help predict activity on new tasks? | Of 4,262 GRU and LSTM models evaluated, 4,160 had complete five-seed coverage. We fitted ridge regression across both architectures, held equivalent tasks out together and scored each architecture separately. | Standardised mean absolute error fell from 0.5013 to 0.3959 across 367 GRU task groups and from 0.6373 to 0.4705 across 374 LSTM groups. Error fell in all five folds for both architectures. |
| Which features became easier to predict? | We compared the six activity features separately and also examined task groups with no detected responses. | Whole-trial sequentiality showed the largest gains. Error fell by 56.18% in GRUs and 50.74% in LSTMs. GRU boundary convergence error rose by 30.00%. The overall gain persisted in groups without detected responses. |
| Does the gain extend to other architectures? | We fitted separate predictors for each architecture on 12 representative conditions, including rate RNNs and a causal temporal convolutional network (TCN). | Error rose by 0.53% for rate RNNs across five seeds. It fell by 23.39% for the TCN, evaluated only at seed 0. |
| Does splitting an interval change human timing? | Twenty-three people reproduced one or three intervals with matched totals of 1.6, 2.4 and 3.6 seconds. We also examined magnetoencephalography (MEG) in 20 people. | Reproducing three intervals took an extra 249, 369 and 430 ms on average, respectively. The original MEG differences did not survive Holm correction. After ICA, the duration-adjusted endpoint difference at 1.6 s survived correction under both gradiometer settings. |
| Do predictions transfer to neural recordings? | We compared a frozen Gaussian process mapping selected on an earlier set of 575 models with a mean baseline. We evaluated this mapping separately from the main ridge analysis. | Error exceeded the mean baseline by 3.29% in macaque dorsomedial frontal cortex (DMFC) and 13.63% in human EEG from 15 people. Exploratory EEG and MEG recalibration gave little consistent advantage. |

The study also reports 128 GRU/LSTM control positions, 432 simple mechanisms, 240 representative rate-network perturbations and complementary animal analyses. See the [study results by stage](manuscript/RESULTS.md) and [figure-to-result map](results-map.md) for denominators, effect sizes and uncertainty.

## Getting started

### Environment and commands

Run the following commands from the repository root in a fresh Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/reproduce.py --review-dir outputs/review
```

### Expected output

The CPU workflow verifies the released tables, recomputes grouped statistics and representative ridge fits, and regenerates the statistical review figures and PDFs. The example writes to [outputs/review/](../scripts/reproduce.py). Choose a fresh directory for `--review-dir` on each run.

### Redraw the manuscript figures

The [manuscript visualization workflow](visualization/README.md) directly regenerates 59 quantitative panels for Figures 1b–h, 2–5 and S1–S4, plus 13 supplementary tables, from the [aggregate CSVs](../data/panels/index.csv). Outputs are written to the ignored [visualization/build-statistics/](../src/temporal_ai_birds/visualization/build.py).

```bash
python -m pip install -r visualization/requirements.txt
python visualization/build.py
```

## Figures and analyses

[Plotting workflow](reproducibility/PLOTTING.md) · [Statistical code](../src/temporal_ai_birds/analysis/analysis.py)

| Figure | Comparison | Findings and sources |
| --- | --- | --- |
| [Figure 1b–h](../figures/main/Figure_1b-h.png) | We compared two sets of predictors on held-out tasks. | Adding target count and cue probability lowered average error for both architectures. [Source data](../data/aggregates/figures/data/primary.csv) |
| [Figure 2](../figures/main/Figure_2.png) | We examined prediction errors for six features separately. | Whole-trial sequentiality showed the largest gain. [Source data](../data/aggregates/figures/data/metric-errors.csv) |
| [Figure 3](../figures/main/Figure_3.png) | We compared architectures on representative conditions. | Error fell for the TCN and rose slightly for the rate RNNs. [Source data](../data/aggregates/figures/data/predictions.csv) |
| [Figure 4](../figures/main/Figure_4.png) | We compared one and three intervals within each person. | Reproducing three intervals took longer on average at all three target durations. [Source data](../data/aggregates/figures/review/tables/T15-times.csv) |
| [Figure 5](../figures/main/Figure_5.png) | We compared the frozen Gaussian process model with the mean baseline on neural recordings. | The mean baseline produced smaller errors for both macaque and human data. [Source data](../data/aggregates/figures/data/H2-decomposition.csv) |

Figure 1a is unavailable. The [manuscript figures](paper_figures/README.md) and the [statistical atlas](reproducibility/PLOTTING.md) use different numbering.

## Reproduction scope

| Goal | Available materials | Additional requirements |
| --- | --- | --- |
| Main grid and representative comparisons | Model summaries, held-out feature errors, matched predictors and checks | None for the tested aggregate workflow |
| Data figures and statistical atlas | 140 release plotting CSVs, 32 manuscript-layout aggregate CSVs, figure PNGs, archival exports and both plotting workflows | Figure 1a publication artwork permission |
| Recurrent and TCN methods | Selected original task, training, evaluation, geometry, mapping and calibration source and recorded settings | Compatible PyTorch environment, checkpoints, original numerical qualification records |
| Biological analysis | Aggregate summaries, published dataset references and selected method code | Original recordings, mapping data and source preprocessing environment |
[Methods](methods.md) · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)
