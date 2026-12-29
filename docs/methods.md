# Methods

[English](../README.md) · [中文](../README.zh-CN.md) · **Methods** · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

[Manuscript figures](paper_figures/README.md) · [Panel sources](../data/panels/index.csv)

See [statistical methods](research/METHODS.md) for the analysis units and [selected implementations](development/README.md) for the original research code.

## Timing tasks and models

The grid varies target count, cue probability, base interval and interval template. Trials start with three calibration pulses. The trial clock includes calibration, production and the trailing observation window. The recurrent models use 128 hidden units. The causal TCN uses a fixed 40-channel architecture with 11 residual blocks and a 4,095-sample receptive field. See the original [task and model components](../src/temporal_ai_birds/development/src/timing_geometry/simulation) and [TCN design](../src/temporal_ai_birds/development/tcn/design.json).

## Prediction and response measurements

The six activity features quantify rotation, closure, participation ratio, temporal scaling, whole-trial single-unit sequentiality and boundary convergence. The primary predictor pools observations from GRU and LSTM for fitting and holds out equivalent task groups together. The duration baseline includes quadratic log duration and interval-template indicators. Representative-condition analyses fit predictors separately by architecture. See [statistical methods](research/METHODS.md), [frozen ridge implementation](../src/temporal_ai_birds/analysis/frozen_ridge.py) and [behaviour-adjusted comparisons](../src/temporal_ai_birds/analysis/ability.py).

Response detection uses thresholded peaks and ordinal matching to requested target times. Conditional error is undefined for zero-detection trials. Rate perturbations reuse parent weights and change the model time constant.

## Biological analyses

The earlier frozen six-feature GP mapping and the exploratory four-feature recalibrations are separate analyses. Original data and sample roles are described in [source evidence](publication/EVIDENCE.md) and [data guide](DATA.md). Within-person MEG differences are evaluated using paired tests, duration-difference adjustment and Holm correction. Mouse comparisons preserve the experimental intervention and protocol-specific sample units.

[Results by stage](manuscript/RESULTS.md) · [Figure and results map](results-map.md).

## Sensitivity checks and transfer

[Figure 1h](figure-inputs.md#figure-1) compares the original task assignments with 1,000 shuffles. The [replay](../src/temporal_ai_birds/analysis/task_shuffles.py) fits the full predictor once per outer fold using the same training groups and inner penalty selection as the primary analysis. Within each test fold, it jointly shuffles target count and cue probability among groups with the same base interval and set of available templates (NumPy default RNG, seed 20261213). Both architectures share the reassignment. Realised duration, template indicators and fitted coefficients stay fixed. Each group contributes one mean error per architecture after averaging features and nominal variants.

The panel includes all groups. The movable subset includes groups with at least one exchange partner. The script compares both summaries against [the archived table](../data/panels/F1_shuffle.csv) after computing the errors. In LSTMs the shuffled median (0.598) lay between the intact error (0.471) and the duration-and-template baseline (0.637).

[Figures 3h](figure-inputs.md#figure-3) and [S2d](figure-inputs.md#figure-s2) use the change_sequentiality and change_rotationality columns of [F4_cells.csv](../data/panels/F4_cells.csv), respectively. The [aggregation step](../src/temporal_ai_birds/visualization/make_sources.py#L111) joins [model evaluations](../data/aggregates/models.tsv) with [parent-level changes](../data/aggregates/rate-tau.tsv) by model and time constant multiplier. The [Figure 3h check](../src/check_sensitivity.py#L16) selects a multiplier of 1.2 (120 ms), averages five parent changes per task and then weights the 12 tasks equally. Excluding the uncued four-target task at 1.312 s reduced the mean change in sequentiality from 0.01795 to 0.00726. This sensitivity analysis leaves the plotted sample unchanged.

Cross-architecture transfer excluded both the test architecture and the test tasks from fitting. The causal TCN had 11 residual blocks with kernel size 3 and dilations doubling from 1 to 1,024. The comparison used one seed for all four architectures and five seeds for the recurrent models.

## Interval production EEG

Figures 5b and 5d use the six-feature Gaussian process and the EEG15 rows of [F6_GP.csv](../data/panels/F6_GP.csv). The source study recruited 49 controls. [OpenNeuro ds004579](https://openneuro.org/datasets/ds004579) contains recordings from 45 controls and 94 participants with Parkinson’s disease. Only controls entered this analysis.

| Step | Controls retained | Basis for the count |
| --- | ---: | --- |
| Available control recordings | 45 | The recruitment and archive counts differ by four. |
| EEG quality control | 31 | More than 10% of scalp channels were bad for 7 controls. Interpolation failed for 2 others. For 5 others, no trial survived artefact rejection. |
| Coverage of both target durations | 15 | 8 controls had usable trials at only one duration. A further 8 had too few trials to form independent fitting and evaluation sets. |

We rejected an epoch if the peak-to-peak amplitude exceeded 150 μV in any scalp channel. Each fitting set and each evaluation set required at least two independent trials at 3 s and two at 7 s per person. The 15 eligible controls contributed 463 trials altogether. The public tables contain aggregate errors. Repeating the exclusions requires the original recordings and preprocessing records.

The [exploratory ridge analysis](publication/frozen/diagnostics.md) used a separate eligibility check with 14 participants and 23 participant–duration combinations. The four-feature comparisons in Figures 5e and 5f used cueing EEG and timing MEG. Keep these analyses separate.
