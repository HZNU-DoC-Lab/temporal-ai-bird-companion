# Statistical methods

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../methods.md) · [Figures and analyses](../results-map.md) · [Reproduction guide](../reproduction.md) · [Data sources](../data-availability.md) · [Downloads](../../DOWNLOADS.md)

[Results](../../README.md) · [Data dictionary](../DATA.md) · [Run locally](../reproducibility/README.md) · [Manuscript figures](../paper_figures/README.md)

## Unit of analysis

An artificial model belongs to a task cell, architecture and seed. A trial contains one or more expected responses. Each model contributes 32 trials at each of five tempos. Zero detections enter the denominator and leave conditional timing error undefined. Conditional absolute error is averaged within models before averaging available model means. A complete trial requires all requested events. Neither a training completion nor a single detected event establishes behavioural mastery.

For the primary grid, group template variants that reduce to the same task under one effective condition. Average prediction errors within each group and then give groups equal weight. The primary cohort uses five seeds per eligible architecture and cell. The 4,262 models cover 431 and 430 nominal cells respectively. There are 367 and 374 effective groups in the two complete-seed analyses. Model counts, task counts and trial counts answer different questions.

## Held-out errors

For the representative comparisons use 12 homogeneous cells, formed by the Cartesian product of event counts {1, 4}, cue probabilities {0, 1} and base intervals {0.627, 1.312, 2.744} seconds. Group seeds before fitting. All observations from an effective condition stay in the same outer fold. The actual duration includes calibration, target intervals and the trailing window. Realized durations may differ across architectures. Matching the seed index does not force the same input stream.

The baseline uses log duration with its square and template controls. The demand specification adds log count and cue probability, quadratic terms and pairwise products. The ridge penalty is chosen within each training fold over 0.01, 0.1, 1, 10 and 100. Feature and outcome scales come from the training fold alone. For each feature compute the absolute held-out residual divided by the training standard deviation. Average the six errors within each task before comparing tasks.

P0 uses these two specifications. P1 adds the same three covariates to both. They are any detection, fraction of target events detected and normalised absolute timing error multiplied by hit fraction. For zero detections only the latter error sum per expected event is zero. Conditional error remains missing. The estimand is 100 × (1 − augmented MAE / baseline MAE), and the reported difference is augmented minus baseline. Fold ranges describe sensitivity to the split.

For a supported block, every architecture must have a detection and both hit fraction and normalised error must fall inside the corresponding intersection of empirical architecture ranges. A supported five-seed cell requires all five blocks. Matched generalisation across several such cells is not estimable. The adjusted analysis is a development sensitivity check. Behaviour may itself depend on architecture.

## Biological analyses

The GP was selected on artificial model data and frozen before exploratory public-data scoring. The six-index comparison retains all features and uses the mean, duration and shuffled prediction references. The archived four-index work uses a different feature definition and different samples. DMFC contributes one recording with seven contexts. The EEG participant bootstrap resamples individuals. The reported shuffle quantiles are empirical 2.5th and 97.5th percentiles. Counts at or below the observed error describe the null distribution and are not corrected significance claims.

HVC and RA correlations compare aligned, reversed and shifted segments within a recording. For the continuous tapping analysis, continuation minus synchronisation is measured in milliseconds. Resampling groups of identical event clocks describes uncertainty under that grouping. It cannot resolve animal-level dependence. For mouse protocols, contrasts are paired within session and summarised by animal. The original hierarchical bootstrap uses 2,000 resamples. Late-trial restriction conditions on post-intervention behaviour. No joint estimate pools the two interventions.

Rate perturbations compare each multiplier with the same model at 1.0. The 60 models yield 240 paired changes. The hit fraction is averaged within cell and then across cells. Those manipulations do not calibrate an optogenetic dose.

## Interpretation

This release reports the complete set of planned directions for the included analyses. Original descriptive fold ranges, leave-one-condition-out ranges and protocol-specific intervals are labelled separately. No additional hypothesis test, multiplicity threshold, tuning or scoring of protected observations was introduced for this repository.
