# Sensitivity analyses and source tables

[Home](../README.md) · [Downloads](../DOWNLOADS.md) · [Dataset access](DATA_SOURCES.md)

## What changed

Version v0.1.3 adds an analysis of participant influence and a correction across preprocessing procedures. Version v0.1.2 added two post hoc ICA variants to the [v0.1.1 analyses](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/tag/v0.1.1). The original figures and the earlier releases remain unchanged.

### Post hoc ICA sensitivity in Supplementary Note 5

We used the same 20 participants and eight runs per participant in both variants. The [published study](https://doi.org/10.1016/j.isci.2025.114212) describes a 20,000 fT/cm gradiometer threshold. The [configuration](https://osf.io/p6m7s/) specifies 2,000 fT/cm. We reused one ICA solution per participant. The two settings retained 5,253 trials (code) and 5,468 (article), respectively, versus 5,719 in the original analysis. All participants contributed to every condition.

At 1.6 s, the three-minus-one endpoint distance estimated at equal reproduction time was 0.582 or 0.625 (Holm P = 0.00059 or 0.00571 across 24 comparisons per procedure). Neither unadjusted comparison survived correction. At 2.4 s the article setting gave P = 0.0379 within the 12 adjusted tests and 0.0792 across 24. These P values use separate corrections for each procedure. At 1.6 s only three people per ICA variant had a non-positive difference in response time. The number of presses also varied with interval count. Changes in filtering and epoch selection accompany ICA. These analyses share the same participants and do not independently replicate the effect.

Neither calibrated model beat the total-duration or mean baseline. Of the 1,000 calibrated shuffles, 118 and 164 had lower error than the model. In both variants all 1,000 uncalibrated shuffles had lower error than the frozen model.

| Table | Contents |
|---|---|
| [Counts](../data/sensitivity/ica_counts.csv) and [conditions](../data/sensitivity/ica_conditions.csv) | Sample coverage by branch, interval count and target duration in seconds |
| [Components](../data/sensitivity/ica_component_summary.csv) and [trial exclusions](../data/sensitivity/ica_exclusions.csv) | Summary across participants and mutually exclusive reasons by original trial eligibility. The components are the union of ocular and cardiac selections. |
| [Predictions](../data/sensitivity/ica_H2_comparison.csv) and [shuffle errors](../data/sensitivity/ica_draws.csv) | Group MAE, AI minus baseline differences, bootstrap intervals and all 4,000 group-level shuffle errors |
| [Trajectory comparisons](../data/sensitivity/ica_H3_comparison.csv) | Paired differences, duration-adjusted HC3 intercepts, pointwise intervals and Holm corrections |

SSS50 denotes the original analysis. ICA10 and ICA10_paper use the code and article settings, respectively. Run `python -B run.py statistics` to check the group summaries and recompute Holm corrections and shuffle counts. The original figures and tables retain the SSS50 results.

#### Replay with local inputs

### Combined correction and participant influence

Run `python -B run.py statistics` from the repository root. The [combined table](../data/sensitivity/meg_holm144.csv) is recomputed from unadjusted two-sided P values in [four magnetometer thresholds](../data/sensitivity/meg_H3_comparison.csv) and [two ICA variants](../data/sensitivity/ica_H3_comparison.csv). The duplicate 50 pT reference is checked and counted once. Each procedure contributes three durations, four features and two tests. The two duration-adjusted endpoint contrasts at 1.6 s passed Holm correction across all 144 tests (P = 0.00352 and 0.0340). All paired contrasts without adjustment for reproduction time fell short.

The [deletion summary](../data/sensitivity/ica_loo.csv) reports one row per ICA setting. The public statistics command checks summary consistency. To refit the regressions, use either command for the local ICA panels or recordings below. For each setting, omit each of the 20 paired observations once. Regress three-minus-one endpoint distance on the corresponding difference in reproduction time. Estimate the intercept and a pointwise two-sided 95% interval using HC3 standard errors and 17 degrees of freedom. The refits are influence diagnostics outside the full-sample Holm family. No participant identifiers or individual estimates are included.

The intercepts ranged from 0.513 to 0.620 at 2,000 fT/cm and 0.560 to 0.722 at 20,000 fT/cm. All pointwise intervals excluded zero. The columns low_min and high_max give the extreme interval bounds across refits. The signed shift uses the refit with the largest absolute change from the full estimate. The nonpositive counts refer to participants whose three-interval response took no extra time, before and after that omission.

Use [meg_ica.py](../scripts/meg_ica.py) with the same run list and sidecars described below. Use the original acquisition environment for raw data (MNE 1.9.0 and python-picard 0.8.1). Pin BLAS threads to one. Set the output and temporary paths to private locations. Alternatively, supply a directory with ICA10/geometry.tsv and ICA10_paper/geometry.tsv, using the same panel columns described below. Each file has 120 complete rows and positive measured durations.

```bash
python -B scripts/meg_ica.py --runs runs.txt --out outputs/ica-recordings
python -B scripts/meg_ica.py --panels local-panels --out outputs/ica-panels
```

We used the original channel annotations and static SSS with run 01 as reference. We applied notches at 50, 100 and 150 Hz, low-pass filtering at 160 Hz and resampling to 250 Hz. We fitted Picard ICA to retention-locked epochs (−5 to +10 s) high-pass filtered at 1 Hz with a 50 pT fit rejection threshold. Parameters include 99.9% variance, decimation by four, seed 42, up to 1,500 iterations and five initial FastICA iterations. The [pipeline defaults](https://github.com/mne-tools/mne-bids-pipeline/blob/v1.7.0/mne_bids_pipeline/_config.py) supplied algorithm and seed. ECG CTPS and EOG z thresholds were 0.1 and 4. After applying ICA to the signal without the fitting high-pass filter, we screened the whole epoch at 10 pT plus the corresponding gradiometer threshold. The full button-press window had to fit inside the epoch. Trials with ambiguous retention markers were excluded by trial key. We reused the response-window geometry, calibration and tests described below.

The release replay used both original local panels and compared group statistics and shuffle errors at absolute tolerance 1e-9. We did not run the entire raw recording workflow again during packaging. Individual observations, ICA solutions and recordings stay local.

### Figure 1h and Figure 3g,h

Run `python -B run.py statistics` after installing the [requirements](../requirements.txt). In the printed run directory, see `outputs/sensitivity/` and `outputs/shuffles/`. [Analysis code](../src/temporal_ai_birds/analysis/sensitivity.py).

- [Permutation test](../data/sensitivity/permutation.csv). For each gated architecture, count shuffled errors at or below the original error among the 1,000 [joint task shuffles](../src/temporal_ai_birds/analysis/task_shuffles.py), using all effective groups. The one-sided P value is (count + 1) / (draws + 1). Both counts were zero, giving 1/1,001 each.
- [Task-level changes](../data/sensitivity/rate_tasks.csv) and [group means](../data/sensitivity/rate_summary.csv). In this post hoc comparison, match all five seeds within task between 100 and 120 ms. Include a task if any of the five models detected a response at 100 ms. Retain all five models in its mean and weight each task equally. Sequentiality rose in seven of eight tasks (mean change +0.00914). Detection fell by 14.95 percentage points. The corresponding changes across all 12 tasks were +0.01795 and −9.97 points. Detection columns are fractions, and changes ending in _pp are percentage points.

### Supplementary Note 5

Across the available samples, no threshold gave a clear advantage over total duration. At 5 pT the calibrated model beat all 1,000 shuffles but had higher error than the mean predictor. Among the same 12 people at all thresholds, 104 shuffles beat the model at 5 pT and total duration performed better. No within-person neural contrast survived Holm correction.

| Peak-to-peak threshold | Retained trials | Trials in eligible cells | People with eligible cells | People with all six cells |
| --- | ---: | ---: | ---: | ---: |
| 50 pT (original) | 5,719 | 5,719 | 20 | 20 |
| 3 pT | 2,338 | 2,212 | 18 | 12 |
| 4 pT | 4,583 | 4,583 | 20 | 20 |
| 5 pT | 5,483 | 5,483 | 20 | 20 |

The statistics command checks the following summaries, recounts the calibrated shuffle comparisons, recalculates Holm corrections from the raw P values and compares 50 pT with the earlier release tables. It writes `threshold_checks.csv`. Re-estimating calibration slopes, regression coefficients or participant bootstrap intervals requires local observations.

| Files | Unit and interpretation |
| --- | --- |
| [Coverage](../data/sensitivity/meg_counts.csv), [conditions](../data/sensitivity/meg_conditions.csv), [amplitude quantiles](../data/sensitivity/meg_peak_quantiles.csv) | Threshold in pT, interval count n and target total in seconds. Quantiles use all valid epochs with finite peak-to-peak measurements before rejection. |
| [Frozen forecasts](../data/sensitivity/meg_forecasts.csv) | Six model conditions with four feature columns. Each has scales, training means, total-duration, interval-duration and network predictions, and 1,000 matched shuffled predictions. Shuffle IDs match across conditions. |
| [Available sample](../data/sensitivity/meg_H2_comparison.csv), [common sample](../data/sensitivity/meg_complete_people.csv) | Absolute errors by predictor. Scale denotes leave-one-person-out calibration. Differences are model minus comparator with percentile intervals from 2,000 participant resamples. The common sample has 12 people with all six eligible cells at every threshold. |
| [Group shuffle errors](../data/sensitivity/meg_draws.csv), [independent check](../data/sensitivity/meg_shuffle_check.csv) | One row per cohort, threshold, calibration mode and shuffle. Lower error is better. Differences within 1e-12 count as ties. |
| [Available pairs](../data/sensitivity/meg_H3_comparison.csv), [common pairs](../data/sensitivity/meg_complete_H3.csv) | Three minus one interval, paired or duration-adjusted HC3 intercept. Here n is the pair count. dt is the difference in mean response time in seconds. Holm families comprise 12 tests per analysis or 24 combined within each sample and threshold. |

### Local recording replay

Use the original [OpenNeuro ds006720 v1.0.0](https://doi.org/10.18112/openneuro.ds006720.v1.0.0) timing runs under the source terms. Apply the [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12757647/) exclusions before running. Keep a private text file with one absolute task-tiwm MEG FIF path per line, runs 01–08 for each of the 20 included participants. Keep the corresponding BIDS events, channels, calibration and cross-talk sidecars alongside the recordings. Use a CPU environment with NumPy, SciPy, pandas and MNE 1.9.0. Run one of these commands from the checkout with a fresh output path.

~~~bash
python -B scripts/meg_thresholds.py --runs runs.txt --out outputs/from-recordings
python -B scripts/meg_thresholds.py --panels private-panels --out outputs/from-panels
~~~

The [recording script](../scripts/meg_thresholds.py) applies signal-space separation with the first run’s head position. The original study used 50 pT as an initial screen before ICA. This sensor analysis used that threshold after SSS without ICA. Each threshold applies to the largest magnetometer peak-to-peak range from the first to the last keypress before 30 Hz filtering. Epochs are interpolated to 101 time points. Reassign alternating retained trials to fitting and evaluation within each condition, requiring four per split. [Geometry](../src/temporal_ai_birds/development/src/timing_geometry/cross_system.py) uses 51 phase points, 16 channels, four trials per split and 20 draws (seed 20260929).

The alternative input is a private directory containing 3/panel.tsv, 4/panel.tsv, 5/panel.tsv and 50/panel.tsv. Each has 120 unique subject × n × total rows with columns subject, n, total, context (reproduction), usable, trials, seconds (observed mean), presses (n + 1), rotationality, window_endpoint_distance, participation_ratio and sequentiality. Leave all four features missing below eight trials. The script reruns [calibration](../src/temporal_ai_birds/development/scripts/calibrate_transfer.py) and [paired and HC3 tests](../src/temporal_ai_birds/development/scripts/meg_duration.py) and compares aggregate results at absolute tolerance 1e-9. This release was checked from the original private panels. Full acquisition-to-epoch processing was not repeated for packaging.

### Cueing EEG

The three contexts mapped to a single interval with zero cue probability, giving two duration levels. The rhythm preceded the warning signal, whereas network cues were tied to requested responses. This comparison tests duration alone. The [recording guide](DATA_SOURCES.md) lists the original sources.
