# Sensitivity analyses and source tables

[Home](../README.md) · [Downloads](../DOWNLOADS.md) · [Dataset access](DATA_SOURCES.md)

## What changed

This v0.1.1 release includes the MEG threshold analysis. An earlier build under the same version was withdrawn. Identify this edition by the presence of [meg_draws.csv](../data/sensitivity/meg_draws.csv) and verify the downloads against the SHA-256 file on the release page. The [v0.1.0 release](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/tag/v0.1.0) remains available.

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
