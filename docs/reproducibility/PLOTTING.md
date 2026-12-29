# Figure source data

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../methods.md) · [Figures and analyses](../results-map.md) · [Reproduction guide](../reproduction.md) · [Data sources](../data-availability.md) · [Downloads](../../DOWNLOADS.md)

[Results by stage](../manuscript/RESULTS.md) · [Archival panel index](../../data/reference/publication/panels.csv) · [R redraw example](../../scripts/checks/redraw.R) · [Manuscript figures](../paper_figures/README.md)

The repository includes [140 archival plotting and statistical CSVs](../../data/aggregates/figures/index.csv), including 12 overviews, 44 archival panels, 15 statistical tables, 11 recomputed tables, one run index, 46 source tables and 11 human summary tables. The path column locates each file. The [manuscript plotting workflow](../visualization/README.md) also includes [32 aggregate CSVs and two indexes](../../data/panels/index.csv).

From the repository root run `Rscript reproducibility/redraw.R`. This base-R example checks row and column counts against the index, then exports primary-grid predictions, duration-adjusted MEG and EEG/MEG shuffle distributions to [outputs/birds-replot.pdf](../../scripts/checks/redraw.R). For RStudio set the working directory to the repository root. Read one file with `read.csv("data/figures/F01.csv", encoding="UTF-8", check.names=FALSE)`.

## Tables by purpose

| Use | File and unit |
| --- | --- |
| [Overview figures](../../figures/analysis) | F01–F12 under data/figures, one point in a series per row. category defines horizontal-bar groups, series the legend, estimate the reported value and lower/upper are described by note. |
| [Archival panels](../../data/reference/publication/source) | F1a–F7b and S1a–S9b, one CSV per panel. The [panel dictionary](../../data/reference/publication/panels.csv) supplies units and source tables. |
| [Statistical tables](../../data/reference/publication/tables) | T1–T12 from the 19 December atlas. Human extensions are listed below. |
| [Model and biological source tables](../../data/aggregates/figures/data) | CSV equivalents of original TSVs, preserving columns and precision, including model-inputs, paired_behavior, metric-errors, rate-tau and H4-intervention-main-table. |
| Frozen tables in data/figures/publication/frozen/ | Earlier EEG, behaviour, fMRI and animal contrasts. Paired excess is model minus reference error. |
| [Summary and recomputation](../../data/reference) | Main results, condition contrasts, common support, baselines and effects. Tables overlap. |

## Human results added on 20 December

The files [data/figures/human/meg_scores.csv](../../data/aggregates/figures/human/meg_scores.csv) and [data/figures/human/eeg_scores.csv](../../data/aggregates/figures/human/eeg_scores.csv) contain MEG and EEG scores. The corresponding task means appear in [meg_cells.csv](../../data/aggregates/figures/human/meg_cells.csv) and [eeg_cells.csv](../../data/aggregates/figures/human/eeg_cells.csv). The MEG paired comparisons and corrections appear in [meg_duration.csv](../../data/aggregates/figures/human/meg_duration.csv).

- Each *_scores table has one row per mode and context. Pooled results weight participants equally. Mean, total, duration and model columns contain standardised absolute errors. vs_total is model minus total-duration error; total_lo and total_hi delimit the resampled difference. Frozen denotes original predictions, scale held-out participant calibration and scale_cue additional EEG cue intercepts.
- Each *_cells row corresponds to a method, context, count, total duration and metric. Observed and four prediction columns are on the original feature scale. The loss_ prefix identifies group-average standardised absolute error. Missing values affect cell counts; scores supplies the overall comparison.
- Each *_null retains the same 1,000 shuffle positions across methods, numbered from one. Strictly lower error counts toward null_better; absolute differences of at most 1e−12 count as ties.
- *_H2 contains frozen feature-specific and combined scores. meg_H3 and eeg_cues retain original paired comparisons. meg_duration contains three-minus-one differences by target duration, with dt in seconds and pointwise 95% low/high intervals. holm12 and holm24 use separate and joint correction families. Missing values remain missing.
- Source runs: birds-calibration-eeg-c9eb8b2db378, birds-sss-summary-6c484817e272, birds-duration-d30dff3daf17 and birds-public-local-eeg-neural-7a864ea7f95e. Raw-signal processing requires the source recordings in an authorised environment. The public summary tables exclude original signals and participant/trial identifiers.

## Verification

From the root run `python reproducibility/verify.py`, `python reproducibility/plot_overview.py` and `python reproducibility/plot_tables.py`. The latter two check overview values, TSV conversions and panel row counts. Index paths are relative to the repository root, fields use pipe separators and rows exclude headers. The manuscript and archival figure numbering systems share some statistical outputs.
