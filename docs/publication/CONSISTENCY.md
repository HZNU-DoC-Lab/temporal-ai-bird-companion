# Reading the evidence and sources

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../methods.md) · [Figures and analyses](../results-map.md) · [Reproduction guide](../reproduction.md) · [Data sources](../data-availability.md) · [Downloads](../../DOWNLOADS.md)

[Figure atlas](README.md) · [December diagnostics](frozen/diagnostics.md) · [Panel index](../../data/reference/publication/panels.csv) · [Reproduction](../reproducibility/README.md) · [Manuscript figures](../paper_figures/README.md)

This statistical companion preserves the December 18 representative cohort. It adds December 19 exploratory summaries, without updating the original model fits, thresholds, or protected evaluation. Positive error reduction means improved prediction. A positive excess loss means worse prediction. Signs in the graphics encode numeric direction only.

| Question | Paper atlas | Original gallery | Interpretation |
| --- | --- | --- | --- |
| H1 | F1–F3, S1–S3, S9 | F01–F07 | The gated models benefit in the full grid. The rate model does not show the same aggregate advantage in the representative set. |
| H2 | F4, F5b, F7, S4, S8 | F08–F09 and song tables | Frozen GP losses exceed the mean for DMFC and EEG. Descriptive song correlations do not measure cross-species transfer. |
| H3 | F5a, S5, S7 | F10 plus new human behaviour | Human responses span longer periods with three intervals. The macaque result compares two phases of a continuous task. |
| H4 | F6, S6 | F11–F12 | Inhibition delayed licking and neural progress. The early-lick restriction leaves motor preparation unresolved. |

IDs refer to this atlas. F1–F7 are re-rendered summaries of the paper themes. S1–S8 are review panels with edition-specific numbering. S9 compares behavior-adjusted gains. For behaviour see F1, for unadjusted gains see F3 and for overlap see [blocks](../../data/reference/blocks.csv). The original project figures and their data remain available.

## Tables and analysis units

| Table | Unit and interpretation |
| --- | --- |
| [T1 Behavior](../../data/reference/publication/tables/T1-behavior.csv) | The all-available, four-way and three-way rows reuse models. Never add them. Misses count toward detection. Conditional timing error averages only models with an observed event. |
| [T2 Architecture](../../data/reference/publication/tables/T2-architectures.csv) | One held-out task group is the unit of prediction. P0 and P1 use different baselines. Fold extrema describe loss differences, not confidence limits. The same seed index does not guarantee the same trial stream. |
| [T3 Frozen GP](../../data/reference/publication/tables/T3-transfer.csv) | Six metrics, one macaque record with seven contexts and 15 EEG participants. Shuffled quantiles are empirical reference ranges. |
| [T4 Time constants](../../data/reference/publication/tables/T4-tau.csv) | Four perturbations per parent. Each endpoint retains its own estimable denominator. Range across leave-one-condition-out estimates. |
| [T5 Human reproduction](../../data/reference/publication/tables/T5-human.csv) | [Herbst MEG study](https://openneuro.org/datasets/ds006720/versions/1.0.0) and [author materials](https://osf.io/p6m7s/). Behaviour only. The source contains 6,746 trial records from 23 people. Within a valid trial, elapsed time runs from the first to the last numbered button onset. Require exactly N+1 ordered onsets after the reproduction cue and no missing response flag. Average elapsed/target per person and condition, then subtract one interval from three at each nominal total. The 95% percentile intervals resample participants 2,000 times with seed 20261213. Additional presses and working memory load co-vary. |
| [T6 Common windows](../../data/reference/publication/tables/T6-coverage.csv) | Historical unit quantiles by dataset, metric and sampling scheme. In F7, 44 EEG observations refer to the legacy cohort. HVC windows overlap. Count units within rows only. |
| [T7 Controls](../../data/reference/publication/tables/T7-controls.csv) | 32 matched primary references, 96 trained controls, 32 untrained controls. Frozen predictor transferred without control-set refitting. |
| [T8 Within-person EEG](../../data/reference/publication/tables/T8-eeg.csv) | Nine participants with usable 3 s and 7 s conditions. Post hoc change-score error. Intervals apply to demand loss minus reference loss. The training-mean predictor implies zero change. |
| [T9 fMRI behavior](../../data/reference/publication/tables/T9-fmri.csv) | 30 people, 89 scans, 2,121 events. Pain minus neutral duration. Missing onset-to-first-volume correspondence prevents a BOLD inference. |
| [T10 Mouse sensitivity](../../data/reference/publication/tables/T10-mouse.csv) | Animal-weighted effects. The columns seconds, lo and hi describe the neural contrast after restricting early licking. This is post-treatment selection. |
| [T11 Breska behavior](../../data/reference/publication/tables/T11-breska.csv) | [Dryad](https://doi.org/10.5061/dryad.5vb8h). 21 behavioural participants, 8,423 trial rows including catches. Positive RT with a nonzero response and a target contributes to responses. Modes 0–3 are non-informative, rhythmic, repeated interval and random. Cue and target 1/2 are short/long. Target 0 is catch. Valid 0/1/2 denotes invalid/valid/catch. Counts overlap across rows. No EEG score or direct reproduction contrast. |
| [T12 EEG levels](../../data/reference/publication/tables/T12-eeg-levels.csv) | Four-feature ridge diagnostic on 14 of the 15 people, 23 usable person-duration cells. Average within person first. The comparator averages 1,000 task-label shuffles. These are the same data source as T3, with different endpoints. |

## What the checks establish

[Archived task IDs](../../data/reference/publication/frozen/origin.json) and [diagnostic releases](../../data/reference/publication/frozen/runs.csv) identify the inputs. [Checks](../../data/reference/publication/checks.csv) record numerical and denominator checks made during rendering. The root scripts refit the representative comparisons and recompute selected aggregate estimates. This atlas regenerates its tables and panels from the released statistics. It does not recover raw recordings, rerun preprocessing, or reconstruct participant bootstrap distributions from interval endpoints.

New exploratory intervals are unadjusted. No inferential claim is made across the family of follow-up contrasts. One of the 60 rate checkpoints contributes through independent inference, including four of 240 perturbations. The larger rate grid and 64 additional controls remain deferred. Neural outcomes from the new Herbst and Breska downloads await separate validation.
