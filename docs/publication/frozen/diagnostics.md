# Public-data statistical diagnostics

[English](../../../README.md) · [中文](../../../README.zh-CN.md) · [Methods](../../methods.md) · [Figures and analyses](../../results-map.md) · [Reproduction guide](../../reproduction.md) · [Data sources](../../data-availability.md) · [Downloads](../../../DOWNLOADS.md)

[Manuscript figures](../../paper_figures/README.md) · [Statistical review](../REVIEW.md)

The 19 December 2026 exploratory diagnostics used previously examined public data, the original frozen predictions, event splits and quality thresholds. Intervals are the 2.5th and 97.5th percentiles of 2,000 resamples of people, animals or event-clock groups, following the original procedure. These descriptive comparisons were not multiplicity corrected. No training, tuning, protected evaluation or independent validation was conducted.

## H2 · Human EEG

The [OpenNeuro task description](https://github.com/OpenNeuroDatasets/ds004579) specifies 3 s and 7 s targets. The original procedure decoded S49–55 as S1–7 and extracted instructions, onset and button presses. One of 15 participants did not meet the four-trials-per-duration criterion. The remaining 14 contributed 23 participant-by-duration combinations. The frozen four-feature ridge predictor used absolute errors standardised to the artificial training data at each target, averaged across features and within participants before averaging across participants. Model identity, participant, duration, feature order, original scores and the quantiles of 1,000 controls were read back. Shuffling reassigned artificial-training demand labels within duration and template support. The earlier six-feature GP is reported separately.

| Score | People | Mean baseline | Duration | Demand mapping | Shuffle mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Absolute level | 14 | 1.0295 | 1.2680 | 2.4816 | 1.9522 |
| Within-person 7 s minus 3 s | 9 | 0.4416 | 0.6251 | 0.6709 | 0.6886 |

The original model's error exceeded the mean shuffle by 0.5294 [0.4989, 0.5482]; the shuffle median was 1.9513. Sequentiality contributed the largest error difference, 0.8601, or about 41% of the sum across four features. At 3 s, predicted sequentiality was 0.383 and the observed mean 0.158. Predicted effective dimensionality was 1.193 and the observed value 2.694. For the same comparable units, the earlier preprocessing yielded model error 2.058 and mean error 0.733. Both versions yielded higher model error.

Among the nine people with both durations, the absolute-level difference remained 0.5334. The within-person contrast removed stable offsets. The model minus shuffle difference was −0.0177 [−0.0284, −0.0081]; versus duration +0.0458 [0.0249, 0.0667]; versus a no-change predictor +0.2293 [0.1794, 0.2735]. These contrasts are post hoc and use a different endpoint. Fixed predictions at the two durations are the same across people; the intervals reflect participant resampling. Every condition required one response with cue probability coded zero, so target-count and cue effects cannot be separated. Poor absolute-level transfer may reflect measurement differences or mapping offsets. See [levels.tsv](../../../data/reference/publication/frozen/levels.tsv), [versus-shuffle.tsv](../../../data/reference/publication/frozen/versus-shuffle.tsv), [contrast.tsv](../../../data/reference/publication/frozen/contrast.tsv) and [paired.json](../../../data/reference/publication/frozen/paired.json).

## H2 · fMRI

The [paper](https://doi.org/10.1371/journal.pone.0193100), [OSF](https://osf.io/ar4hk/) methods, two event tables and image headers were cross-referenced. All 90 scans had 252 frames and a 2 s TR. Headers contained 35 slices compared with 30 in the paper. Excluding 05_run3 under the authors' rule removed the only timing inconsistency. In the remaining 30 participants, 89 scans and 2,121 events, participant-mean duration for pain minus neutral expressions was +31 ms [−7, 73]. This is a behavioural contrast. Task-zero to first-frame trigger mapping or the original SPM design is needed to align neural data. See [fmri.json](../../../data/reference/publication/frozen/fmri.json).

## H3 · Macaques

The [paper](https://doi.org/10.1371/journal.pbio.3000054) and [archive](https://doi.org/10.12751/g-node.d315b3) describe two monkeys. Splitting records in either order breaks many identical event-time groups. SCT contains 1,477 records, or 1,475 after duplicate removal, aggregated with equal weight over 238 clock groups at five levels. Continuation minus synchronisation changed mean interval by −18.69 ms [−21.84, −15.50] and firing rate by +0.128 Hz [−0.073, 0.330]. Clock groups do not identify independent animals or simultaneous recordings. Direct cross-task comparison requires the source team's animal, session, simultaneous recording group and trial correspondence for individual units, together with matched single-interval records. See [phase-effects.tsv](../../../data/reference/publication/frozen/phase-effects.tsv) and [row-order-diagnostic.tsv](../../../data/reference/publication/frozen/row-order-diagnostic.tsv).

## H4 · Mice

The [paper](https://doi.org/10.1038/s41586-025-09778-2), [data](https://dandiarchive.org/dandiset/001610/0.251125.0504) and [code](https://github.com/inagaki-lab/Yang_et_al_2024) support source, first-lick, delay and intervention verification across 28 sessions and 11,369 trials. Held-out trials with no lick before 1.4 s were restricted to blocks with at least two trials per arm, weighted by trial count and averaged across sessions and then animals. For 11 ALM mice, neural progress lagged by 101 ms [20, 182]. For six D1 mice, it lagged by 520 ms [421, 626]. The post-treatment restriction provides a sensitivity analysis. Synchronised tongue/jaw movement onset and speed in the same trials are needed to address motor-specific effects. See [prelick-summary.tsv](../../../data/reference/publication/frozen/prelick-summary.tsv).

## Sources and verification

[Five tasks and versions](../../../data/reference/publication/frozen/runs.csv) · [Figure and verification scope](../CONSISTENCY.md) · [Reproduction instructions](../../reproducibility/README.md)
