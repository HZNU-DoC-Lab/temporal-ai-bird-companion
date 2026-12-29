# Scientific checks · 20 December 2026

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../methods.md) · [Figures and analyses](../results-map.md) · [Reproduction guide](../reproduction.md) · [Data sources](../data-availability.md) · [Downloads](../../DOWNLOADS.md)

[Manuscript figures](../paper_figures/README.md) · [Statistical review](REVIEW.md)

Basis: approved stage contracts, recovered study plan and retained analyses. The original proposal Word file was not available for line-by-line verification. No claim of an independent protected test follows from the document checks.

| Stage | Original question and check | Evidence and result | Boundary and location |
| --- | --- | --- | --- |
| 00-02 | Task identity, inputs, numerical qualification | Existing engineering and calibration evidence reused | [Methods](../research/METHODS.md). No new training qualification |
| 03-04 | H1. Which models produced target behaviour? | [Counts](../../data/aggregates/model-counts.tsv) and T1 retain misses. Conditional error excludes undefined errors | F1. Seeds repeat training within task |
| 05-06 | H1. Could the input or a simpler process account for the result? | T7 frozen predictor, matched networks and untrained controls. [Behavioral scores](../../data/aggregates/all-benchmark-scores.tsv) compare three mechanisms | S2-S3. Some gain without training |
| 07 | H4. Does changing a time constant alter output? | [Paired perturbations](../../data/aggregates/tau-effects.tsv), T4. Slower dynamics reduced detections | F6. No animal equivalence |
| 08 | H1. Do demand predictors improve error on held-out tasks? | [Five folds](../../data/aggregates/primary.tsv). Positive overall for GRU and LSTM. Representative rate network does not reproduce this. Single-seed TCN shows a gain | F2-F3, S1 and S9. Behavioural overlap insufficient for a pure architecture effect |
| 09-10 | H2. Can common features support a transfer model? | T6 and F7 retain historical windows. [Song controls](../../data/aggregates/birds.tsv) identify time structure within recordings | S8. Descriptive only. Imaging lacks a volume-zero alignment |
| 11-14 | H2. Can a frozen predictor beat biological baselines? | T3 and T13, F4 and F4c. Frozen GP loses to the mean. Equal calibration does not establish incremental value. [Null results](../../data/aggregates/figures/human) | S4 and S10. Public exploratory evidence only |
| 15 | H3. Single versus sequential | T5, T14 and T15. Paired times increase. Neural differences do not survive Holm correction. SCT phase contrast retained | F5 and F5c, S5, S7, S11-S13. [SCT keys and response confound](EVIDENCE.md) |
| 15 | H4. Does intervention delay timing? | T10 and [within-protocol estimates](../../data/aggregates/cohorts.tsv). Lick delay and neural lag agree | F6, S6 and S13. Preparation and execution remain possible |
| 16-17 | Can a reader trace the findings? | [Review build](REVIEW.md), panel sources and hash indexes | Presentation reproducible. No independent validation or full-grid rate claim |

The larger rate grid, 64 additional rate controls, more TCN seeds, new cohorts and protected evaluation were excluded from this edition by design. The trial dictionaries and synchronised kinematics needed for stronger claims are specified in [the source audit](EVIDENCE.md).
