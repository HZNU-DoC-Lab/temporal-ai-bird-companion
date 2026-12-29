# Results by original stage

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../methods.md) · [Figures and analyses](../results-map.md) · [Reproduction guide](../reproduction.md) · [Data sources](../data-availability.md) · [Downloads](../../DOWNLOADS.md)

[19 December supplement](../publication/README.md). Stages 09–15 add behavioural and public-data diagnostics. Stages 16–17 add independent figures and reproduction checks. The Herbst within-participant comparison covers behaviour. The direct macaque cross-task comparison still requires source linkages.

[Overview](../../README.md) · [Methods](../research/METHODS.md) · [Figure index](../paper_figures/README.md)

| Stage | Original task | Result and evidence | Scope |
| --- | --- | --- | --- |
| 00 | Proposal and provenance | [Version and result identity](../../data/reference/verification/version.json) | Original proposal held in controlled storage |
| 01 | Reading and preprocessing | [Data sources and units](../DATA.md) | Exported measures retain access boundaries |
| 02 | Qualification and recovery | [Representative coverage](../../data/aggregates/rate-counts.tsv) | One cross-device checkpoint evaluated separately |
| 03 | Training | [Training quality for 4,262 models](../../data/aggregates/training-quality-all-models.tsv) | Also 60 rate RNNs and 12 TCNs; representative grid retained |
| 04 | Behaviour and geometry | [192 models](../../data/aggregates/paired_behavior.tsv) | 120 GRU/LSTM models overlap the primary grid |
| 05 | Training controls | [128 controls and 32 primary models](../../data/aggregates/primary-controls-all-models.tsv) | 64 additional rate-RNN controls deferred |
| 06 | Simple mechanisms | [432 conditions, 1,296 rows](../../data/aggregates/all-benchmark-scores.tsv) | Behavioural controls |
| 07 | Time constants | [240 paired changes](../../data/aggregates/rate-tau.tsv) | 236 native and four supplemental evaluations |
| 08 | H1 condition holdout | [Primary grid](../../data/reference/main.csv) · [Matched seeds](../../data/reference/effects.csv) | Gains in gated architectures; flat aggregate rate-RNN result |
| 09 | Cross-system measures | [Counts](../../data/aggregates/rate-counts.tsv) · [Physical-time comparison](../../data/aggregates/forecast.tsv) | One of 60 rate-RNN evaluations is supplemental; public sources reported by condition |
| 10 | Mapping selection | GP selected on artificial-network development data | Original 575-model mapping retained; the expanded 4,262-model analysis did not replace it |
| 11 | Biological prediction | [Frozen prediction decomposition](../../data/aggregates/H2-decomposition.tsv) | Six-feature and earlier four-feature endpoints reported separately |
| 12 | Shuffled relations | [1,000 DMFC shuffle errors](../../data/aggregates/shuffle-losses.tsv) | EEG retains summary quantiles and counts |
| 13 | Freeze | [Source version](../../data/reference/verification/version.json) | Frozen output reused |
| 14 | H2 scoring | [Errors and baselines](../../data/reference/biological.csv) | Both exploratory cases had higher errors than the mean baseline |
| 15 | H3 and H4 | [SCT](../../data/aggregates/H3-tempo.tsv) · [Mouse](../../data/aggregates/H4-intervention-main-table.tsv) | Within-task phases and interventions estimable; direct cross-task and motor-specific interpretations unresolved |
| 16 | Statistics and figure sources | [Figure atlas](../paper_figures/README.md) | Archival overview contains 12 figures; manuscript plates have a separate layout |
| 17 | Delivery | [Verification and reproduction](../reproducibility/README.md) | Reviewed snapshot and public companion |

## Original hypotheses

**H1.** Conditionally supported. Sequentiality accounts for the largest gain in both gated architectures. Aggregate error reductions depend on condition coverage. The first-seed TCN also showed a gain. In rate RNNs, higher error in a small number of conditions offset improvement elsewhere.

**H2.** The two initial cases yielded negative results. Frozen predictions had higher error than a simple mean predictor. Recordings with an independent evaluation role are required for confirmation.

**H3.** Synchronous and autonomous phases of continuous timing differ. A direct comparison of neural organisation across tasks requires animal, session, simultaneous unit group, shared trial and stimulus clock correspondence from the source provider.

**H4.** Both mouse interventions altered behaviour and neural progress. Separating timing from motor output requires synchronised movement measurements or a suitable non-timing control.
