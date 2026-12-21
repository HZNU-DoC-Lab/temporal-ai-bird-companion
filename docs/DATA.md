# Data guide and scope

[English](../README.md) · [Chinese](../README.zh-CN.md) · [Reproduction](../docs/reproduction.md) · [Results](../paper_figures/README.md) · [Data](../docs/data-availability.md)

This research companion contains statistical tables and artificial model measurements. Original recordings, trial-level human observations, individual correspondence keys, credentials, experiment dispatchers, model weights, private proposals and historical Git objects are excluded. The distributed tables consist of study-generated aggregate statistics and artificial-network measurements. The original recording repositories retain their own terms.

| Tables in [data](../data) | Sampling unit and interpretation |
| --- | --- |
| model-inputs, training-quality-all-models, model-counts | One artificial model per cell, architecture and seed. Model names encode the task. Nominal cells can map to one effective group. |
| metric-errors, primary, task-shuffle, architecture | Held-out absolute errors by feature or grouped summary. D = actual duration, N = count, A = cue probability. Use the all-ready template-adjusted cohort for the main result. The separate architecture table contains additional fits with different training scopes. |
| paired_behavior, models, support, errors-three, errors-four | Matched models, event summaries and original held-out errors for 12 representative cells. Seed 0 appears in both panels. The models table includes baseline and perturbed readouts. |
| blocks, geometry, predictions, effects, support_ranges, behavior_summary | Reference outputs of the behavior sensitivity branch. The geometry estimates use within-block centering. Drop-cell bounds exclude one condition at a time. |
| controls, primary-controls-all-models, all-benchmark-scores | Frozen predictor transfer and separate simple timing mechanisms. The 32 primary controls overlap existing models. |
| H2-decomposition, shuffle-losses, four-final | Aggregate errors only. DMFC uses one macaque from DANDI 000130. OpenNeuro ds004579 supplied the EEG source. EEG15 is contained in the older 44-person sample. The four-feature scores use separate model labels and eligibility rules. |
| birds, forecast | Series labels are local to the exported table. Three HVC summaries and one RA summary. Physical-time prediction uses its own horizon and sample counts. |
| H3-tempo, paired, preference, contrast | Interval and firing-rate summaries within the synchronization–continuation task. ST and SRTT yield four descriptive feature contrasts. Event-clock groups cannot establish simultaneous recording. |
| H4-intervention-main-table, cohorts | Mouse effects and session counts aggregated by protocol. Negative neural progress means a lag relative to control. |
| rate-tau, tau-effects, rate-counts | Model perturbations, leave-one-cell-out ranges and native versus supplemental coverage. The 60-parent panel is distinct from the historical 57-parent batch. |

## Reading the measurements

- The 12 representative cells combine count, cue level and base interval. The total trial duration includes calibration, production and trailing time. Milliseconds appear in SCT summaries and seconds in network timing-error columns.
- Missing values remain blank. No-detection models have no conditional timing error. A zero for the sum of detected errors per expected target has a separate definition.
- The figures and [export lineage](../reproducibility/executions.csv) point to the exact tables. Files listed under Results come from the archived results layer, Final from the merged statistical layer and Scope from the terminal reconciliation. Hashes in that CSV refer to the original members before column selection. [Manifest](../manifest.json) hashes refer to the exported files.

For raw data or controlled reruns, request access from the source custodians through the project lead. Use the applicable source terms. No protected evaluation data are distributed here.
