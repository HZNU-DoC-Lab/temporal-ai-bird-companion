# Figure inputs

[Home](../README.md)

## Figure 1

Prediction on held-out tasks

| Panel | Analysis and selection | Source data | Plot function |
| --- | --- | --- | --- |
| 1a | Illustration requires separate permission | Not distributed | — |
| 1b | Trial duration · N, D_seconds | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1c | Mean absolute error for four predictor sets · D, D_A, D_N, D_NA | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1d | Groups with lower error than the duration baseline · D_A, D_N, D_NA vs D | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1e | GRU error by held-out group · gru · D, D_NA | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1f | LSTM error by held-out group · lstm · D, D_NA | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1g | Error reduction by held-out fold · outer_fold | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1h | Intact and shuffled task assignments · scope = all | [F1_shuffle.csv](../data/panels/F1_shuffle.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |

Figure 1h plots the archived summary. Run `python -B run.py statistics` to [replay all 1,000 shuffles](../src/temporal_ai_birds/analysis/task_shuffles.py) from [model features](../data/aggregates/model-inputs.tsv). Within the run directory, `outputs/shuffles/shuffle_errors.csv` gives one MAE per shuffle, architecture and scope. The replay checks `outputs/shuffles/F1_shuffle.csv` against the archived summary with an absolute tolerance of 1e-10.

## Figure 2

Errors across six activity features

| Panel | Analysis and selection | Source data | Plot function |
| --- | --- | --- | --- |
| 2a | Prediction gain by feature · metric = feature | [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2b | Gain after omitting each feature · metric ≠ feature | [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2c | Mean sequentiality in GRUs · gru · S · N × cue | [F1_groups.csv](../data/panels/F1_groups.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2d | Mean sequentiality in LSTMs · lstm · S · N × cue | [F1_groups.csv](../data/panels/F1_groups.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2e | GRU sequentiality error reduction · gru · sequentiality · N × cue | [F1_groups.csv](../data/panels/F1_groups.csv) · [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2f | LSTM sequentiality error reduction · lstm · sequentiality · N × cue | [F1_groups.csv](../data/panels/F1_groups.csv) · [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2g | Sequentiality error difference by held-out fold · sequentiality · outer_fold | [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2h | Boundary convergence error difference by held-out fold · boundary_convergence · outer_fold | [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |

## Figure 3

Architecture and task effects

| Panel | Analysis and selection | Source data | Plot function |
| --- | --- | --- | --- |
| 3a | Four architectures at the first seed · four · P0, P1_adjusted | [F3_effects.csv](../data/panels/F3_effects.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3b | Three recurrent architectures across five seeds · three · P0, P1_adjusted | [F3_effects.csv](../data/panels/F3_effects.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3c | Detection and timing at the first seed · four | [F3_behaviour.csv](../data/panels/F3_behaviour.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3d | Behavioural overlap across architectures · four, three | [F3_support.csv](../data/panels/F3_support.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3e | Error reduction by task · three · P0 | [F3_cells.csv](../data/panels/F3_cells.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3f | Rate RNN by task and cue availability · three · P0 · rate_rnn | [F3_cells.csv](../data/panels/F3_cells.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3g | Detection after changing the time constant · event_fraction | [F4_cells.csv](../data/panels/F4_cells.csv) · [F4_summary.csv](../data/panels/F4_summary.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| 3h | Sequentiality change by task and time constant · change_sequentiality | [F4_cells.csv](../data/panels/F4_cells.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |

Figures 3h and S2d plot changes by task and time constant from F4_cells.csv. To trace the task means back to individual models, see [parent changes](../data/aggregates/rate-tau.tsv), [the aggregation step](../src/temporal_ai_birds/visualization/make_sources.py#L111) and the [120 ms check](../src/check_sensitivity.py#L16).

## Figure 4

Interval reproduction and MEG responses

| Panel | Analysis and selection | Source data | Plot function |
| --- | --- | --- | --- |
| 4a | Reproduction time in 23 people · one, three | [F5_times.csv](../data/panels/F5_times.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4b | Reproduction time for accepted trials in 20 MEG participants · meg_one, meg_three | [F5_times.csv](../data/panels/F5_times.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4c | Extra time across all 23 people · relative3_minus1_s | [F5_behaviour.csv](../data/panels/F5_behaviour.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4d | Extra time in the MEG sample · window_endpoint_distance · paired · dt | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4e | MEG endpoint separation · window_endpoint_distance · paired, duration_HC3 | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4f | People with larger MEG endpoint separation · positive | [F5_times.csv](../data/panels/F5_times.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |

## Figure 5

Neural prediction and calibration

| Panel | Analysis and selection | Source data | Plot function |
| --- | --- | --- | --- |
| 5a | Macaque frontal cortex across six features · DMFC · all6 | [F6_GP.csv](../data/panels/F6_GP.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5b | Interval production EEG across six features · EEG15 · all6 | [F6_GP.csv](../data/panels/F6_GP.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5c | Macaque error difference by feature · DMFC · vs_mean | [F6_GP.csv](../data/panels/F6_GP.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5d | EEG error difference by feature · EEG15 · vs_mean | [F6_GP.csv](../data/panels/F6_GP.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5e | Human recordings before calibration · pooled · frozen | [F6_calibration.csv](../data/panels/F6_calibration.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5f | Calibration across participants · pooled · mode ≠ frozen | [F6_calibration.csv](../data/panels/F6_calibration.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |

Panels 5b and 5d use EEG15 from the interval production task. See [participant selection](methods.md#interval-production-eeg). Panels 5e and 5f use separate cueing EEG and timing MEG data.

## Figure S1

Training and detection controls

| Panel | Analysis and selection | Source data | Plot function |
| --- | --- | --- | --- |
| S1a | GRU training and input controls · gru · family | [S1_controls.csv](../data/panels/S1_controls.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1b | LSTM training and input controls · lstm · family | [S1_controls.csv](../data/panels/S1_controls.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1c | Distribution of trials with no detections across task groups · empty_fraction | [F1_groups.csv](../data/panels/F1_groups.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1d | Error reduction by detection status · subset | [F1_groups.csv](../data/panels/F1_groups.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1e | Prediction gain by target count · N | [F1_groups.csv](../data/panels/F1_groups.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1f | Effect of omitting the group with the largest baseline error · D, D_NA | [F1_groups.csv](../data/panels/F1_groups.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |

## Figure S2

Trial timing and interventions

| Panel | Analysis and selection | Source data | Plot function |
| --- | --- | --- | --- |
| S2a | Complete trials · trial_coverage | [F4_cells.csv](../data/panels/F4_cells.csv) · [F4_summary.csv](../data/panels/F4_summary.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2b | Signed timing error · mean_signed_s | [F4_cells.csv](../data/panels/F4_cells.csv) · [F4_summary.csv](../data/panels/F4_summary.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2c | Absolute timing error · mean_abs_s | [F4_cells.csv](../data/panels/F4_cells.csv) · [F4_summary.csv](../data/panels/F4_summary.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2d | Rotationality change by task and time constant · change_rotationality | [F4_cells.csv](../data/panels/F4_cells.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2e | Mouse first-lick latency · behavior_delay_seconds | [F4_mouse.csv](../data/panels/F4_mouse.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2f | Mouse neural progress · neural_progress_seconds | [F4_mouse.csv](../data/panels/F4_mouse.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |

For the model-level inputs and the sensitivity analysis, see [Figure 3h](#figure-3).

## Figure S3

Behavioural and MEG contrasts

| Panel | Analysis and selection | Source data | Plot function |
| --- | --- | --- | --- |
| S3a | Extra time relative to target duration · relative3_minus1 | [F5_behaviour.csv](../data/panels/F5_behaviour.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3b | People with longer reproduction times in the MEG sample · extra_time_n | [F5_times.csv](../data/panels/F5_times.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3c | Endpoint distance · window_endpoint_distance | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3d | Rotationality · rotationality | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3e | Participation ratio · participation_ratio | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3f | Sequentiality · sequentiality | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |

## Figure S4

Timing across animal systems

| Panel | Analysis and selection | Source data | Plot function |
| --- | --- | --- | --- |
| S4a | Macaque tapping intervals · mean_interval_ms · ms ≠ overall | [S3_rates.csv](../data/panels/S3_rates.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4b | Macaque firing rates · Hz · ms ≠ overall | [S3_rates.csv](../data/panels/S3_rates.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4c | Held-out neural activity vs training template · r, reverse, shift | [S3_song.csv](../data/panels/S3_song.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4d | Mice with later licking and a neural lag · animals, both_directions | [S3_cohorts.csv](../data/panels/S3_cohorts.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4e | Neural progress before early-lick exclusion · neural_progress_seconds, neural_ci_low, neural_ci_high | [F4_mouse.csv](../data/panels/F4_mouse.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4f | Neural progress after early-lick exclusion · seconds, lo, hi | [F4_mouse.csv](../data/panels/F4_mouse.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |

**S4c**  Correlations between held-out neural activity and the training template under the original, time-reversed and circularly shifted alignments for three HVC series and one robust nucleus of the arcopallium (RA) series. Each channel was centred over time before computing the correlation across time points and channels. The three alignment scores are `r`, `reverse` and `shift`. The separate `phase_mae` column measures position error.
