# Data sources and analysis scope · 20 December 2026

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../methods.md) · [Figures and analyses](../results-map.md) · [Reproduction guide](../reproduction.md) · [Data sources](../data-availability.md) · [Downloads](../../DOWNLOADS.md)

[Manuscript figures](../paper_figures/README.md) · [Statistical review](REVIEW.md)

## H3 · Which clock belongs to which neuron?

[Gamez et al.](https://doi.org/10.1371/journal.pbio.3000054) pool SCT recordings across sessions. The same paper identifies simultaneous recordings for M01 in synchronised tapping (ST) and a serial reaction control (SRTT). Neither control is a matched single-interval reproduction trial.

We checked the [archived distribution](https://doi.gin.g-node.org/10.12751/g-node.d315b3/), its ZIP central directory, the [live GIN repository](https://gin.g-node.org/hugomerchant/Neural_trajectories), DataCite metadata, the paper and supporting task descriptions. The released tree has [SCT/data_SCT.mat](https://doi.gin.g-node.org/10.12751/g-node.d315b3/), ST data 5717 and 6809, SRTT data 5718 and 6808, ST video 6809, README, licence and [datacite.yml](https://doi.gin.g-node.org/10.12751/g-node.d315b3/). The video covers synchronised hand taps. No SCT trial key, grouped recording index or analysis script appears in the released tree. No distinct linked dataset version supplies that key. The local copy contains the five neural MAT files. We read the MATLAB structure names from all five headers. Mtimes denotes taps, Stimes denotes presented or extrapolated cues and Spike_times denotes spikes. For SCT the first four stimuli were presented, the last three expected. Rows encode target intervals and columns repeat positions. Equal event clocks establish event alignment only.

The existing nested trial reconstruction found 5,675 repeated event patterns and 238 clock groups. Two duplicates were excluded from 1,477 entries. The label order cannot identify the monkeys. Animal, session, simultaneous unit group and shared trial identity remain unverified for SCT. The local shared registry, transferred Canadian supplement and archived provenance provided no additional linkage. Retain the within-task phase analysis and the separate M01 control. For the planned between-task contrast the originating lab would need to supply the record-to-animal/session/unit/trial dictionary, stimulus clock and comparable single-interval records. No pseudopopulation test was substituted.

## H4 · What was measured before the first lick?

[Yang et al.](https://doi.org/10.1038/s41586-025-09778-2), the [DANDI release](https://dandiarchive.org/dandiset/001610/0.251125.0504), and [author scripts](https://github.com/inagaki-lab/Yang_et_al_2024) distinguish lick timing from movement execution. The version inventory lists 261 NWB assets and no separate video files. We checked plotNWBdata.m, the extended data code and the animal list reference. Model-generated lick times are not kinematics. We reused the original HDF5 traversal (including acquisition, processing and names of all objects) and trial join for the 28 protocol sessions, 11,369 trials. CueOnset, DelayDuration, photostimulation type, trial bounds, reward flags and FirstLick support within-session treatment contrasts. Trial start and stop do not give optogenetic pulse boundaries. The release evidence does not resolve movement onset against pulse time. No matched continuous sensor stream, tongue/jaw trajectory, motion speed or synchronised video was identified for these sessions. This finding is scoped to the material checked.

Neural progress differs even among retained trials without a lick before 1.4 seconds. That post-intervention restriction can select different trials in each arm. A delay before detected licking can include preparation. The residual after matching movement onset and speed is unidentifiable. It would require the source team's synchronised trajectories or equivalent sensor traces keyed by session and trial, with stimulation timing. See T10 and S6.

## Aggregate reproduction times

Equal-person means in seconds. The archived behaviour and MEG panels were checked against their task hashes before aggregation. For behaviour use each person's relative reproduction multiplied by target seconds. For MEG use first-to-last response times on accepted trials. Subtracting the two columns recovers T5 and T14 respectively. No participant key leaves the analysis site. Source runs birds-public-local-meg-behavior-d920c142cd09 and birds-duration-d30dff3daf17.

| Target | N behaviour | One | Three | N MEG | One MEG | Three MEG | Trials |
| --- | --- | --- | --- | --- | --- | --- | --- |
|1.6|23|1.7268764704469381|1.9755184242984891|20|1.7598997465695343|1.9942484042553192|1899|
|2.4|23|2.119122075529457|2.488387329230852|20|2.1717085933806146|2.5162413284381744|1909|
|3.6|23|2.7627215733888377|3.1927082562442184|20|2.8432031471631207|3.212237209952205|1911|

Within-person endpoint separation, three minus one. The final two columns summarise paired differences across people. Counts describe direction only. They do not define a new test. We summarised the hash-verified MEG source file separately for each duration. Table 15 provides the [aggregate results from differences.tsv](../../data/aggregates/figures/review/tables/T15-times.csv). The source file itself is outside this release.

| Target | People | Positive | Mean | Median |
| --- | --- | --- | --- | --- |
|1.6|20|15|0.2566185704026027|0.2686601522476284|
|2.4|20|16|0.25265301393819894|0.26281033458295566|
|3.6|20|11|0.14280703198924166|0.0895266436962161|
