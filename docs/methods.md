# Methods

[English](../README.md) · [中文](../README.zh-CN.md) · [Reproduction](../docs/reproduction.md) · [Results](../paper_figures/README.md) · [Data](../docs/data-availability.md)

## Timing tasks and models

The grid varies target count, cue probability, base interval and interval template. Trials start with three calibration pulses. The trial clock includes calibration, production and the trailing observation window. The recurrent models use 128 hidden units. The causal TCN uses a fixed 40-channel architecture with 11 residual blocks and a 4,095-sample receptive field. See the original [task and model components](../development/src/timing_geometry/simulation/) and [TCN design](../development/tcn/design.json).

## Prediction and response measurements

The six activity features quantify rotation, closure, participation ratio, temporal scaling, whole-trial single-unit sequentiality and boundary convergence. The primary predictor pools observations from GRU and LSTM for fitting and holds out equivalent task groups together. The duration baseline includes quadratic log duration and interval-template indicators. Representative-condition analyses fit predictors separately by architecture. See [statistical methods](../research/METHODS.md), [frozen ridge implementation](../research/frozen_ridge.py) and [behaviour-adjusted comparisons](../research/ability.py).

Response detection uses thresholded peaks and ordinal matching to requested target times. Conditional error is undefined for zero-detection trials. Rate perturbations reuse parent weights and change the model time constant.

## Biological analyses

The earlier frozen six-feature GP mapping and the exploratory four-feature recalibrations are separate analyses. Original data and sample roles are described in [source evidence](../publication/EVIDENCE.md) and [data guide](DATA.md). Within-person MEG differences are evaluated using paired tests, duration-difference adjustment and Holm correction. Mouse comparisons preserve the experimental intervention and protocol-specific sample units.

[Detailed statistical report](../STATISTICAL_RESULTS_REPORT.md) · [Figure and results map](results-map.md).
