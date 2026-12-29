"""Single-unit and multiunit preprocessing primitives."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def gaussian_rate(counts: ArrayLike, bin_seconds: float, sigma_seconds: float) -> NDArray[np.float64]:
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 1 or bin_seconds <= 0 or sigma_seconds <= 0:
        raise ValueError("counts must be 1D and time constants positive")
    radius = max(1, int(np.ceil(4.0 * sigma_seconds / bin_seconds)))
    offsets = np.arange(-radius, radius + 1) * bin_seconds
    kernel = np.exp(-0.5 * (offsets / sigma_seconds) ** 2)
    kernel /= kernel.sum() * bin_seconds
    return np.convolve(values, kernel, mode="same")


def spike_times_to_rate(
    spike_times_seconds: ArrayLike,
    *,
    start_seconds: float,
    stop_seconds: float,
    bin_seconds: float = 0.020,
    sigma_seconds: float = 0.040,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    spikes = np.asarray(spike_times_seconds, dtype=np.float64)
    if stop_seconds <= start_seconds:
        raise ValueError("stop_seconds must exceed start_seconds")
    edges = np.arange(start_seconds, stop_seconds + bin_seconds, bin_seconds)
    counts, _ = np.histogram(spikes, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, gaussian_rate(counts, bin_seconds, sigma_seconds)


def phase_resample(trajectory: ArrayLike, bins: int) -> NDArray[np.float64]:
    values = np.asarray(trajectory, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or bins < 2:
        raise ValueError("trajectory must be time x features and bins >= 2")
    source = np.linspace(0.0, 1.0, values.shape[0])
    target = np.linspace(0.0, 1.0, bins)
    return np.column_stack([np.interp(target, source, values[:, feature]) for feature in range(values.shape[1])])


def training_zscore(
    rates: ArrayLike, training_mask: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    values = np.asarray(rates, dtype=np.float64)
    mask = np.asarray(training_mask, dtype=bool)
    if mask.shape != values.shape[:-1]:
        raise ValueError("training_mask must match all dimensions except features")
    training = values[mask]
    mean = training.mean(axis=0)
    scale = training.std(axis=0, ddof=1)
    if np.any(scale <= 0):
        raise ValueError("Training features include zero-variance units")
    return (values - mean) / scale, mean, scale


def eligible_units(
    rates: ArrayLike,
    valid_trial_mask: ArrayLike,
    *,
    minimum_hz: float = 0.5,
    minimum_trials: int = 20,
) -> NDArray[np.bool_]:
    values = np.asarray(rates, dtype=np.float64)
    trials = np.asarray(valid_trial_mask, dtype=bool)
    if values.ndim != 3 or trials.shape != values.shape[:2]:
        raise ValueError("rates must be trial x time x unit and mask trial x time")
    mean_rate = np.sum(values * trials[..., None], axis=(0, 1)) / np.maximum(
        trials.sum(), 1
    )
    trial_presence = np.sum(np.any((values > 0) & trials[..., None], axis=1), axis=0)
    return (mean_rate >= minimum_hz) & (trial_presence >= minimum_trials)
