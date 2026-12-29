"""Negative controls for geometry informativeness."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray


def circular_shift_trials(states: ArrayLike, rng: np.random.Generator) -> NDArray[np.float64]:
    values = np.asarray(states, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("states must be trial x time x feature")
    shifted = np.empty_like(values)
    for trial in range(values.shape[0]):
        offset = int(rng.integers(0, values.shape[1]))
        shifted[trial] = np.roll(values[trial], offset, axis=0)
    return shifted


def permute_features_within_time(states: ArrayLike, rng: np.random.Generator) -> NDArray[np.float64]:
    values = np.asarray(states, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("states must be trial x time x feature")
    permuted = values.copy()
    for trial in range(values.shape[0]):
        for time in range(values.shape[1]):
            permuted[trial, time] = values[trial, time, rng.permutation(values.shape[2])]
    return permuted


def control_distribution(
    states: ArrayLike,
    metric: Callable[[NDArray[np.float64]], float],
    *,
    control: str,
    realisations: int,
    seed: int,
) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    values = np.empty(realisations, dtype=np.float64)
    transform = circular_shift_trials if control == "phase_shift" else permute_features_within_time
    if control not in {"phase_shift", "feature_permutation"}:
        raise ValueError("Unknown control")
    for index in range(realisations):
        values[index] = metric(transform(states, rng))
    return values


def exceeds_control_quantile(observed: float, controls: ArrayLike, quantile: float = 0.99) -> bool:
    values = np.asarray(controls, dtype=np.float64)
    return bool(observed > np.quantile(values[np.isfinite(values)], quantile))
