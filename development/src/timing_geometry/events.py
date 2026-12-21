"""Event detection and perturbation recovery helpers."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def detect_events(
    probabilities: ArrayLike,
    *,
    dt_seconds: float,
    threshold: float = 0.5,
    refractory_seconds: float,
) -> NDArray[np.float64]:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size < 3:
        return np.empty(0, dtype=np.float64)
    candidates = np.flatnonzero(
        (values[1:-1] >= values[:-2])
        & (values[1:-1] > values[2:])
        & (values[1:-1] >= threshold)
    ) + 1
    refractory_bins = max(1, int(np.ceil(refractory_seconds / dt_seconds)))
    accepted: list[int] = []
    for candidate in candidates:
        if not accepted or candidate - accepted[-1] >= refractory_bins:
            accepted.append(int(candidate))
        elif values[candidate] > values[accepted[-1]]:
            accepted[-1] = int(candidate)
    return np.asarray(accepted, dtype=np.float64) * dt_seconds


def recovery_boundary(
    perturbed_errors: ArrayLike,
    lower_predictive: ArrayLike,
    upper_predictive: ArrayLike,
) -> int | None:
    errors = np.asarray(perturbed_errors, dtype=np.float64)
    lower = np.broadcast_to(np.asarray(lower_predictive, dtype=np.float64), errors.shape)
    upper = np.broadcast_to(np.asarray(upper_predictive, dtype=np.float64), errors.shape)
    recovered = np.flatnonzero((errors >= lower) & (errors <= upper))
    return int(recovered[0]) if recovered.size else None
