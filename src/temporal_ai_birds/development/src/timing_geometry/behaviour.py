"""Modality-independent timing features computed from event times."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def event_intervals(event_times: ArrayLike) -> NDArray[np.float64]:
    times = np.asarray(event_times, dtype=np.float64)
    if times.ndim != 1 or times.size < 2:
        raise ValueError("event_times must be a one-dimensional array with at least two values")
    intervals = np.diff(times)
    if np.any(~np.isfinite(intervals)) or np.any(intervals <= 0):
        raise ValueError("event times must be finite and strictly increasing")
    return intervals


def normalized_period_error(intervals: ArrayLike, target_intervals: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(intervals, dtype=np.float64)
    targets = np.broadcast_to(np.asarray(target_intervals, dtype=np.float64), values.shape)
    if np.any(targets <= 0):
        raise ValueError("target_intervals must be positive")
    return (values - targets) / targets


def normalized_asynchrony(
    event_times: ArrayLike, reference_times: ArrayLike, target_intervals: ArrayLike
) -> NDArray[np.float64]:
    events = np.asarray(event_times, dtype=np.float64)
    references = np.asarray(reference_times, dtype=np.float64)
    targets = np.broadcast_to(np.asarray(target_intervals, dtype=np.float64), events.shape)
    if events.shape != references.shape:
        raise ValueError("event_times and reference_times must have identical shapes")
    result = np.full(events.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(references) & np.isfinite(events) & (targets > 0)
    result[valid] = (events[valid] - references[valid]) / targets[valid]
    return result


def coefficient_of_variation(intervals: ArrayLike) -> float:
    values = np.asarray(intervals, dtype=np.float64)
    if values.size < 2 or np.mean(values) <= 0:
        return float("nan")
    return float(np.std(values, ddof=1) / np.mean(values))


def normalized_pairwise_variability(intervals: ArrayLike) -> float:
    values = np.asarray(intervals, dtype=np.float64)
    if values.size < 2:
        return float("nan")
    denominators = 0.5 * (values[:-1] + values[1:])
    valid = denominators > 0
    if not np.any(valid):
        return float("nan")
    return float(100.0 * np.mean(np.abs(np.diff(values)[valid]) / denominators[valid]))


def vector_strength(phases: ArrayLike) -> float:
    values = np.asarray(phases, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(np.abs(np.mean(np.exp(2j * np.pi * np.mod(values, 1.0)))))


def serial_correction_coefficients(
    period_errors: ArrayLike, asynchronies: ArrayLike | None = None
) -> dict[str, float]:
    errors = np.asarray(period_errors, dtype=np.float64)
    if errors.ndim != 1 or errors.size < 3:
        return {"intercept": float("nan"), "period": float("nan"), "asynchrony": float("nan")}
    y = errors[1:]
    columns = [np.ones(errors.size - 1), errors[:-1]]
    names = ["intercept", "period"]
    if asynchronies is not None:
        async_values = np.asarray(asynchronies, dtype=np.float64)
        if async_values.shape != errors.shape:
            raise ValueError("asynchronies must match period_errors")
        columns.append(async_values[:-1])
        names.append("asynchrony")
    x = np.column_stack(columns)
    valid = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    if valid.sum() <= x.shape[1]:
        return {"intercept": float("nan"), "period": float("nan"), "asynchrony": float("nan")}
    coefficients, *_ = np.linalg.lstsq(x[valid], y[valid], rcond=None)
    result = {"intercept": float("nan"), "period": float("nan"), "asynchrony": float("nan")}
    result.update({name: float(value) for name, value in zip(names, coefficients, strict=True)})
    return result


def variance_growth_exponent(
    period_error_sequences: Sequence[ArrayLike], min_sequences: int = 20
) -> float:
    sequences = [np.asarray(sequence, dtype=np.float64) for sequence in period_error_sequences]
    max_length = max((sequence.size for sequence in sequences), default=0)
    lags: list[float] = []
    variances: list[float] = []
    for lag in range(1, max_length + 1):
        cumulative = [float(np.sum(sequence[:lag])) for sequence in sequences if sequence.size >= lag]
        if len(cumulative) >= min_sequences:
            variance = float(np.var(cumulative, ddof=1))
            if variance > 0:
                lags.append(float(lag))
                variances.append(variance)
    if len(lags) < 2:
        return float("nan")
    slope, _ = np.polyfit(np.log(lags), np.log(variances), 1)
    return float(slope)


def behavioural_feature_vector(
    event_times: ArrayLike,
    target_intervals: ArrayLike,
    *,
    reference_times: ArrayLike | None = None,
    variance_growth_alpha: float = float("nan"),
) -> dict[str, float]:
    events = np.asarray(event_times, dtype=np.float64)
    intervals = event_intervals(events)
    targets = np.broadcast_to(np.asarray(target_intervals, dtype=np.float64), intervals.shape)
    errors = normalized_period_error(intervals, targets)
    async_values: NDArray[np.float64] | None = None
    strength = float("nan")
    if reference_times is not None:
        references = np.asarray(reference_times, dtype=np.float64)
        if references.shape != events.shape:
            raise ValueError("reference_times must match event_times")
        event_targets = np.concatenate(([targets[0]], targets))
        async_values = normalized_asynchrony(events, references, event_targets)
        valid = np.isfinite(references)
        if np.any(valid):
            phases = np.mod((events[valid] - references[valid]) / event_targets[valid], 1.0)
            strength = vector_strength(phases)
    correction = serial_correction_coefficients(
        errors,
        None if async_values is None else async_values[1:],
    )
    return {
        "coefficient_of_variation": coefficient_of_variation(intervals),
        "variance_growth_alpha": float(variance_growth_alpha),
        "serial_period_correction": correction["period"],
        "asynchrony_correction": correction["asynchrony"],
        "npvi": normalized_pairwise_variability(intervals),
        "vector_strength": strength,
    }
