"""Prespecified geometry estimators shared across artificial and biological states."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(slots=True)
class PCAProjection:
    mean: NDArray[np.float64]
    components: NDArray[np.float64]
    eigenvalues: NDArray[np.float64]
    explained_variance_ratio: NDArray[np.float64]

    def transform(self, states: ArrayLike) -> NDArray[np.float64]:
        values = np.asarray(states, dtype=np.float64)
        if values.shape[-1] != self.mean.size:
            raise ValueError("Feature dimension does not match fitted PCA")
        return (values - self.mean) @ self.components.T


def _as_trials_time_features(states: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(states, dtype=np.float64)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3 or min(values.shape) < 1:
        raise ValueError("states must have shape (trials, time, features) or (time, features)")
    if not np.all(np.isfinite(values)):
        raise ValueError("states contain nonfinite values")
    return values


def fit_pca(
    training_states: ArrayLike,
    *,
    variance_threshold: float = 0.80,
    max_components: int = 20,
) -> PCAProjection:
    values = _as_trials_time_features(training_states)
    matrix = values.reshape(-1, values.shape[-1])
    mean = matrix.mean(axis=0)
    centered = matrix - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    denominator = max(matrix.shape[0] - 1, 1)
    eigenvalues = (singular_values**2) / denominator
    total = eigenvalues.sum()
    ratios = eigenvalues / total if total > 0 else np.zeros_like(eigenvalues)
    if not 0 < variance_threshold <= 1:
        raise ValueError("variance_threshold must be in (0, 1]")
    required = int(np.searchsorted(np.cumsum(ratios), variance_threshold) + 1)
    component_count = min(max(required, 1), max_components, vt.shape[0])
    return PCAProjection(
        mean=mean,
        components=vt[:component_count],
        eigenvalues=eigenvalues,
        explained_variance_ratio=ratios,
    )


def participation_ratio(eigenvalues: ArrayLike) -> float:
    values = np.asarray(eigenvalues, dtype=np.float64)
    values = values[np.isfinite(values) & (values >= 0)]
    denominator = float(np.sum(values**2))
    if values.size == 0 or denominator <= 0:
        return 0.0
    return float(np.sum(values) ** 2 / denominator)


def rotationality(
    projected_states: ArrayLike,
    dt_seconds: float,
    *,
    ridge: float = 1.0e-6,
) -> float:
    """Fit dX/dt = M X and return skew energy / total operator energy."""
    states = _as_trials_time_features(projected_states)
    if states.shape[1] < 3 or states.shape[2] < 2:
        return 0.0
    if dt_seconds <= 0:
        raise ValueError("dt_seconds must be positive")
    derivatives = (states[:, 2:] - states[:, :-2]) / (2.0 * dt_seconds)
    predictors = states[:, 1:-1]
    x = predictors.reshape(-1, predictors.shape[-1])
    y = derivatives.reshape(-1, derivatives.shape[-1])
    gram = x.T @ x + ridge * np.eye(x.shape[1])
    coefficients = np.linalg.solve(gram, x.T @ y)
    operator = coefficients.T
    symmetric = 0.5 * (operator + operator.T)
    skew = 0.5 * (operator - operator.T)
    skew_energy = float(np.linalg.norm(skew, ord="fro") ** 2)
    symmetric_energy = float(np.linalg.norm(symmetric, ord="fro") ** 2)
    total = skew_energy + symmetric_energy
    return skew_energy / total if total > 0 else 0.0


def trajectory_closure(mean_trajectory: ArrayLike, boundary_indices: ArrayLike) -> float:
    trajectory = np.asarray(mean_trajectory, dtype=np.float64)
    boundaries = np.asarray(boundary_indices, dtype=int)
    if trajectory.ndim != 2 or boundaries.size < 1:
        return float("nan")
    if np.any(boundaries < 0) or np.any(boundaries >= trajectory.shape[0]):
        raise ValueError("boundary index outside trajectory")
    if boundaries.size == 1:
        boundaries = np.asarray([0, int(boundaries[0])], dtype=int)
    centered = trajectory - trajectory.mean(axis=0, keepdims=True)
    radii = np.linalg.norm(centered, axis=1)
    scale = float(np.median(radii[radii > 0])) if np.any(radii > 0) else 0.0
    if scale <= 0:
        return 0.0
    distances = np.linalg.norm(np.diff(trajectory[boundaries], axis=0), axis=1)
    return float(np.mean(distances) / scale)


def trajectory_speed(trajectory: ArrayLike, duration_seconds: float) -> float:
    values = np.asarray(trajectory, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or duration_seconds <= 0:
        return 0.0
    path_length = float(np.linalg.norm(np.diff(values, axis=0), axis=1).sum())
    return path_length / duration_seconds


def temporal_scaling_gamma(intervals_seconds: ArrayLike, speeds: ArrayLike) -> float:
    intervals = np.asarray(intervals_seconds, dtype=np.float64)
    speed_values = np.asarray(speeds, dtype=np.float64)
    valid = (
        np.isfinite(intervals)
        & np.isfinite(speed_values)
        & (intervals > 0)
        & (speed_values > 0)
    )
    if valid.sum() < 2 or np.unique(intervals[valid]).size < 2:
        return 0.0
    slope, _ = np.polyfit(np.log(intervals[valid]), np.log(speed_values[valid]), 1)
    return float(-slope)


def _moving_average(matrix: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    if window <= 1:
        return matrix.copy()
    if window % 2 == 0:
        raise ValueError("smoothing window must be odd")
    pad = window // 2
    padded = np.pad(matrix, ((pad, pad), (0, 0)), mode="edge")
    cumulative = np.vstack([np.zeros((1, matrix.shape[1])), np.cumsum(padded, axis=0)])
    return (cumulative[window:] - cumulative[:-window]) / float(window)


def sequentiality(
    states: ArrayLike,
    *,
    smoothing_bins: int = 5,
    monotonic_violation_fraction: float = 0.10,
    peak_half_width_bins: int = 1,
) -> float:
    """Arithmetic mean of unimodal-feature fraction and sorted-ridge contrast."""
    values = _as_trials_time_features(states).mean(axis=0)
    values = _moving_average(values, smoothing_bins)
    values = values - values.min(axis=0, keepdims=True)
    dynamic = np.ptp(values, axis=0) > np.finfo(float).eps
    if not np.any(dynamic):
        return 0.0
    values = values[:, dynamic]
    peaks = np.argmax(values, axis=0)
    unimodal: list[bool] = []
    for feature, peak in enumerate(peaks):
        left = np.diff(values[: peak + 1, feature])
        right = np.diff(values[peak:, feature])
        violations = int(np.sum(left < 0)) + int(np.sum(right > 0))
        comparisons = left.size + right.size
        fraction = violations / comparisons if comparisons else 0.0
        unimodal.append(fraction <= monotonic_violation_fraction)
    unimodal_fraction = float(np.mean(unimodal))

    ridge_mask = np.zeros_like(values, dtype=bool)
    for feature, peak in enumerate(peaks):
        start = max(0, int(peak) - peak_half_width_bins)
        stop = min(values.shape[0], int(peak) + peak_half_width_bins + 1)
        ridge_mask[start:stop, feature] = True
    ridge_mean = float(values[ridge_mask].mean())
    background = values[~ridge_mask]
    background_mean = float(background.mean()) if background.size else 0.0
    denominator = ridge_mean + background_mean
    ridge_contrast = (ridge_mean - background_mean) / denominator if denominator > 0 else 0.0
    ridge_contrast = float(np.clip(ridge_contrast, 0.0, 1.0))
    return 0.5 * (unimodal_fraction + ridge_contrast)


def boundary_convergence(
    condition_mean_trajectories: ArrayLike,
    boundary_indices: ArrayLike,
    midpoint_indices: ArrayLike,
    *,
    epsilon: float = 1.0e-12,
) -> float:
    trajectories = np.asarray(condition_mean_trajectories, dtype=np.float64)
    boundaries = np.asarray(boundary_indices, dtype=int)
    midpoints = np.asarray(midpoint_indices, dtype=int)
    if trajectories.ndim != 3 or trajectories.shape[0] < 2:
        return 1.0
    if boundaries.shape != midpoints.shape or boundaries.size == 0:
        raise ValueError("boundary_indices and midpoint_indices must be nonempty and match")
    ratios: list[float] = []
    for first, second in combinations(range(trajectories.shape[0]), 2):
        boundary_distance = np.linalg.norm(
            trajectories[first, boundaries] - trajectories[second, boundaries], axis=1
        )
        midpoint_distance = np.linalg.norm(
            trajectories[first, midpoints] - trajectories[second, midpoints], axis=1
        )
        valid = midpoint_distance > epsilon
        ratios.extend((boundary_distance[valid] / midpoint_distance[valid]).tolist())
    return float(np.median(ratios)) if ratios else 1.0


def compute_geometry_indices(
    states: ArrayLike,
    *,
    dt_seconds: float,
    boundary_indices: ArrayLike,
    training_states: ArrayLike | None = None,
    condition_mean_states: ArrayLike | None = None,
    condition_intervals_seconds: ArrayLike | None = None,
    midpoint_indices: ArrayLike | None = None,
    variance_threshold: float = 0.80,
    max_components: int = 20,
    linear_dynamics_ridge: float = 1.0e-6,
) -> dict[str, float]:
    evaluation = _as_trials_time_features(states)
    training = evaluation if training_states is None else _as_trials_time_features(training_states)
    pca = fit_pca(training, variance_threshold=variance_threshold, max_components=max_components)
    projected = pca.transform(evaluation)
    mean_projected = projected.mean(axis=0)
    gamma = float("nan")
    convergence = float("nan")
    if condition_mean_states is not None:
        condition_states = np.asarray(condition_mean_states, dtype=np.float64)
        condition_projected = pca.transform(condition_states)
        if condition_intervals_seconds is not None:
            intervals = np.asarray(condition_intervals_seconds, dtype=np.float64)
            speeds = [
                trajectory_speed(trajectory, float(interval))
                for trajectory, interval in zip(condition_projected, intervals, strict=True)
            ]
            gamma = temporal_scaling_gamma(intervals, speeds)
        if midpoint_indices is not None:
            convergence = boundary_convergence(
                condition_projected, boundary_indices, midpoint_indices
            )
    return {
        "rotationality": rotationality(projected, dt_seconds, ridge=linear_dynamics_ridge),
        "trajectory_closure": trajectory_closure(mean_projected, boundary_indices),
        "participation_ratio": participation_ratio(pca.eigenvalues),
        "temporal_scaling_gamma": gamma,
        "sequentiality": sequentiality(evaluation),
        "boundary_convergence": convergence,
    }
