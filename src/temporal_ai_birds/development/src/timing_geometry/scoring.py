"""Frozen-prediction scoring and prespecified null comparisons."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def artificial_standardization(geometry: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    values = np.asarray(geometry, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError("geometry must have shape (observations, 6)")
    mean = np.nanmean(values, axis=0)
    scale = np.nanstd(values, axis=0, ddof=1)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("Every artificial geometry index must have nonzero finite variance")
    return mean, scale


def standardize_geometry(geometry: ArrayLike, mean: ArrayLike, scale: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(geometry, dtype=np.float64)
    center = np.asarray(mean, dtype=np.float64)
    spread = np.asarray(scale, dtype=np.float64)
    if values.shape[-1] != 6 or center.shape != (6,) or spread.shape != (6,):
        raise ValueError("Geometry vectors and artificial statistics must have six elements")
    return (values - center) / spread


def geometry_mae(observed_standardized: ArrayLike, predicted_standardized: ArrayLike) -> float:
    observed = np.asarray(observed_standardized, dtype=np.float64)
    predicted = np.asarray(predicted_standardized, dtype=np.float64)
    if observed.shape != (6,) or predicted.shape != (6,):
        raise ValueError("Observed and predicted geometry vectors must each contain six indices")
    if np.any(~np.isfinite(observed)) or np.any(~np.isfinite(predicted)):
        raise ValueError("Primary loss does not permit missing geometry indices")
    return float(np.mean(np.abs(observed - predicted)))


def improvement(null_loss: float, demand_loss: float) -> float:
    return float(null_loss - demand_loss)


def aggregate_permutation_pvalue(true_losses: ArrayLike, shuffled_losses: ArrayLike) -> float:
    true_values = np.asarray(true_losses, dtype=np.float64)
    shuffled = np.asarray(shuffled_losses, dtype=np.float64)
    if true_values.ndim != 1 or shuffled.ndim != 2 or shuffled.shape[1] != true_values.size:
        raise ValueError("shuffled_losses must have shape (permutations, datasets)")
    if true_values.size == 0 or shuffled.shape[0] == 0 or not np.isfinite(true_values).all() or not np.isfinite(shuffled).all():
        raise ValueError("Shuffle scoring requires nonempty finite true and shuffled losses")
    true_aggregate = float(np.mean(true_values))
    shuffled_aggregates = np.mean(shuffled, axis=1)
    return float((1 + np.sum(shuffled_aggregates <= true_aggregate)) / (shuffled.shape[0] + 1))


def causal_change_agreement(observed_change: ArrayLike, predicted_change: ArrayLike) -> dict[str, float]:
    observed = np.asarray(observed_change, dtype=np.float64)
    predicted = np.asarray(predicted_change, dtype=np.float64)
    if observed.shape != (6,) or predicted.shape != (6,):
        raise ValueError("Causal geometry changes must have six elements")
    direction = np.sign(observed) == np.sign(predicted)
    return {
        "direction_agreement_fraction": float(np.mean(direction)),
        "magnitude_mae": float(np.mean(np.abs(observed - predicted))),
        "cosine_similarity": float(
            np.dot(observed, predicted)
            / max(np.linalg.norm(observed) * np.linalg.norm(predicted), np.finfo(float).eps)
        ),
    }
