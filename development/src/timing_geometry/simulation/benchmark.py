"""Low-dimensional estimator-family benchmark used to test the H1 ordering prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .task import DemandCell, Trial, generate_trial


@dataclass(frozen=True, slots=True)
class BenchmarkFamily:
    name: str
    state_dimension: int
    uses_ordinal_template: bool
    updates_period_from_anchor: bool


FAMILIES = {
    "scalar_accumulator": BenchmarkFamily("scalar_accumulator", 1, False, False),
    "phase_oscillator": BenchmarkFamily("phase_oscillator", 2, False, True),
    "ordinal_sequence": BenchmarkFamily("ordinal_sequence", 5, True, True),
}


def predict_events(trial: Trial, cell: DemandCell, family: BenchmarkFamily, gain: float) -> NDArray[np.float64]:
    calibration = trial.calibration_times_seconds
    period = float(np.mean(np.diff(calibration)))
    previous = float(calibration[-1])
    predicted: list[float] = []
    ratios = cell.interval_ratios() if family.uses_ordinal_template else np.ones(cell.recurrence_depth)
    for index, ratio in enumerate(ratios):
        prediction = previous + period * float(ratio)
        reference = trial.reference_times_seconds[index]
        if np.isfinite(reference):
            error = float(reference - prediction)
            prediction += gain * error
            if family.updates_period_from_anchor and ratio > 0:
                period += gain * error / float(ratio)
        predicted.append(prediction)
        previous = prediction
    return np.asarray(predicted)


def normalized_event_mse(predicted: NDArray[np.float64], trial: Trial, cell: DemandCell) -> float:
    return float(np.mean((predicted - trial.target_times_seconds) ** 2) / cell.base_interval_seconds**2)


def fit_and_evaluate_family(
    cell: DemandCell,
    family_name: str,
    *,
    train_trials: int,
    evaluation_trials: int,
    seed: int,
    complexity_penalty: float = 0.001,
    gain_grid: NDArray[np.float64] | None = None,
) -> dict[str, float | str | int]:
    if family_name not in FAMILIES:
        raise ValueError(f"Unknown family: {family_name}")
    family = FAMILIES[family_name]
    gains = np.linspace(0.0, 1.0, 101) if gain_grid is None else gain_grid
    training_rng = np.random.default_rng(seed)
    training = [generate_trial(cell, training_rng) for _ in range(train_trials)]
    losses = [
        np.mean([normalized_event_mse(predict_events(trial, cell, family, gain), trial, cell) for trial in training])
        for gain in gains
    ]
    best_gain = float(gains[int(np.argmin(losses))])
    evaluation_rng = np.random.default_rng(seed + 1)
    evaluation = [generate_trial(cell, evaluation_rng) for _ in range(evaluation_trials)]
    held_out = float(
        np.mean(
            [
                normalized_event_mse(
                    predict_events(trial, cell, family, best_gain), trial, cell
                )
                for trial in evaluation
            ]
        )
    )
    return {
        "demand_cell_id": cell.cell_id,
        "family": family.name,
        "state_dimension": family.state_dimension,
        "best_anchor_gain": best_gain,
        "normalized_event_mse": held_out,
        "complexity_adjusted_score": held_out + complexity_penalty * family.state_dimension,
    }
