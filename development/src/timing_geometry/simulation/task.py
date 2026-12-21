"""Exact task generator shared by benchmarks and trained networks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

RECURRENCE_DEPTHS = (1, 2, 3, 4, 6, 8)
ANCHORING_PROBABILITIES = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)
BASE_INTERVALS_SECONDS = (0.300, 0.627, 1.312, 2.744, 5.738, 12.000)
SEQUENCE_TEMPLATES = {
    "homogeneous": (1.0, 1.0, 1.0, 1.0, 1.0),
    "alternating": (1.0, 0.7, 1.3, 0.7, 1.3),
    "ordinal": (1.0, 0.6, 1.3, 0.8, 1.3),
}


@dataclass(frozen=True, slots=True)
class DemandCell:
    recurrence_depth: int
    anchoring_probability: float
    base_interval_seconds: float
    sequence_template: str

    def __post_init__(self) -> None:
        if self.recurrence_depth < 1:
            raise ValueError("recurrence_depth must be positive")
        if not 0.0 <= self.anchoring_probability <= 1.0:
            raise ValueError("anchoring_probability must be in [0, 1]")
        if self.base_interval_seconds <= 0:
            raise ValueError("base_interval_seconds must be positive")
        if self.sequence_template not in SEQUENCE_TEMPLATES:
            raise ValueError(f"Unknown sequence template: {self.sequence_template}")

    @property
    def cell_id(self) -> str:
        anchor = f"{self.anchoring_probability:.6f}".rstrip("0").rstrip(".")
        return (
            f"N{self.recurrence_depth}_A{anchor}_T{self.base_interval_seconds:.3f}_"
            f"H{self.sequence_template}"
        )

    def interval_ratios(self) -> NDArray[np.float64]:
        template = SEQUENCE_TEMPLATES[self.sequence_template]
        return np.asarray(
            [template[index % len(template)] for index in range(self.recurrence_depth)],
            dtype=np.float64,
        )


@dataclass(slots=True)
class Trial:
    time_seconds: NDArray[np.float64]
    input_signal: NDArray[np.float32]
    target_signal: NDArray[np.float32]
    actual_tempo_seconds: float
    calibration_times_seconds: NDArray[np.float64]
    target_times_seconds: NDArray[np.float64]
    reference_times_seconds: NDArray[np.float64]
    target_intervals_seconds: NDArray[np.float64]


def with_control_inputs(trial: Trial, cell: DemandCell, control_family: str) -> Trial:
    """Add only the input channel registered for a network-control family."""
    if control_family in {"primary", "fixed_tempo", "untrained"}:
        return trial
    if control_family == "explicit_tempo":
        tempo_channel = np.full(
            (trial.input_signal.shape[0], 1),
            np.log(trial.actual_tempo_seconds),
            dtype=np.float32,
        )
        return replace(
            trial,
            input_signal=np.column_stack([trial.input_signal, tempo_channel]).astype(np.float32),
        )
    if control_family == "explicit_target_position":
        ordinal = np.searchsorted(
            trial.target_times_seconds, trial.time_seconds, side="right"
        ).astype(np.float32)
        ordinal = (ordinal / max(cell.recurrence_depth, 1))[:, None]
        return replace(
            trial,
            input_signal=np.column_stack([trial.input_signal, ordinal]).astype(np.float32),
        )
    raise ValueError(f"Unknown control family: {control_family}")


def demand_grid(
    recurrence_depths: Iterable[int] = RECURRENCE_DEPTHS,
    anchoring_probabilities: Iterable[float] = ANCHORING_PROBABILITIES,
    base_intervals_seconds: Iterable[float] = BASE_INTERVALS_SECONDS,
    sequence_templates: Iterable[str] = tuple(SEQUENCE_TEMPLATES),
) -> list[DemandCell]:
    cells = [
        DemandCell(int(n), float(a), float(t), str(h))
        for n, a, t, h in product(
            recurrence_depths,
            anchoring_probabilities,
            base_intervals_seconds,
            sequence_templates,
        )
    ]
    if (
        tuple(recurrence_depths) == RECURRENCE_DEPTHS
        and tuple(anchoring_probabilities) == ANCHORING_PROBABILITIES
        and tuple(base_intervals_seconds) == BASE_INTERVALS_SECONDS
        and tuple(sequence_templates) == tuple(SEQUENCE_TEMPLATES)
        and len(cells) != 432
    ):
        raise AssertionError("Confirmatory demand grid must contain 432 cells")
    return cells


def _nearest_index(time_seconds: float, dt_seconds: float, length: int) -> int:
    return int(np.clip(np.rint(time_seconds / dt_seconds), 0, length - 1))


def generate_trial(
    cell: DemandCell,
    rng: np.random.Generator,
    *,
    dt_seconds: float = 0.010,
    tempo_log_sd: float = 0.05,
    tempo_clip_fraction: tuple[float, float] = (0.85, 1.15),
    anchor_jitter_fraction: float = 0.01,
    input_noise_sd: float = 0.02,
    pulse_amplitude: float = 1.0,
    target_pulse_sigma_seconds: float = 0.020,
    end_padding_sigma: float = 4.0,
) -> Trial:
    """Generate one trial without explicit tempo, time, or target-position channels."""
    if dt_seconds <= 0 or target_pulse_sigma_seconds <= 0:
        raise ValueError("dt_seconds and target_pulse_sigma_seconds must be positive")
    multiplier = float(np.exp(rng.normal(0.0, tempo_log_sd)))
    multiplier = float(np.clip(multiplier, *tempo_clip_fraction))
    tempo = cell.base_interval_seconds * multiplier
    calibration = np.arange(3, dtype=np.float64) * tempo
    intervals = tempo * cell.interval_ratios()
    targets = calibration[-1] + np.cumsum(intervals)

    anchored = rng.random(cell.recurrence_depth) < cell.anchoring_probability
    references = np.full(cell.recurrence_depth, np.nan, dtype=np.float64)
    if np.any(anchored):
        jitter = rng.normal(0.0, anchor_jitter_fraction * tempo, size=int(anchored.sum()))
        references[anchored] = targets[anchored] + jitter

    end_time = max(float(targets[-1]), float(np.nanmax(references)) if np.any(anchored) else 0.0)
    end_time += end_padding_sigma * target_pulse_sigma_seconds
    sample_count = int(np.ceil(end_time / dt_seconds)) + 1
    time = np.arange(sample_count, dtype=np.float64) * dt_seconds
    input_signal = rng.normal(0.0, input_noise_sd, size=(sample_count, 1)).astype(np.float32)
    for pulse_time in calibration:
        input_signal[_nearest_index(float(pulse_time), dt_seconds, sample_count), 0] += pulse_amplitude
    for reference_time in references[np.isfinite(references)]:
        input_signal[
            _nearest_index(float(reference_time), dt_seconds, sample_count), 0
        ] += pulse_amplitude

    residuals = time[:, None] - targets[None, :]
    target_signal = np.exp(
        -0.5 * (residuals / target_pulse_sigma_seconds) ** 2
    ).max(axis=1)
    target_signal = target_signal.astype(np.float32)
    return Trial(
        time_seconds=time,
        input_signal=input_signal,
        target_signal=target_signal,
        actual_tempo_seconds=tempo,
        calibration_times_seconds=calibration,
        target_times_seconds=targets,
        reference_times_seconds=references,
        target_intervals_seconds=intervals,
    )


def pad_trials(trials: list[Trial]) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Pad variable-duration trials and return inputs, targets, and valid-time mask."""
    if not trials:
        raise ValueError("At least one trial is required")
    channels = None
    for trial in trials:
        if trial.input_signal.ndim != 2 or trial.input_signal.shape[1] < 1:
            raise ValueError("Trial inputs must have shape (time, channels) with at least one channel")
        if trial.target_signal.ndim != 1 or trial.target_signal.size == 0:
            raise ValueError("Trial targets must be a nonempty one-dimensional array")
        if trial.input_signal.shape[0] != trial.target_signal.size:
            raise ValueError("Trial input and target lengths must match")
        if channels is None:
            channels = trial.input_signal.shape[1]
        elif trial.input_signal.shape[1] != channels:
            raise ValueError("All trials in a batch must have the same channel count")
    max_length = max(trial.target_signal.size for trial in trials)
    inputs = np.zeros((len(trials), max_length, channels), dtype=np.float32)
    targets = np.zeros((len(trials), max_length), dtype=np.float32)
    mask = np.zeros((len(trials), max_length), dtype=bool)
    for row, trial in enumerate(trials):
        length = trial.target_signal.size
        inputs[row, :length] = trial.input_signal
        targets[row, :length] = trial.target_signal
        mask[row, :length] = True
    return inputs, targets, mask
