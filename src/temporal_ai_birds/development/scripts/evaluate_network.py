#!/usr/bin/env python3
"""Evaluate one trained network and emit artificial behaviour/geometry records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from timing_geometry.behaviour import (
    coefficient_of_variation,
    normalized_pairwise_variability,
    normalized_period_error,
    serial_correction_coefficients,
    variance_growth_exponent,
    vector_strength,
)
from timing_geometry.events import detect_events
from timing_geometry.geometry import compute_geometry_indices
from timing_geometry.preprocessing.neural import phase_resample
from timing_geometry.seeding import child_seed
from timing_geometry.simulation.models import build_model
from timing_geometry.simulation.task import DemandCell, generate_trial, with_control_inputs
from timing_geometry.simulation.numerical_policy import configure_checkpoint_policy, record_runtime_device


def json_safe(payload: dict[str, object]) -> dict[str, object]:
    return {
        key: (None if isinstance(value, float) and not np.isfinite(value) else value)
        for key, value in payload.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trials-per-tempo", type=int, default=32)
    parser.add_argument("--tau-multiplier", type=float, default=1.0)
    parser.add_argument("--device")
    parser.add_argument('--numerical-policy-receipt', help='Relocated identical receipt for a strict checkpoint')
    args = parser.parse_args()
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is required for network evaluation") from exc

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    numerical_policy = configure_checkpoint_policy(
        checkpoint, receipt_path=args.numerical_policy_receipt, torch_module=torch,
    )
    settings = checkpoint["settings"]
    cell = DemandCell(**checkpoint["cell"])
    architecture = checkpoint["architecture"]
    control_family = str(settings.get("control_family", "primary"))
    if args.tau_multiplier <= 0:
        raise SystemExit("tau-multiplier must be positive")
    if args.tau_multiplier != 1.0 and architecture != "rate_rnn":
        raise SystemExit("Integration-time-constant perturbations apply only to rate_rnn")
    selected = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    record_runtime_device(numerical_policy, selected, torch_module=torch)
    model = build_model(
        architecture,
        input_size=2 if control_family in {"explicit_tempo", "explicit_target_position"} else 1,
        hidden_size=int(settings["hidden_units"]),
        dt_seconds=float(settings["dt_seconds"]),
        tau_seconds=float(settings["tau_seconds"]) * args.tau_multiplier,
        spectral_radius=float(settings["spectral_radius"]),
    ).to(selected)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    tempo_multipliers = [0.75, 0.90, 1.0, 1.10, 1.25]
    bins_per_interval = 50
    normalized_bins = cell.recurrence_depth * bins_per_interval + 1
    states: list[np.ndarray] = []
    condition_states: list[list[np.ndarray]] = [[] for _ in tempo_multipliers]
    condition_intervals_observed: list[list[float]] = [[] for _ in tempo_multipliers]
    period_error_sequences: list[np.ndarray] = []
    correction_rows: list[dict[str, float]] = []
    npvi_rows: list[float] = []
    anchored_phases: list[float] = []
    anchor_count = 0
    target_count = 0
    source_seed = child_seed(
        checkpoint["derived_seed"], "evaluation", args.trials_per_tempo
    )
    rng = np.random.default_rng(source_seed)
    detection_failures = 0
    for condition_index, multiplier in enumerate(tempo_multipliers):
        evaluation_cell = DemandCell(
            cell.recurrence_depth,
            cell.anchoring_probability,
            cell.base_interval_seconds * multiplier,
            cell.sequence_template,
        )
        for _ in range(args.trials_per_tempo):
            trial = generate_trial(
                evaluation_cell,
                rng,
                dt_seconds=float(settings["dt_seconds"]),
                tempo_log_sd=0.0
                if control_family == "fixed_tempo"
                else float(settings.get("tempo_log_sd", 0.05)),
                anchor_jitter_fraction=float(settings["anchor_jitter_fraction"]),
                input_noise_sd=float(settings["input_noise_sd"]),
            )
            trial = with_control_inputs(trial, evaluation_cell, control_family)
            inputs = torch.from_numpy(trial.input_signal[None]).to(selected)
            with torch.no_grad():
                probabilities, hidden = model(inputs)
            hidden_np = hidden[0].cpu().numpy()
            production_start = int(
                np.searchsorted(trial.time_seconds, trial.calibration_times_seconds[-1])
            )
            production_stop = int(np.searchsorted(trial.time_seconds, trial.target_times_seconds[-1])) + 1
            normalized = phase_resample(hidden_np[production_start:production_stop], normalized_bins)
            states.append(normalized)
            condition_states[condition_index].append(normalized)

            detected = detect_events(
                probabilities[0].cpu().numpy(),
                dt_seconds=float(settings["dt_seconds"]),
                threshold=0.5,
                refractory_seconds=0.25 * trial.actual_tempo_seconds,
            )
            detected = detected[detected > trial.calibration_times_seconds[-1]][
                : cell.recurrence_depth
            ]
            if detected.size >= 1:
                event_sequence = np.concatenate(
                    ([trial.calibration_times_seconds[-1]], detected)
                )
                intervals = np.diff(event_sequence)
                targets = trial.target_intervals_seconds[: intervals.size]
                errors = normalized_period_error(intervals, targets)
                condition_intervals_observed[condition_index].extend(intervals.tolist())
                if multiplier == 1.0:
                    period_error_sequences.append(errors)
                    npvi_rows.append(normalized_pairwise_variability(intervals))
                    references = trial.reference_times_seconds[: detected.size]
                    async_values = np.full(errors.shape, np.nan)
                    valid_reference = np.isfinite(references)
                    async_values[valid_reference] = (
                        detected[valid_reference] - references[valid_reference]
                    ) / targets[valid_reference]
                    correction_rows.append(
                        serial_correction_coefficients(errors, async_values)
                    )
                    anchored_phases.extend(np.mod(async_values[valid_reference], 1.0).tolist())
                    anchor_count += int(valid_reference.sum())
                    target_count += int(detected.size)
            else:
                detection_failures += 1

    state_array = np.asarray(states, dtype=np.float64)
    means = np.asarray([np.mean(group, axis=0) for group in condition_states])
    boundaries = np.arange(
        bins_per_interval, normalized_bins, bins_per_interval, dtype=int
    )
    midpoints = boundaries - bins_per_interval // 2
    condition_intervals = cell.base_interval_seconds * np.asarray(tempo_multipliers)
    geometry = compute_geometry_indices(
        state_array,
        dt_seconds=1.0 / (normalized_bins - 1),
        boundary_indices=boundaries,
        condition_mean_states=means,
        condition_intervals_seconds=condition_intervals,
        midpoint_indices=midpoints,
    )
    condition_cvs = np.asarray(
        [coefficient_of_variation(np.asarray(values)) for values in condition_intervals_observed]
    )
    valid_cv = np.isfinite(condition_cvs)
    cv_slope = float("nan")
    if valid_cv.sum() >= 2:
        cv_slope = float(
            np.polyfit(np.log(condition_intervals[valid_cv]), condition_cvs[valid_cv], 1)[0]
        )
    in_distribution_intervals = np.asarray(condition_intervals_observed[2])
    period_coefficients = [row["period"] for row in correction_rows if np.isfinite(row["period"])]
    async_coefficients = [
        row["asynchrony"] for row in correction_rows if np.isfinite(row["asynchrony"])
    ]
    behaviour = {
        "coefficient_of_variation": coefficient_of_variation(in_distribution_intervals),
        "cv_slope_against_base_interval": cv_slope,
        "variance_growth_alpha": variance_growth_exponent(
            period_error_sequences, min_sequences=min(20, len(period_error_sequences))
        ),
        "serial_period_correction": float(np.mean(period_coefficients)) if period_coefficients else float("nan"),
        "asynchrony_correction": float(np.mean(async_coefficients)) if async_coefficients else float("nan"),
        "npvi": float(np.nanmean(npvi_rows)) if npvi_rows else float("nan"),
        "vector_strength": vector_strength(anchored_phases),
        "recurrence_depth": cell.recurrence_depth,
        "anchoring_rate": anchor_count / target_count if target_count else 0.0,
    }
    metadata = {
        "demand_cell_id": cell.cell_id,
        "recurrence_depth": cell.recurrence_depth,
        "anchoring_probability": cell.anchoring_probability,
        "base_interval_seconds": cell.base_interval_seconds,
        "sequence_template": cell.sequence_template,
        "architecture": architecture,
        "seed_index": checkpoint["seed_index"],
        "derived_seed": checkpoint["derived_seed"],
        "evaluation_seed": source_seed,
        "trials_per_tempo": args.trials_per_tempo,
        "tau_multiplier": args.tau_multiplier,
        "control_family": control_family,
        "event_detection_failures": detection_failures,
        "numerical_policy": numerical_policy,
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "geometry.json").write_text(
        json.dumps(json_safe({**metadata, **geometry}), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "behaviour.json").write_text(
        json.dumps(json_safe({**metadata, **behaviour}), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        output / "normalized_states.npz",
        states=state_array.astype(np.float32),
        condition_means=means.astype(np.float32),
        boundaries=boundaries,
        midpoints=midpoints,
        tempo_multipliers=np.asarray(tempo_multipliers),
    )


if __name__ == "__main__":
    main()
