#!/usr/bin/env python3
"""Build frozen biological predictor draws from canonical event tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from timing_geometry.behaviour import (
    coefficient_of_variation,
    normalized_pairwise_variability,
    normalized_period_error,
    serial_correction_coefficients,
    variance_growth_exponent,
    vector_strength,
)
from timing_geometry.seeding import child_seed


from timing_geometry.artifact_inputs import (input_root as artifact_input_root, input_path as artifact_input_path, input_glob as artifact_input_glob, input_exists as artifact_input_exists, input_is_dir as artifact_input_is_dir)

def summarize_events(table: pd.DataFrame) -> dict[str, float]:
    if table.subject.nunique() > 1:
        summaries = [summarize_events(group) for _, group in table.groupby('subject', sort=True)]
        # Match geometry's independent-subject weighting, not trial counts.
        return {key: float(np.mean(values)) if values else float('nan')
                for key in summaries[0]
                for values in [[row[key] for row in summaries if np.isfinite(row[key])]]}
    interval_rows: list[float] = []
    error_sequences: list[np.ndarray] = []
    npvis: list[float] = []
    corrections: list[dict[str, float]] = []
    phases: list[float] = []
    condition_intervals: dict[str, list[float]] = {}
    condition_targets: dict[str, list[float]] = {}
    anchor_count = 0
    event_count = 0
    group_columns = ["subject", "session", "trial"]
    for _, trial in table.groupby(group_columns, dropna=False, sort=False):
        trial = trial.sort_values(["event_time", "event_index"])
        times = pd.to_numeric(trial["event_time"], errors="coerce").to_numpy(float)
        if times.size < 2 or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0):
            continue
        intervals = np.diff(times)
        targets_by_event = pd.to_numeric(trial["target_interval"], errors="coerce").to_numpy(float)
        targets = targets_by_event[1:]
        if np.any(~np.isfinite(targets)) or np.any(targets <= 0):
            continue
        errors = normalized_period_error(intervals, targets)
        references = pd.to_numeric(trial["reference_time"], errors="coerce").to_numpy(float)[1:]
        async_values = np.full(errors.shape, np.nan)
        # An instructed target's hypothetical timestamp is not a delivered cue.
        anchored = (trial["anchored"].iloc[1:].to_numpy(bool) if "anchored" in trial
                    else np.zeros(errors.shape, dtype=bool))
        valid_reference = np.isfinite(references) & anchored
        async_values[valid_reference] = (times[1:][valid_reference] - references[valid_reference]) / targets[valid_reference]
        interval_rows.extend(intervals.tolist())
        error_sequences.append(errors)
        npvis.append(normalized_pairwise_variability(intervals))
        corrections.append(serial_correction_coefficients(errors, async_values if valid_reference.any() else None))
        phases.extend(np.mod(async_values[valid_reference], 1.0).tolist())
        anchor_count += int(valid_reference.sum())
        event_count += int(errors.size)
        condition = str(trial["condition"].iloc[0])
        condition_intervals.setdefault(condition, []).extend(intervals.tolist())
        condition_targets.setdefault(condition, []).extend(targets.tolist())
    all_intervals = np.asarray(interval_rows, dtype=float)
    condition_points: list[tuple[float, float]] = []
    for condition, values in condition_intervals.items():
        array = np.asarray(values, dtype=float)
        if array.size >= 2:
            condition_points.append((float(np.median(condition_targets[condition])), coefficient_of_variation(array)))
    cv_slope = float("nan")
    if len(condition_points) >= 2:
        x, y = np.asarray(condition_points).T
        cv_slope = float(np.polyfit(np.log(x), y, 1)[0])
    period = [row["period"] for row in corrections if np.isfinite(row["period"])]
    async_coeff = [row["asynchrony"] for row in corrections if np.isfinite(row["asynchrony"])]
    return {
        # Pooling different targets spuriously inflates CV. Artificial cells have
        # one target scale, so the condition-wise definition agrees there.
        "coefficient_of_variation": float(np.mean([coefficient_of_variation(values)
            for values in condition_intervals.values() if len(values) >= 2])) if condition_points else float("nan"),
        "cv_slope_against_base_interval": cv_slope,
        "variance_growth_alpha": variance_growth_exponent(error_sequences, min_sequences=20),
        "serial_period_correction": float(np.mean(period)) if period else float("nan"),
        "asynchrony_correction": float(np.mean(async_coeff)) if async_coeff else float("nan"),
        "npvi": float(np.mean([value for value in npvis if np.isfinite(value)])) if any(np.isfinite(value) for value in npvis) else float("nan"),
        "vector_strength": vector_strength(phases),
        "anchoring_rate": anchor_count / event_count if event_count else 0.0,
    }


def sample_range(rng: np.random.Generator, low: float, high: float, count: int, *, log: bool = False) -> np.ndarray:
    if low == high:
        return np.full(count, low, dtype=float)
    if log:
        return np.exp(rng.uniform(np.log(low), np.log(high), count))
    return rng.uniform(low, high, count)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events-directory", required=True)
    parser.add_argument("--placements", required=True)
    parser.add_argument("--qualification", required=True)
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--master-seed", type=int, default=20260819)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    placements = pd.read_csv(artifact_input_path(args.placements), sep='\t')
    qualification = pd.read_csv(artifact_input_path(args.qualification), sep='\t')
    neural_rows = qualification.loc[
        qualification["qualified_role"].astype(str).str.contains("neural")
    ]
    rows: list[dict[str, object]] = []
    for _, qualification_row in neural_rows.iterrows():
        dataset_id = str(qualification_row["dataset_id"])
        event_path = artifact_input_root(args.events_directory) / f"{dataset_id}.parquet"
        if not artifact_input_path(event_path).is_file():
            raise FileNotFoundError(event_path)
        events = pd.read_parquet(artifact_input_path(event_path))
        filter_column = qualification_row.get("primary_group_column")
        filter_value = qualification_row.get("primary_group_value")
        if pd.notna(filter_column) and str(filter_column).strip():
            if str(filter_column) not in events.columns:
                raise ValueError(
                    f"Primary filter column {filter_column!r} missing for {dataset_id}"
                )
            events = events[events[str(filter_column)].astype(str) == str(filter_value)]
            if events.empty:
                raise ValueError(f"Primary filter removed every event for {dataset_id}")
        placement_rows = placements[placements["dataset_id"] == dataset_id]
        if "rater" in placement_rows.columns:
            adjudicated = placement_rows[placement_rows["rater"] == "adjudicated"]
            if not adjudicated.empty:
                placement_rows = adjudicated
        if len(placement_rows) != 1:
            raise ValueError(f"Expected one adjudicated placement for {dataset_id}")
        placement = placement_rows.iloc[0]
        features = summarize_events(events[events["quality_flag"] == "valid"])
        rng = np.random.default_rng(child_seed(args.master_seed, "placement", dataset_id))
        recurrence = sample_range(
            rng, float(placement.recurrence_min), float(placement.recurrence_max), args.draws
        )
        anchoring = sample_range(
            rng, float(placement.anchoring_min), float(placement.anchoring_max), args.draws
        )
        intervals = sample_range(
            rng,
            float(placement.base_interval_min_seconds),
            float(placement.base_interval_max_seconds),
            args.draws,
            log=True,
        )
        for draw in range(args.draws):
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "placement_draw": draw,
                    "recurrence_depth": float(recurrence[draw]),
                    "anchoring_probability": float(anchoring[draw]),
                    "base_interval_seconds": float(intervals[draw]),
                    "sequence_template": str(placement.sequence_template),
                    **features,
                }
            )
    output = artifact_input_root(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output, index=False)
    print(f"Wrote {len(rows)} predictor draws to {output}")


if __name__ == "__main__":
    main()
