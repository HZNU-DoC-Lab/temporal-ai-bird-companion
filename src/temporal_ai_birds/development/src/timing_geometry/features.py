"""Frozen predictor design for artificial-to-biological mapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DEMAND_NUMERIC = ["recurrence_depth", "anchoring_probability", "base_interval_seconds"]
BEHAVIOURAL = [
    "coefficient_of_variation",
    "cv_slope_against_base_interval",
    "variance_growth_alpha",
    "serial_period_correction",
    "asynchrony_correction",
    "npvi",
    "vector_strength",
    "recurrence_depth",
    "anchoring_rate",
]
SEQUENCE_LEVELS = ["homogeneous", "alternating", "ordinal"]


@dataclass(slots=True)
class PredictorSpec:
    imputation_medians: dict[str, float]
    feature_names: list[str]
    sequence_levels: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "imputation_medians": self.imputation_medians,
            "feature_names": self.feature_names,
            "sequence_levels": self.sequence_levels,
            "missing_value_rule": "artificial_median_plus_missing_indicator",
            "base_interval_transform": "natural_log_seconds",
        }


def fit_predictor_spec(table: pd.DataFrame) -> PredictorSpec:
    required = {*DEMAND_NUMERIC, "sequence_template", *BEHAVIOURAL}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError("Predictor table missing columns: " + ", ".join(missing))
    medians: dict[str, float] = {}
    features = ["recurrence_depth", "anchoring_probability", "log_base_interval_seconds"]
    features.extend([f"sequence_{level}" for level in SEQUENCE_LEVELS])
    for column in BEHAVIOURAL:
        values = pd.to_numeric(table[column], errors="coerce")
        median = float(values.median())
        if not np.isfinite(median):
            # Structurally unavailable features (for example asynchrony at A=0)
            # use zero plus an explicit missingness indicator.
            median = 0.0
        medians[column] = median
        features.extend([f"behaviour_{column}", f"missing_{column}"])
    return PredictorSpec(medians, features, SEQUENCE_LEVELS.copy())


def transform_predictors(table: pd.DataFrame, spec: PredictorSpec) -> np.ndarray:
    base = pd.to_numeric(table["base_interval_seconds"], errors="raise").to_numpy(float)
    if np.any(base <= 0):
        raise ValueError("base_interval_seconds must be positive")
    columns: list[np.ndarray] = [
        pd.to_numeric(table["recurrence_depth"], errors="raise").to_numpy(float),
        pd.to_numeric(table["anchoring_probability"], errors="raise").to_numpy(float),
        np.log(base),
    ]
    sequence = table["sequence_template"].astype(str)
    unknown = sorted(set(sequence.unique()) - set(spec.sequence_levels))
    if unknown:
        raise ValueError("Unknown sequence-template levels: " + ", ".join(unknown))
    columns.extend((sequence == level).to_numpy(float) for level in spec.sequence_levels)
    for column in BEHAVIOURAL:
        values = pd.to_numeric(table[column], errors="coerce").to_numpy(float)
        missing = ~np.isfinite(values)
        filled = values.copy()
        filled[missing] = spec.imputation_medians[column]
        columns.extend([filled, missing.astype(float)])
    matrix = np.column_stack(columns)
    if matrix.shape[1] != len(spec.feature_names):
        raise AssertionError("Predictor design and feature names diverged")
    return matrix


def merge_artificial_tables(geometry: pd.DataFrame, behaviour: pd.DataFrame) -> pd.DataFrame:
    keys = ["demand_cell_id", "architecture", "seed_index"]
    behaviour_only = [column for column in behaviour.columns if column not in geometry.columns or column in keys]
    merged = geometry.merge(
        behaviour[behaviour_only], on=keys, how="inner", validate="one_to_one"
    )
    if len(merged) != len(geometry) or len(merged) != len(behaviour):
        raise ValueError("Artificial geometry and behaviour tables do not contain identical networks")
    return merged
