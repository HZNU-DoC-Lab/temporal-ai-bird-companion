"""Hierarchical Student-t behavioural timing models M0-M3."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "subject",
    "sequence_id",
    "event_index",
    "interval",
    "asynchrony",
    "anchored",
]


def prepare_sequence_table(table: pd.DataFrame) -> dict[str, np.ndarray]:
    missing = sorted(set(REQUIRED_COLUMNS) - set(table.columns))
    if missing:
        raise ValueError("Behaviour-model table missing: " + ", ".join(missing))
    if table.empty:
        raise ValueError("Behaviour-model table is empty")
    if table[["subject", "sequence_id", "event_index"]].isna().any().any():
        raise ValueError("Behaviour-model identifiers cannot be missing")
    table = table.copy()
    table["subject"] = table["subject"].astype(str)
    table["sequence_id"] = table["sequence_id"].astype(str)
    table["event_index"] = pd.to_numeric(table["event_index"], errors="raise")
    if table.duplicated(["subject", "sequence_id", "event_index"]).any():
        raise ValueError("Behaviour-model event identifiers must be unique")
    ordered = table.sort_values(["subject", "sequence_id", "event_index"]).reset_index(drop=True)
    intervals = pd.to_numeric(ordered["interval"], errors="raise").to_numpy(float)
    if not np.isfinite(intervals).all() or np.any(intervals <= 0):
        raise ValueError("Intervals must be finite and positive")
    subjects, subject_index = np.unique(ordered["subject"].astype(str), return_inverse=True)
    # Tuple keys avoid collisions when identifiers themselves contain separators.
    sequence_keys = pd.MultiIndex.from_frame(ordered[["subject", "sequence_id"]].astype(str))
    sequence_index, unique_keys = pd.factorize(sequence_keys, sort=True)
    sequence_labels = np.asarray([repr(tuple(key)) for key in unique_keys])
    start = np.r_[True, sequence_index[1:] != sequence_index[:-1]]
    event_indices = pd.to_numeric(ordered["event_index"], errors="raise").to_numpy(float)
    if not np.isfinite(event_indices).all() or np.any(event_indices != np.floor(event_indices)):
        raise ValueError("event_index must be finite integers")
    start[1:] |= np.diff(event_indices) != 1
    previous_index = np.arange(len(ordered)) - 1
    previous_index[start] = len(ordered) - 1  # Safe placeholder; masked by sequence_start.
    previous_interval = intervals[previous_index]
    previous_asynchrony = pd.to_numeric(ordered["asynchrony"], errors="coerce").to_numpy(float)[
        previous_index
    ]
    previous_asynchrony[~np.isfinite(previous_asynchrony)] = 0.0
    anchor_values = ordered["anchored"]
    if not anchor_values.isin([True, False, 0, 1]).all():
        raise ValueError("anchored must contain booleans or numeric zero/one")
    anchored = anchor_values.astype(bool).to_numpy()
    return {
        "interval": intervals,
        "subject_index": subject_index.astype("int64"),
        "subject_count": np.asarray(subjects.size, dtype="int64"),
        "subject_labels": subjects,
        "sequence_index": sequence_index.astype("int64"),
        "sequence_count": np.asarray(sequence_labels.size, dtype="int64"),
        "sequence_labels": sequence_labels,
        "sequence_start": start,
        "previous_index": previous_index.astype("int64"),
        "previous_interval": previous_interval,
        "previous_asynchrony": previous_asynchrony,
        "anchored": anchored,
    }


def build_model(model_name: str, data: dict[str, np.ndarray]) -> Any:
    try:
        import pymc as pm
        import pytensor.tensor as pt
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("PyMC is required for behavioural model comparison") from exc
    interval = data["interval"]
    subject_index = data["subject_index"]
    subject_count = int(data["subject_count"])
    start = data["sequence_start"]
    previous_index = data["previous_index"]
    previous_interval = data["previous_interval"]
    previous_asynchrony = data["previous_asynchrony"]
    anchored = data["anchored"].astype(float)
    log_center = float(np.log(np.median(interval)))
    with pm.Model(coords={"observation": np.arange(interval.size), "subject": np.arange(subject_count)}) as model:
        population_log_period = pm.Normal("population_log_period", log_center, 0.5)
        between_subject_sd = pm.HalfNormal("between_subject_sd", 0.5)
        subject_offset = pm.Normal("subject_offset", 0.0, 1.0, dims="subject")
        subject_period = pm.Deterministic(
            "subject_period",
            pt.exp(population_log_period + between_subject_sd * subject_offset),
            dims="subject",
        )
        sigma = pm.HalfNormal("sigma", 0.5 * np.median(interval))
        nu_minus_two = pm.Exponential("nu_minus_two", 1 / 10)
        nu = pm.Deterministic("nu", nu_minus_two + 2)
        baseline = subject_period[subject_index]
        if model_name == "M0":
            mu = baseline
        elif model_name == "M1":
            phi = pm.Normal("interval_ar", 0.0, 0.5)
            mu = pt.where(start, baseline, baseline + phi * (previous_interval - baseline))
        elif model_name == "M2":
            phi = pm.Normal("interval_ar", 0.0, 0.5)
            correction = pm.Normal("asynchrony_correction", 0.0, 0.5)
            mu = pt.where(
                start,
                baseline,
                baseline
                + phi * (previous_interval - baseline)
                + correction * previous_asynchrony,
            )
        elif model_name == "M3":
            phase_gain = pm.Beta("phase_reset_gain", 2.0, 2.0)
            period_gain = pm.Beta("period_reset_gain", 2.0, 2.0)
            phase_noise = pm.HalfNormal("phase_noise", 0.25 * np.median(interval))
            period_noise = pm.HalfNormal("period_noise", 0.10 * np.median(interval))
            period_state = pm.LogNormal(
                "period_state", pt.log(baseline), 0.5, dims="observation"
            )
            phase_state = pm.Normal(
                "phase_state", 0.0, np.median(interval), dims="observation"
            )
            previous_period = period_state[previous_index]
            previous_phase = phase_state[previous_index]
            period_mu = pt.where(
                start,
                baseline,
                previous_period - anchored * period_gain * previous_phase,
            )
            phase_mu = pt.where(
                start,
                0.0,
                previous_phase
                + (previous_interval - previous_period)
                - anchored * phase_gain * previous_phase,
            )
            pm.Potential(
                "period_transition",
                pm.logp(pm.Normal.dist(period_mu, period_noise), period_state).sum(),
            )
            pm.Potential(
                "phase_transition",
                pm.logp(pm.Normal.dist(phase_mu, phase_noise), phase_state).sum(),
            )
            mu = period_state + phase_state
        else:
            raise ValueError("model_name must be M0, M1, M2, or M3")
        pm.StudentT("interval_observed", nu=nu, mu=mu, sigma=sigma, observed=interval, dims="observation")
    return model


def build_proposal_model(
    model_name: str,
    data: dict[str, np.ndarray],
    *,
    prior_period_seconds: float | None = None,
) -> Any:
    """Version 20261008: coherent M0-M3 likelihood with training-only priors.

    The legacy builder remains available. M3 now has standard-normal state
    innovations, giving one normalized initial/transition distribution per state.
    This supports population prediction after an entire group is removed. With
    no explicit protocol scale the median is computed only from this fit's data;
    callers must then refit every fold rather than reuse full-fit PSIS scores.
    """
    import pymc as pm
    import pytensor
    import pytensor.tensor as pt

    if model_name not in {"M0", "M1", "M2", "M3"}:
        raise ValueError("model_name must be M0, M1, M2, or M3")
    interval = data["interval"]
    scale = float(np.median(interval) if prior_period_seconds is None else prior_period_seconds)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Prior period scale must be finite and positive")
    subject_count = int(data["subject_count"])
    with pm.Model(coords={"observation": np.arange(interval.size), "subject": data["subject_labels"]}) as model:
        population = pm.Normal("population_log_period", np.log(scale), 1.5)
        between = pm.HalfNormal("between_subject_sd", 0.5)
        offset = pm.Normal("subject_offset", 0, 1, dims="subject")
        period = pm.Deterministic("subject_period", pt.exp(population + between * offset), dims="subject")
        baseline = period[data["subject_index"]]
        sigma = pm.HalfNormal("sigma", 0.5 * scale)
        nu = pm.Deterministic("nu", pm.Exponential("nu_minus_two", 1 / 10) + 2)
        if model_name in {"M0", "M1", "M2"}:
            mu = baseline
            if model_name in {"M1", "M2"}:
                phi = pm.Normal("interval_ar", 0, 0.5)
                mu = baseline + phi * (data["previous_interval"] - baseline)
            if model_name == "M2":
                gain = pm.Normal("asynchrony_correction", 0, 0.5)
                mu = mu + gain * data["previous_asynchrony"]
            mu = pt.where(data["sequence_start"], baseline, mu)
        else:
            phase_gain = pm.Beta("phase_reset_gain", 2, 2)
            period_gain = pm.Beta("period_reset_gain", 2, 2)
            phase_noise = pm.HalfNormal("phase_noise", 0.25 * scale)
            period_noise = pm.HalfNormal("period_noise", 0.10 * scale)
            period_innovation = pm.Normal("period_innovation", 0, 1, dims="observation")
            phase_innovation = pm.Normal("phase_innovation", 0, 1, dims="observation")

            def transition(base, start, prev_interval, anchor, pe, ph, prev_period, prev_phase,
                           p_gain, ph_gain, p_noise, ph_noise):
                next_period = pt.where(start, base, prev_period - anchor * p_gain * prev_phase)
                next_phase = pt.where(start, 0.0, prev_phase + prev_interval - prev_period
                                      - anchor * ph_gain * prev_phase)
                return next_period + p_noise * pe, next_phase + ph_noise * ph

            states, _ = pytensor.scan(
                fn=transition,
                sequences=[baseline, pt.as_tensor_variable(data["sequence_start"]),
                           pt.as_tensor_variable(data["previous_interval"]),
                           pt.as_tensor_variable(data["anchored"].astype(float)),
                           period_innovation, phase_innovation],
                outputs_info=[pt.as_tensor_variable(np.float64(scale)),
                              pt.as_tensor_variable(np.float64(0.0))],
                non_sequences=[period_gain, phase_gain, period_noise, phase_noise],
                strict=True,
            )
            pm.Deterministic("period_state", states[0], dims="observation")
            pm.Deterministic("phase_state", states[1], dims="observation")
            mu = states[0] + states[1]
        pm.Deterministic("interval_mean", mu, dims="observation")
        pm.StudentT("interval_observed", nu=nu, mu=mu, sigma=sigma,
                    observed=interval, dims="observation")
    return model
