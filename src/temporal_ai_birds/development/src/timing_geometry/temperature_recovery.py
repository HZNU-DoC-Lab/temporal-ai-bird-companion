"""Distinct-cohort temperature evidence, not the unobserved temperature×task geometry.

The Figshare archive contains awake discrimination choices under temperature,
anesthetized evoked spikes under temperature, and chronic awake spikes without
temperature. They must never be joined. Temperatures are TED SETPOINTS in Celsius,
not measured tissue temperatures; intervals are presented stimuli, not productions.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

DATASET_DOI = "10.6084/m9.figshare.22341265.v2"
BEHAVIOR_SHA256 = "12a1211a780d76e6b9e1d68c9f13b56aae6b4d476283346b61b7e32ea4d24478"
SCHEMA = "distinct-cohort-temperature-recovery-20261008-v1"
REQUIRED = {
    "experimental_variable", "task_variant", "rat_name", "session_date", "session_idx",
    "session_trial", "block_idx", "temperature", "boundary", "stimulus", "choice_long",
    "implant_version", "target_area",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pinned_behavior(path: Path) -> pd.DataFrame:
    """Fail closed on a changed source version; fixture functions accept dataframes."""
    if sha256(path) != BEHAVIOR_SHA256:
        raise ValueError("behavior.csv does not match the pinned Figshare v2 SHA256")
    return pd.read_csv(path)


def prepare_behavior(table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing = REQUIRED - set(table)
    if missing:
        raise ValueError("Missing source fields: " + ", ".join(sorted(missing)))
    frame = table.copy()
    if frame[["rat_name", "session_date", "task_variant", "experimental_variable"]].isna().any().any():
        raise ValueError("Missing animal/session/task/experiment identifiers")
    # The source's trial identifier is unique within animal/date, not within block.
    if frame.duplicated(["rat_name", "session_date", "session_trial"]).any():
        raise ValueError("Duplicate animal/session/trial rows")
    if not frame.choice_long.isin([0, 1]).all():
        raise ValueError("Choices must be binary observed choices, not probabilities")
    for field in ["stimulus", "boundary", "temperature", "block_idx", "session_trial", "session_idx"]:
        frame[field] = pd.to_numeric(frame[field], errors="raise")
    if not np.isfinite(frame[["stimulus", "boundary", "session_trial"]]).all().all():
        raise ValueError("Nonfinite interval or trial identifier")
    if (frame[["stimulus", "boundary"]] <= 0).any().any():
        raise ValueError("Stimulus and boundary must be positive milliseconds")
    candidate = frame.loc[frame.experimental_variable.eq("temperature")].copy()
    # NaN temperatures denote training/surgery baselines, not control treatment.
    labeled = candidate.temperature.notna()
    if not np.isfinite(candidate.loc[labeled, "temperature"]).all():
        raise ValueError("Nonfinite temperature setpoint")
    selected = candidate.loc[labeled & candidate.session_idx.gt(0)].copy()
    if selected[["target_area", "implant_version", "block_idx"]].isna().any().any():
        raise ValueError("Manipulation trial lacks target, implant, or block identifiers")
    if (not np.isfinite(selected[["block_idx", "session_idx", "session_trial"]]).all().all()
            or (selected[["block_idx", "session_idx", "session_trial"]] <= 0).any().any()
            or (selected[["block_idx", "session_idx", "session_trial"]] % 1 != 0).any().any()):
        raise ValueError("Manipulation block/session/trial indices must be finite positive integers")
    if (selected.groupby(["rat_name", "session_date"]).boundary.nunique() > 1).any():
        raise ValueError("Varying boundary within a temperature session is unsupported")
    if not selected.temperature.isin([15, 25, 36, 42]).all():
        raise ValueError("Unknown temperature setpoint for pinned awake behavior source")
    if not selected.task_variant.isin(["fixation", "nofixation"]).all():
        raise ValueError("Unsupported timing task variant")
    if not selected.target_area.isin(["DS", "M1"]).all():
        raise ValueError("Unsupported target area")
    selected["session_id"] = list(zip(selected.rat_name.astype(str), selected.session_date.astype(str)))
    receipt = {
        "source_rows": len(frame), "source_animals": int(frame.rat_name.nunique()),
        "source_animal_sessions": len(frame[["rat_name", "session_date"]].drop_duplicates()),
        "temperature_experiment_rows": len(candidate),
        "excluded_unlabeled_training_rows": int((~labeled).sum()),
        "excluded_labeled_nonmanipulation_rows": int((labeled & candidate.session_idx.le(0)).sum()),
        "qualified_rows": len(selected), "qualified_animals": int(selected.rat_name.nunique()),
        "qualified_animal_sessions": len(selected[["rat_name", "session_date"]].drop_duplicates()),
        "clock": "stimulus and choice/response delays in ms; no absolute neural recording clock",
        "temperature_semantics": "TED setpoint Celsius, not measured tissue temperature",
        "session_index_semantics": "README: -1 last pre-surgery training, 0 last training before first manipulation, 1-6 manipulation sessions",
    }
    return selected, receipt


def paired_trials(frame: pd.DataFrame, comparison: float, control: float = 36.0) -> pd.DataFrame:
    """Keep only animal×date×implant sessions with both actual conditions.

    Implant versions are separate analyses; sessions never bridge cohorts, areas,
    task variants, or category boundaries. Non-overlapping stimulus support is
    removed: the comparison must be interpolative, not a duration extrapolation.
    """
    pair = frame.loc[frame.temperature.isin([control, comparison])].copy()
    keys = ["task_variant", "target_area", "implant_version", "rat_name", "session_date", "boundary"]
    parts = []
    for _, session in pair.groupby(keys, dropna=False, sort=True):
        levels = set(session.temperature)
        if levels != {control, comparison}:
            continue
        common = set(session.loc[session.temperature.eq(control), "stimulus"]) & set(
            session.loc[session.temperature.eq(comparison), "stimulus"]
        )
        retained = session.loc[session.stimulus.isin(common)]
        if len(common) >= 3 and retained.choice_long.nunique() == 2:
            parts.append(retained)
    return pd.concat(parts, ignore_index=True) if parts else pair.iloc[:0].copy()


def design_matrix(frame: pd.DataFrame, comparison: float, flexible: bool = False):
    """Session intercepts nested in animal, stimulus, temperature and block drift."""
    session_codes, sessions = pd.factorize(frame.session_id, sort=True)
    intercepts = np.eye(len(sessions))[session_codes]
    log_duration = np.log(frame.stimulus.to_numpy(float) / frame.boundary.to_numpy(float))
    condition = frame.temperature.eq(comparison).to_numpy(float)
    # Block effects cannot be saturated: condition is block-assigned. A prespecified
    # linear within-session order drift is identifiable when conditions interleave.
    block = frame.block_idx.to_numpy(float)
    centered = np.empty_like(block)
    for code in range(len(sessions)):
        mask = session_codes == code
        values = block[mask]
        span = float(np.ptp(values))
        centered[mask] = (values - values.mean()) / (span if span > 0 else 1)
    matrix = np.column_stack([intercepts, log_duration, condition, centered])
    if flexible:
        matrix = np.column_stack([matrix, condition * log_duration])
    # Remove only identically-zero drift, never a condition/temperature column.
    drift_index = len(sessions) + 2
    drift_used = bool(np.ptp(centered) > 0)
    if not drift_used:
        matrix = np.delete(matrix, drift_index, axis=1)
    return matrix, len(sessions), drift_used


def _fit_logit(matrix: np.ndarray, choices: np.ndarray) -> dict:
    if len(choices) <= matrix.shape[1] + 2 or np.linalg.matrix_rank(matrix) < matrix.shape[1]:
        return {"status": "NOT_ESTIMABLE", "reason": "rank deficiency or insufficient trials"}
    if len(np.unique(choices)) != 2 or not np.isfinite(matrix).all():
        return {"status": "NOT_ESTIMABLE", "reason": "nonfinite design or no choice variation"}

    def objective(beta):
        logits = matrix @ beta
        return float(np.sum(np.logaddexp(0, logits) - choices * logits)), matrix.T @ (expit(logits) - choices)

    fitted = minimize(objective, np.zeros(matrix.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 2500, "ftol": 1e-12, "gtol": 1e-7})
    beta = fitted.x
    prob = expit(matrix @ beta)
    information = matrix.T @ ((prob * (1 - prob))[:, None] * matrix)
    eig = np.linalg.eigvalsh(information)
    gradient = float(np.max(np.abs(objective(beta)[1])))
    if (not fitted.success or not np.isfinite(beta).all() or np.max(np.abs(beta)) > 50
            or not np.isfinite(gradient) or gradient > 1e-3
            or eig[0] <= max(1e-8, eig[-1] * 1e-10)):
        return {"status": "NOT_ESTIMABLE", "reason": "separation, singular information or optimizer failure",
                "optimizer_message": str(fitted.message)}
    return {"status": "ESTIMATED", "coefficients": beta, "negative_log_likelihood": float(fitted.fun),
            "max_abs_gradient": gradient,
            "information_condition_number": float(eig[-1] / eig[0])}


def fit_animal(frame: pd.DataFrame, comparison: float) -> dict:
    if frame.rat_name.nunique() != 1:
        raise ValueError("Animal fits cannot pool animals")
    basic = {"animal_id": str(frame.rat_name.iloc[0]), "n_trials": len(frame),
             "n_sessions": int(frame.session_id.nunique()), "comparison_setpoint_c": comparison,
             "control_setpoint_c": 36.0}
    matrix, nsessions, drift_used = design_matrix(frame, comparison)
    basic["block_order_drift_used"] = drift_used
    fit = _fit_logit(matrix, frame.choice_long.to_numpy(float))
    if fit["status"] != "ESTIMATED":
        return {**basic, **fit}
    coef = fit.pop("coefficients")
    slope, delta = float(coef[nsessions]), float(coef[nsessions + 1])
    if slope <= 0:
        return {**basic, "status": "NOT_ESTIMABLE", "reason": "nonpositive stimulus-choice slope"}
    logratio = -delta / slope
    if not np.isfinite(logratio) or abs(logratio) > 5:
        return {**basic, "status": "NOT_ESTIMABLE", "reason": "unstable PSE ratio"}
    output = {**basic, **fit, "stimulus_log_duration_slope": slope, "temperature_logit_shift": delta,
              "log_pse_ratio": logratio, "pse_ratio": float(np.exp(logratio)),
              "interpretation": "PSE ratio versus 36C setpoint; >1 needs longer presented stimulus"}
    _, sessions = pd.factorize(frame.session_id, sort=True)
    support = []
    for code, session_id in enumerate(sessions):
        session = frame.loc[frame.session_id.map(lambda item: item == session_id)]
        lower = float(np.log(session.stimulus.min() / session.boundary.iloc[0]))
        upper = float(np.log(session.stimulus.max() / session.boundary.iloc[0]))
        control_crossing = float(-coef[code] / slope)
        comparison_crossing = float((-coef[code] - delta) / slope)
        supported = lower <= control_crossing <= upper and lower <= comparison_crossing <= upper
        control_log_ms = float(np.log(session.boundary.iloc[0]) + control_crossing)
        comparison_log_ms = float(np.log(session.boundary.iloc[0]) + comparison_crossing)
        support.append({"session_id": list(session_id), "common_stimulus_ms": sorted(map(float, session.stimulus.unique())),
                        "control_pse_ms": float(np.exp(control_log_ms)) if -700 < control_log_ms < 700 else None,
                        "comparison_pse_ms": float(np.exp(comparison_log_ms)) if -700 < comparison_log_ms < 700 else None,
                        "crossings_within_common_support": bool(supported)})
    output["session_pse_support"] = support
    output["n_extrapolated_sessions"] = sum(not row["crossings_within_common_support"] for row in support)
    output["pse_support_status"] = "WITHIN_COMMON_SUPPORT" if output["n_extrapolated_sessions"] == 0 else "EXTRAPOLATED"
    # A clock-speed-only psychometric shift predicts parallel slopes. Report a
    # separate descriptive flexible-slope sensitivity, never assert that hypothesis.
    flexible_matrix, _, _ = design_matrix(frame, comparison, flexible=True)
    sensitivity = _fit_logit(flexible_matrix, frame.choice_long.to_numpy(float))
    if sensitivity["status"] == "ESTIMATED":
        alternative = sensitivity.pop("coefficients")
        control_slope = float(alternative[nsessions])
        comp_slope = control_slope + float(alternative[-1])
        if control_slope > 0 and comp_slope > 0:
            session_shifts = ((-alternative[:nsessions] - alternative[nsessions + 1]) / comp_slope
                              + alternative[:nsessions] / control_slope)
            flexible_shift = float(np.mean(session_shifts))
            if np.isfinite(flexible_shift) and abs(flexible_shift) <= 5:
                output["flexible_slope_sensitivity"] = {
                    **sensitivity, "control_slope": control_slope, "comparison_slope": comp_slope,
                    "log_pse_ratio": flexible_shift, "pse_ratio": float(np.exp(flexible_shift)),
                    "deviance_improvement": float(max(0, 2 * (fit["negative_log_likelihood"]
                                                             - sensitivity["negative_log_likelihood"]))),
                    "uncertainty": "descriptive; no iid-trial likelihood-ratio p-value",
                }
        else:
            output["flexible_slope_sensitivity"] = {"status": "NOT_ESTIMABLE", "reason": "nonpositive slope"}
    else:
        output["flexible_slope_sensitivity"] = sensitivity
    return output


def summarize_animals(results: list[dict], bootstrap: int = 1000, seed: int = 20261008) -> dict:
    if bootstrap < 100:
        raise ValueError("At least 100 animal bootstrap replicates are required")
    accepted = [row for row in results if row["status"] == "ESTIMATED"]
    if len({row["animal_id"] for row in accepted}) != len(accepted):
        raise ValueError("Animal summary requires one effect per animal")
    values = np.asarray([row["log_pse_ratio"] for row in accepted], float)
    if not len(values) or not np.isfinite(values).all():
        return {"status": "NOT_ESTIMABLE", "n_animals": 0, "reason": "no finite animal effects"}
    mean = float(np.mean(values))
    output = {"status": "ESTIMATED", "n_animals": len(values), "mean_log_pse_ratio": mean,
              "geometric_mean_pse_ratio": float(np.exp(mean)), "weighting": "equal animal, not trial count",
              "uncertainty_unit": "animal; session effects nested within each animal fit",
              "small_n_warning": "Exploratory component; small animal n and no multiplicity-adjusted confirmatory claim"}
    output["n_attempted_animals"] = len(results)
    output["n_failed_animals"] = len(results) - len(accepted)
    output["n_animals_with_extrapolated_pse"] = sum(row.get("n_extrapolated_sessions", 0) > 0 for row in accepted)
    output["exclusion_rule"] = "numeric/identifiability failures only, never effect direction; extrapolated effects retained and flagged"
    if output["n_animals_with_extrapolated_pse"]:
        output["support_status"] = "EXPLORATORY_WITH_EXTRAPOLATION"
    if len(values) >= 2:
        rng = np.random.default_rng(seed)
        means = values[rng.integers(0, len(values), size=(bootstrap, len(values)))].mean(axis=1)
        lo, hi = np.quantile(means, [0.025, 0.975])
        output.update({"bootstrap_replicates": bootstrap, "bootstrap_seed": seed,
                       "bootstrap_log_pse_ratio_interval_95": [float(lo), float(hi)],
                       "bootstrap_pse_ratio_interval_95": [float(np.exp(lo)), float(np.exp(hi))]})
    else:
        output["uncertainty_status"] = "NOT_ESTIMABLE_ONE_ANIMAL"
    return output


def analyze_behavior(table: pd.DataFrame, *, plan_only: bool = False,
                     bootstrap: int = 1000, seed: int = 20261008) -> dict:
    frame, counts = prepare_behavior(table)
    strata = []
    for key, cohort in frame.groupby(["task_variant", "target_area", "implant_version"], sort=True):
        for temp in [15.0, 25.0, 42.0]:
            pair = paired_trials(cohort, float(temp))
            entry = {"task_variant": key[0], "target_area": key[1], "implant_version": key[2],
                     "comparison_setpoint_c": float(temp), "control_setpoint_c": 36.0,
                     "n_source_pair_trials": int(cohort.temperature.isin([36.0, temp]).sum()),
                     "n_qualified_paired_trials": len(pair), "n_animals": int(pair.rat_name.nunique()),
                     "n_animal_sessions": int(pair.session_id.nunique()),
                     "n_excluded_unpaired_or_unsupported_trials": int(cohort.temperature.isin([36.0, temp]).sum()) - len(pair),
                     "available_setpoints_c": sorted(map(float, cohort.temperature.unique())),
                     "stimulus_ms": sorted(map(float, pair.stimulus.unique()))}
            if pair.empty:
                reason = "comparison setpoint unavailable" if temp not in set(cohort.temperature) else "no sessions with shared temperature and stimulus support"
                entry.update(status="NOT_ESTIMABLE", reason=reason)
            elif plan_only:
                entry["status"] = "QUALIFIED_NOT_RUN"
            else:
                animals = [fit_animal(animal, float(temp)) for _, animal in pair.groupby("rat_name", sort=True)]
                summary = summarize_animals(animals, bootstrap=bootstrap, seed=seed)
                entry.update(status=summary["status"], animal_fits=animals, equal_animal_summary=summary)
            strata.append(entry)
    return {
        "schema": SCHEMA, "status": "PLAN_ONLY" if plan_only else "ANALYZED",
        "dataset_doi": DATASET_DOI, "source_behavior_sha256": BEHAVIOR_SHA256,
        "counts": counts, "awake_temperature_behavior": strata,
        "estimand": "within-animal/session presented-interval choice psychometric shifts",
        "model": "unpenalized logit with animal-specific slope and temperature effect, session intercepts, centered block-order drift",
        "acute_temperature_neural": {"status": "PLAN_ONLY", "reason": "evoked spikes under anesthesia, not awake timing; establish trial exposure and unit coverage before neural estimators"},
        "chronic_timing_geometry": {"status": "SEPARATE_EXISTING_SOURCE", "reason": "awake timing neural recordings have no temperature condition"},
        "original_temperature_by_task_six_index": {"status": "NOT_ESTIMABLE", "reason": "no simultaneous awake temperature×timing neural recordings in this archive"},
        "prohibited_inference": "No joins or temperature labels transferred across acute, chronic, behavior or tracking cohorts; no mediation or temperature-dependent awake geometry claim",
        "scheduled_fit_forecast": {"animal_pair_models": sum(2 * row["n_animals"] for row in strata),
                                   "bootstrap": "resample animal-effect arrays only; no repeated all-trial refits",
                                   "cohort_n": "same animals appear in temperature contrasts; do not sum contrast n"},
    }
