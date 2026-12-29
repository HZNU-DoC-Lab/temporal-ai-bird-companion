#!/usr/bin/env python3
"""Train one indexed network job."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from timing_geometry.config import load_yaml
from timing_geometry.simulation.task import DemandCell
from timing_geometry.simulation.training import TrainingSettings, train_network
from timing_geometry.simulation.numerical_policy import LEGACY_POLICY, STRICT_POLICY, QUALIFICATION_POLICY


def resolve_numerical_policy(config, profile, explicit_policy=None, explicit_receipt=None):
    overrides = config['execution_profiles'][profile]
    configured_policy = overrides.get('numerical_policy', LEGACY_POLICY)
    if explicit_policy is not None and explicit_policy != configured_policy:
        raise ValueError('Explicit numerical policy differs from the configured cohort policy')
    policy = configured_policy
    receipt = explicit_receipt or overrides.get('numerical_policy_receipt')
    if policy == QUALIFICATION_POLICY or policy not in (LEGACY_POLICY, STRICT_POLICY):
        raise ValueError('Production CLI cannot use unqualified/candidate numerical policy')
    if policy == STRICT_POLICY and not receipt:
        raise ValueError('Production strict policy requires a qualification receipt')
    return policy, receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--config", default="config/study.yaml")
    parser.add_argument("--profile", choices=["smoke", "pilot", "full"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--control-family",
        choices=[
            "primary", "untrained", "explicit_tempo", "fixed_tempo", "explicit_target_position"
        ],
        default="primary",
    )
    parser.add_argument("--device")
    parser.add_argument('--numerical-policy', choices=[LEGACY_POLICY, STRICT_POLICY])
    parser.add_argument('--numerical-policy-receipt')
    args = parser.parse_args()

    table = pd.read_csv(args.index, sep="\t")
    selected = table[table["job_id"] == args.job_id]
    if len(selected) != 1:
        raise SystemExit(f"Expected exactly one index row for {args.job_id}, found {len(selected)}")
    row = selected.iloc[0]
    config = load_yaml(args.config)
    network = config["network"]
    task = config["task_generator"]
    overrides = config["execution_profiles"][args.profile]
    numerical_policy, numerical_receipt = resolve_numerical_policy(
        config, args.profile, args.numerical_policy, args.numerical_policy_receipt,
    )
    settings = TrainingSettings(
        master_seed=config["master_seed"],
        hidden_units=int(overrides.get("hidden_units", network["hidden_units"])),
        dt_seconds=float(task["dt_seconds"]),
        tau_seconds=float(network["rate_time_constant_seconds"]),
        spectral_radius=float(network["initial_spectral_radius"]),
        batch_size=int(overrides.get("batch_size", network["batch_size"])),
        microbatch_size=int(overrides.get("microbatch_size", network["microbatch_size"])),
        learning_rate=float(network["learning_rate"]),
        weight_decay=float(network["weight_decay"]),
        gradient_clip_norm=float(network["gradient_clip_norm"]),
        activity_penalty=float(network["activity_penalty"]),
        max_updates=int(overrides.get("max_updates", network["max_updates"])),
        validation_trials=int(overrides.get("validation_trials", network["validation_trials"])),
        early_stopping_patience=int(network["early_stopping_patience_updates"]),
        mixed_precision=bool(network["mixed_precision"]),
        anchor_jitter_fraction=float(task["primary_anchor_jitter_fraction"]),
        input_noise_sd=float(task["primary_input_noise_sd"]),
        tempo_log_sd=float(task["tempo_log_sd"]),
        control_family=args.control_family,
        numerical_policy=numerical_policy,
        numerical_policy_receipt=numerical_receipt,
    )
    cell = DemandCell(
        int(row["recurrence_depth"]),
        float(row["anchoring_probability"]),
        float(row["base_interval_seconds"]),
        str(row["sequence_template"]),
    )
    train_network(
        cell,
        str(row["architecture"]),
        int(row["seed_index"]),
        settings,
        Path(args.output),
        device=args.device,
    )


if __name__ == "__main__":
    main()
