#!/usr/bin/env python3
"""Custodian-side geometry computation from a canonical NPZ state bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from timing_geometry.config import load_yaml
from timing_geometry.controls import circular_shift_trials, permute_features_within_time
from timing_geometry.geometry import compute_geometry_indices
from timing_geometry.seeding import child_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--config", default="config/study.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-controls", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)
    bundle = np.load(args.states, allow_pickle=False)
    required = {
        "states",
        "dt_seconds",
        "boundary_indices",
        "condition_mean_states",
        "condition_intervals_seconds",
        "condition_labels",
        "midpoint_indices",
    }
    missing = required - set(bundle.files)
    if missing:
        raise ValueError("State bundle missing: " + ", ".join(sorted(missing)))
    states = bundle["states"]
    kwargs = {
        "states": states,
        "dt_seconds": float(np.asarray(bundle["dt_seconds"]).item()),
        "boundary_indices": bundle["boundary_indices"],
        "training_states": bundle["training_states"] if "training_states" in bundle else None,
        "condition_mean_states": bundle["condition_mean_states"] if "condition_mean_states" in bundle else None,
        "condition_intervals_seconds": bundle["condition_intervals_seconds"] if "condition_intervals_seconds" in bundle else None,
        "midpoint_indices": bundle["midpoint_indices"] if "midpoint_indices" in bundle else None,
        "variance_threshold": config["geometry"]["pca_variance_threshold"],
        "max_components": config["geometry"]["pca_max_components"],
        "linear_dynamics_ridge": config["geometry"]["linear_dynamics_ridge"],
    }
    indices = compute_geometry_indices(**kwargs)
    payload: dict[str, object] = {"dataset_id": args.dataset_id, **indices}
    if args.run_controls:
        control_count = int(config["geometry"]["control_realisations"])
        seed = child_seed(config["master_seed"], "geometry_controls", args.dataset_id)
        labels = bundle["condition_labels"]
        unique_labels = np.unique(labels)
        if unique_labels.size != bundle["condition_intervals_seconds"].size:
            raise ValueError("condition_labels do not match condition intervals")
        control_values = {
            "phase_shift": {name: [] for name in indices},
            "feature_permutation": {name: [] for name in indices},
        }
        training = bundle["training_states"] if "training_states" in bundle else states
        for control_name in control_values:
            rng = np.random.default_rng(child_seed(seed, control_name))
            transform = (
                circular_shift_trials
                if control_name == "phase_shift"
                else permute_features_within_time
            )
            for _ in range(control_count):
                controlled_states = transform(states, rng)
                controlled_training = transform(training, rng)
                controlled_means = np.asarray(
                    [controlled_states[labels == label].mean(axis=0) for label in unique_labels]
                )
                controlled = compute_geometry_indices(
                    controlled_states,
                    dt_seconds=kwargs["dt_seconds"],
                    boundary_indices=kwargs["boundary_indices"],
                    training_states=controlled_training,
                    condition_mean_states=controlled_means,
                    condition_intervals_seconds=kwargs["condition_intervals_seconds"],
                    midpoint_indices=kwargs["midpoint_indices"],
                    variance_threshold=kwargs["variance_threshold"],
                    max_components=kwargs["max_components"],
                    linear_dynamics_ridge=kwargs["linear_dynamics_ridge"],
                )
                for name, value in controlled.items():
                    control_values[control_name][name].append(value)
        payload["control_quantiles"] = {
            control_name: {
                name: float(np.quantile(values, config["geometry"]["informative_control_quantile"]))
                for name, values in metrics.items()
            }
            for control_name, metrics in control_values.items()
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
