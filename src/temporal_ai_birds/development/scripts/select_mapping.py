#!/usr/bin/env python3
"""Select SVGP or ridge entirely within artificial data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from timing_geometry.config import load_yaml
from timing_geometry.features import fit_predictor_spec, merge_artificial_tables, transform_predictors
from timing_geometry.mapping import group_labels, nested_table_ridge


from timing_geometry.artifact_inputs import (input_root as artifact_input_root, input_path as artifact_input_path, input_glob as artifact_input_glob, input_exists as artifact_input_exists, input_is_dir as artifact_input_is_dir)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--behaviour", required=True)
    parser.add_argument("--gp-folds", required=True)
    parser.add_argument("--config", default="config/study.yaml")
    parser.add_argument("--profile", choices=["smoke", "pilot", "full"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ridge-scores", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    table = merge_artificial_tables(pd.read_parquet(artifact_input_path(args.geometry)), pd.read_parquet(artifact_input_path(args.behaviour)))
    geometry_columns = config["confirmatory"]["geometry_order"]
    spec = fit_predictor_spec(table)
    labels = group_labels(table, config["mapping"]["group_columns"])
    best_penalty, ridge_scores, ridge_mae = nested_table_ridge(
        table, geometry_columns, labels, config["mapping"]["ridge"]["penalties"], seed=config["master_seed"]
    )
    ridge_output = artifact_input_root(args.ridge_scores)
    ridge_output.parent.mkdir(parents=True, exist_ok=True)
    ridge_scores.to_parquet(ridge_output, index=False)
    gp_rows = [json.loads(artifact_input_path(path).read_text(encoding='utf-8')) for path in artifact_input_glob(artifact_input_root(args.gp_folds), '*.json', recursive=False)]
    required_folds = np.unique(labels).size
    if len(gp_rows) != required_folds:
        if args.profile != "smoke":
            raise SystemExit(f"Expected {required_folds} GP fold scores, found {len(gp_rows)}")
        gp_mae: float | None = None
    else:
        if any(row.get("validation_policy") != "inner_groups_only_v2" for row in gp_rows):
            raise ValueError("GP folds require leakage-repaired inner-only selection")
        expected_hashes = {name: hashlib.sha256(artifact_input_path(artifact_input_root(value)).read_bytes()).hexdigest()
                           for name, value in {"geometry": args.geometry, "behaviour": args.behaviour, "config": args.config}.items()}
        if {row["held_out_group"] for row in gp_rows} != set(np.unique(labels)) or \
                {row["fold_index"] for row in gp_rows} != set(range(required_folds)) or \
                any(row.get("input_sha256") != expected_hashes for row in gp_rows):
            raise ValueError("GP fold identities or source hashes differ from current selection inputs")
        if any(row["held_out_group"] != str(np.unique(labels)[row["fold_index"]]) for row in gp_rows):
            raise ValueError("GP held-out group does not match its fold index")
        if any(not np.isfinite(row["mae"]) or row["observations"] != int(np.sum(labels == row["held_out_group"])) for row in gp_rows):
            raise ValueError("GP scores are nonfinite or do not cover the held-out cell")
        gp_mae = float(np.mean([row["mae"] for row in gp_rows]))
    estimator = "sparse_variational_gp" if gp_mae is not None and gp_mae < ridge_mae else "ridge"
    payload = {
        "selected_estimator": estimator,
        "selection_rule": "lower nested leave-one-demand-cell-out MAE; equal demand-cell weights",
        "validation_policy": "train_only_imputation_nested_groups_v2",
        "ridge_mae": ridge_mae,
        "ridge_penalty": best_penalty,
        "gp_mae": gp_mae,
        "gp_refit_steps": int(np.median([row["best_step"] for row in gp_rows])) if gp_rows else None,
        "gp_folds": len(gp_rows),
        "required_folds": int(required_folds),
        "predictor_spec": spec.as_dict(),
    }
    output = artifact_input_root(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
