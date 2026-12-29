#!/usr/bin/env python3
"""Exploratory legacy six-index scores after input-integrity verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from timing_geometry.scoring import aggregate_permutation_pvalue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observed", required=True)
    parser.add_argument("--predicted", required=True)
    parser.add_argument("--marginal", required=True)
    parser.add_argument("--shuffles", required=True)
    parser.add_argument("--standardization", required=True)
    parser.add_argument("--input-verification", "--unblind-verification", dest="input_verification", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--expected-shuffles", type=int, default=1000)
    parser.add_argument("--coverage")
    args = parser.parse_args()
    standardization = json.loads(Path(args.standardization).read_text(encoding="utf-8"))
    geometry = standardization["geometry_order"]
    mean = np.asarray(standardization["artificial_geometry_mean"], dtype=float)
    scale = np.asarray(standardization["artificial_geometry_scale"], dtype=float)
    if mean.shape != (6,) or scale.shape != (6,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid artificial six-index standardization")
    observed = pd.read_parquet(args.observed)
    predicted = pd.read_parquet(args.predicted)
    marginal = pd.read_parquet(args.marginal)
    shuffles = pd.read_parquet(args.shuffles)
    if shuffles["shuffle_id"].nunique() != args.expected_shuffles:
        raise ValueError(
            f"Expected {args.expected_shuffles} shuffle mappings, found "
            f"{shuffles['shuffle_id'].nunique()}"
        )
    if not Path(args.input_verification).is_file():
        raise SystemExit("Stage-3 input integrity record is missing")
    required_observed = ["dataset_id", *geometry]
    missing = set(required_observed) - set(observed.columns)
    if missing:
        raise ValueError("Observed geometry missing: " + ", ".join(sorted(missing)))
    table = observed[required_observed].merge(
        predicted, on="dataset_id", validate="one_to_one"
    ).merge(
        marginal, on="dataset_id", suffixes=("", "_marginal"), validate="one_to_one"
    )
    if len(table) != len(observed):
        raise ValueError("Frozen predictions do not cover every observed biological dataset")
    observed_z = (table[geometry].to_numpy(float) - mean) / scale
    predicted_z = table[[f"predicted_{name}_z" for name in geometry]].to_numpy(float)
    marginal_z = table[
        [f"predicted_{name}_z_marginal" for name in geometry]
    ].to_numpy(float)
    if len(table) == 0 or not np.isfinite(observed_z).all() or not np.isfinite(predicted_z).all() or not np.isfinite(marginal_z).all():
        raise ValueError("Prediction scoring requires nonempty finite observed and predicted geometry")
    demand_losses = np.mean(np.abs(observed_z - predicted_z), axis=1)
    marginal_losses = np.mean(np.abs(observed_z - marginal_z), axis=1)
    shuffle_losses = np.empty((shuffles["shuffle_id"].nunique(), len(table)), dtype=float)
    shuffle_ids = sorted(shuffles["shuffle_id"].unique())
    for row_index, shuffle_id in enumerate(shuffle_ids):
        shuffled = shuffles[shuffles["shuffle_id"] == shuffle_id].set_index("dataset_id")
        values = shuffled.loc[
            table["dataset_id"], [f"predicted_{name}_z" for name in geometry]
        ].to_numpy(float)
        shuffle_losses[row_index] = np.mean(np.abs(observed_z - values), axis=1)
    pvalue = aggregate_permutation_pvalue(demand_losses, shuffle_losses)
    dataset_scores = pd.DataFrame(
        {
            "dataset_id": table["dataset_id"],
            "demand_loss": demand_losses,
            "marginal_loss": marginal_losses,
            "improvement_over_marginal": marginal_losses - demand_losses,
        }
    )
    observed_standardized = pd.DataFrame({"dataset_id": table["dataset_id"]})
    for column_index, geometry_name in enumerate(geometry):
        observed_standardized[f"observed_{geometry_name}_z"] = observed_z[:, column_index]
    summary = {
        "research_mode": "exploratory",
        "endpoint": "mean standardized six-index geometry MAE",
        "dataset_count": len(dataset_scores),
        "mean_demand_loss": float(demand_losses.mean()),
        "mean_marginal_loss": float(marginal_losses.mean()),
        "mean_improvement_over_marginal": float((marginal_losses - demand_losses).mean()),
        "conditional_demand_shuffle_tail_fraction": pvalue,
        "shuffle_interpretation": "Fixed real-data estimator/penalty/step selection: conditional shuffle sensitivity, not an exact permutation p-value for a reselected pipeline",
        "interpretation": "Exploratory prediction diagnostic; no hypothesis pass/fail label or downstream scientific gate",
        "provenance": "Previously inspected public datasets; not a blinded external replication",
    }
    if args.coverage:
        summary["input_scope"] = json.loads(Path(args.coverage).read_text(encoding="utf-8"))
    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    dataset_scores.to_parquet(output / "dataset_scores.parquet", index=False)
    observed_standardized.to_parquet(
        output / "observed_standardized_geometry.parquet", index=False
    )
    (output / "primary_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
