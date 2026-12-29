#!/usr/bin/env python3
"""Fit one registered joint-demand-shuffled artificial null mapping."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from timing_geometry.config import load_yaml
from timing_geometry.features import fit_predictor_spec, merge_artificial_tables, transform_predictors
from timing_geometry.mapping import (
    RidgeMapping,
    SparseVariationalGPMapping,
    Standardizer,
    joint_demand_shuffle,
)
from timing_geometry.seeding import child_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--behaviour", required=True)
    parser.add_argument("--biological-predictors", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--shuffle-id", type=int, required=True)
    parser.add_argument("--config", default="config/study.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = load_yaml(args.config)
    if not 0 <= args.shuffle_id < config["confirmatory"]["shuffled_null_count"]:
        raise SystemExit("shuffle-id outside registered range")
    geometry_columns = config["confirmatory"]["geometry_order"]
    artificial = merge_artificial_tables(
        pd.read_parquet(args.geometry), pd.read_parquet(args.behaviour)
    )
    biological = pd.read_parquet(args.biological_predictors).reset_index(drop=True)
    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    seed = child_seed(config["master_seed"], "demand_shuffle", args.shuffle_id)
    shuffled = joint_demand_shuffle(artificial, np.random.default_rng(seed))
    spec = fit_predictor_spec(artificial)
    if spec.as_dict() != selection["predictor_spec"]:
        raise RuntimeError("Predictor specification differs from selection")
    x = transform_predictors(shuffled, spec)
    x_bio = transform_predictors(biological, spec)
    y = artificial[geometry_columns].to_numpy(float)
    x_scaler = Standardizer.fit(x, allow_constant=True)
    y_scaler = Standardizer.fit(y)
    train_x = x_scaler.transform(x)
    train_y = y_scaler.transform(y)
    bio_x = x_scaler.transform(x_bio)
    estimator = selection["selected_estimator"]
    if estimator == "ridge":
        model = RidgeMapping.fit(train_x, train_y, float(selection["ridge_penalty"]))
        predicted = model.predict(bio_x)
    else:
        gp_config = config["mapping"]["gp"]
        gp_seed = child_seed(seed, "gp")
        import torch
        torch.manual_seed(gp_seed)
        inducing = SparseVariationalGPMapping.initialize_inducing_points(
            train_x, gp_config["inducing_points"], gp_seed
        )
        model = SparseVariationalGPMapping(train_x.shape[1], train_y.shape[1], inducing)
        model.fit(
            train_x,
            train_y,
            steps=int(selection.get("gp_refit_steps") or gp_config["steps"]),
            learning_rate=gp_config["learning_rate"],
            patience=gp_config["early_stopping_patience"],
            device=args.device,
        )
        predicted, _ = model.predict(bio_x, device=args.device)
    rows: list[dict[str, object]] = []
    for dataset_id, indices in biological.groupby("dataset_id", sort=True).groups.items():
        selected_indices = np.asarray(list(indices), dtype=int)
        row: dict[str, object] = {"shuffle_id": args.shuffle_id, "dataset_id": dataset_id, "seed": seed}
        for column_index, geometry_name in enumerate(geometry_columns):
            row[f"predicted_{geometry_name}_z"] = float(
                np.mean(predicted[selected_indices, column_index])
            )
        rows.append(row)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
