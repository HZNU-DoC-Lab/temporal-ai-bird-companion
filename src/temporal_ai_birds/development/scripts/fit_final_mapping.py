#!/usr/bin/env python3
"""Fit the selected artificial mapping and emit frozen biological predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from timing_geometry.config import load_yaml
from timing_geometry.features import fit_predictor_spec, merge_artificial_tables, transform_predictors
from timing_geometry.mapping import RidgeMapping, SparseVariationalGPMapping, Standardizer
from timing_geometry.seeding import child_seed


def aggregate_predictions(
    biological: pd.DataFrame,
    mean: np.ndarray,
    variance: np.ndarray,
    geometry_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for dataset_id, indices in biological.groupby("dataset_id", sort=True).groups.items():
        selected = np.asarray(list(indices), dtype=int)
        row: dict[str, object] = {
            "dataset_id": dataset_id,
            "placement_draws": int(selected.size),
        }
        for column_index, geometry_name in enumerate(geometry_columns):
            draw_means = mean[selected, column_index]
            total_variance = np.mean(variance[selected, column_index]) + np.var(
                draw_means, ddof=1 if selected.size > 1 else 0
            )
            row[f"predicted_{geometry_name}_z"] = float(np.mean(draw_means))
            row[f"predicted_{geometry_name}_sd_z"] = float(np.sqrt(max(total_variance, 0.0)))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--behaviour", required=True)
    parser.add_argument("--biological-predictors", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--config", default="config/study.yaml")
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = load_yaml(args.config)
    geometry_columns = config["confirmatory"]["geometry_order"]
    artificial = merge_artificial_tables(
        pd.read_parquet(args.geometry), pd.read_parquet(args.behaviour)
    )
    biological = pd.read_parquet(args.biological_predictors).reset_index(drop=True)
    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    spec = fit_predictor_spec(artificial)
    if spec.as_dict() != selection["predictor_spec"]:
        raise RuntimeError("Predictor specification differs from mapping-selection artifact")
    x = transform_predictors(artificial, spec)
    x_bio = transform_predictors(biological, spec)
    y = artificial[geometry_columns].to_numpy(float)
    if np.any(~np.isfinite(y)):
        raise ValueError("Artificial geometry contains missing confirmatory indices")
    x_scaler = Standardizer.fit(x, allow_constant=True)
    y_scaler = Standardizer.fit(y)
    train_x = x_scaler.transform(x)
    train_y = y_scaler.transform(y)
    bio_x = x_scaler.transform(x_bio)
    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)

    estimator = selection["selected_estimator"]
    if estimator == "ridge":
        model = RidgeMapping.fit(train_x, train_y, float(selection["ridge_penalty"]))
        predicted = model.predict(bio_x)
        residual = train_y - model.predict(train_x)
        variance = np.broadcast_to(np.var(residual, axis=0, ddof=1), predicted.shape).copy()
        np.savez_compressed(
            output / "mapping_parameters.npz",
            estimator="ridge",
            penalty=model.penalty,
            coefficients=model.coefficients,
            intercept=model.intercept,
        )
    elif estimator == "sparse_variational_gp":
        gp_config = config["mapping"]["gp"]
        seed = child_seed(config["master_seed"], "mapping_final")
        import torch
        torch.manual_seed(seed)
        inducing = SparseVariationalGPMapping.initialize_inducing_points(
            train_x, gp_config["inducing_points"], seed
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
        predicted, variance = model.predict(bio_x, device=args.device)
        import torch

        torch.save(
            {
                "estimator": estimator,
                "model_state": model.model.state_dict(),
                "likelihood_state": model.likelihood.state_dict(),
                "inducing_points": inducing,
                "seed": seed,
            },
            output / "mapping_parameters.pt",
        )
    else:
        raise ValueError(f"Unknown selected estimator: {estimator}")

    predictions = aggregate_predictions(
        biological, predicted, variance, geometry_columns
    )
    predictions.to_parquet(output / "biological_predictions.parquet", index=False)
    marginal = predictions[["dataset_id", "placement_draws"]].copy()
    for geometry_name in geometry_columns:
        marginal[f"predicted_{geometry_name}_z"] = 0.0
        marginal[f"predicted_{geometry_name}_sd_z"] = 0.0
    marginal.to_parquet(output / "marginal_mean_predictions.parquet", index=False)
    standardization = {
        "geometry_order": geometry_columns,
        "artificial_geometry_mean": y_scaler.mean.tolist(),
        "artificial_geometry_scale": y_scaler.scale.tolist(),
        "predictor_mean": x_scaler.mean.tolist(),
        "predictor_scale": x_scaler.scale.tolist(),
        "predictor_spec": spec.as_dict(),
        "selected_estimator": estimator,
    }
    (output / "artificial_standardization.json").write_text(
        json.dumps(standardization, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
