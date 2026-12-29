#!/usr/bin/env python3
"""Fit one leave-one-demand-cell-out SVGP fold for distributed selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from timing_geometry.config import load_yaml
from timing_geometry.features import fit_predictor_spec, merge_artificial_tables, transform_predictors
from timing_geometry.mapping import SparseVariationalGPMapping, Standardizer, group_labels, inner_group_split
from timing_geometry.seeding import child_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--behaviour", required=True)
    parser.add_argument("--fold-index", type=int, required=True)
    parser.add_argument("--config", default="config/study.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = load_yaml(args.config)
    table = merge_artificial_tables(
        pd.read_parquet(args.geometry), pd.read_parquet(args.behaviour)
    )
    geometry_columns = config["confirmatory"]["geometry_order"]
    labels = group_labels(table, config["mapping"]["group_columns"])
    unique = np.unique(labels)
    if not 0 <= args.fold_index < unique.size:
        raise SystemExit(f"fold-index must be in [0, {unique.size - 1}]")
    held_out = unique[args.fold_index]
    train = labels != held_out
    test = ~train
    predictor_spec = fit_predictor_spec(table.loc[train])
    x = transform_predictors(table, predictor_spec)
    y = table[geometry_columns].to_numpy(float)
    x_scaler = Standardizer.fit(x[train], allow_constant=True)
    y_scaler = Standardizer.fit(y[train])
    train_x = x_scaler.transform(x[train])
    train_y = y_scaler.transform(y[train])
    test_x = x_scaler.transform(x[test])
    test_y = y_scaler.transform(y[test])
    gp_config = config["mapping"]["gp"]
    seed = child_seed(config["master_seed"], "mapping_gp_fold", int(args.fold_index))
    import torch
    torch.manual_seed(seed)
    development, validation = inner_group_split(labels, str(held_out), seed)
    inner_spec = fit_predictor_spec(table.loc[development])
    inner_x = transform_predictors(table, inner_spec)
    inner_sx = Standardizer.fit(inner_x[development], allow_constant=True)
    inner_sy = Standardizer.fit(y[development])
    inner_train = inner_sx.transform(inner_x[development])
    inner_targets = inner_sy.transform(y[development])
    inner_inducing = SparseVariationalGPMapping.initialize_inducing_points(inner_train, gp_config["inducing_points"], seed)
    development_model = SparseVariationalGPMapping(inner_train.shape[1], inner_targets.shape[1], inner_inducing)
    development_fit = development_model.fit(
        inner_train, inner_targets,
        x_validation=inner_sx.transform(inner_x[validation]),
        y_validation=inner_sy.transform(y[validation]),
        steps=gp_config["steps"], learning_rate=gp_config["learning_rate"],
        patience=gp_config["early_stopping_patience"], device=args.device)
    selected_steps = max(1, int(development_fit["best_step"]))
    del development_model
    torch.manual_seed(seed)
    inducing = SparseVariationalGPMapping.initialize_inducing_points(
        train_x, gp_config["inducing_points"], seed
    )
    model = SparseVariationalGPMapping(train_x.shape[1], train_y.shape[1], inducing)
    fit = model.fit(
        train_x,
        train_y,
        steps=selected_steps,
        learning_rate=gp_config["learning_rate"],
        patience=selected_steps + 1,
        device=args.device,
    )
    predicted, variance = model.predict(test_x, device=args.device)
    result = {
        "fold_index": args.fold_index,
        "held_out_group": str(held_out),
        "observations": int(test.sum()),
        "mae": float(np.mean(np.abs(test_y - predicted))),
        "mean_predictive_variance": float(np.mean(variance)),
        "best_step": selected_steps,
        "validation_policy": "inner_groups_only_v2",
        "inner_validation_groups": np.unique(labels[validation]).tolist(),
        "training_predictor_spec": predictor_spec.as_dict(),
        "input_sha256": {name: hashlib.sha256(Path(value).read_bytes()).hexdigest()
                         for name, value in {"geometry": args.geometry, "behaviour": args.behaviour, "config": args.config}.items()},
        "seed": seed,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
