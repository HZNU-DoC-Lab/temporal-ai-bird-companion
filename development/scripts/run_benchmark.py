#!/usr/bin/env python3
"""Run mechanistic benchmark jobs for one or all indexed demand cells."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from timing_geometry.seeding import child_seed
from timing_geometry.simulation.benchmark import FAMILIES, fit_and_evaluate_family
from timing_geometry.simulation.task import DemandCell


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--master-seed", type=int, default=20260819)
    parser.add_argument("--train-trials", type=int, default=5000)
    parser.add_argument("--evaluation-trials", type=int, default=2000)
    parser.add_argument("--complexity-penalty", type=float, default=0.001)
    parser.add_argument("--cell-index", type=int)
    args = parser.parse_args()
    index = pd.read_csv(args.index, sep="\t").drop_duplicates("demand_cell_id")
    index = index.sort_values("demand_cell_id").reset_index(drop=True)
    if args.cell_index is not None:
        if not 0 <= args.cell_index < len(index):
            raise SystemExit(f"cell-index must be in [0, {len(index) - 1}]")
        index = index.iloc[[args.cell_index]]
    rows: list[dict[str, object]] = []
    for _, row in index.iterrows():
        cell = DemandCell(
            int(row.recurrence_depth),
            float(row.anchoring_probability),
            float(row.base_interval_seconds),
            str(row.sequence_template),
        )
        for family in FAMILIES:
            rows.append(
                fit_and_evaluate_family(
                    cell,
                    family,
                    train_trials=args.train_trials,
                    evaluation_trials=args.evaluation_trials,
                    seed=child_seed(args.master_seed, "benchmark", cell.cell_id, family),
                    complexity_penalty=args.complexity_penalty,
                )
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
