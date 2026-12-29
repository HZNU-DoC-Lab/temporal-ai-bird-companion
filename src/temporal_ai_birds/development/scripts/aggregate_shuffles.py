#!/usr/bin/env python3
"""Require and combine all 1,000 registered demand-shuffle mappings."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


from timing_geometry.artifact_inputs import (input_root as artifact_input_root, input_path as artifact_input_path, input_glob as artifact_input_glob, input_exists as artifact_input_exists, input_is_dir as artifact_input_is_dir)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--expected", type=int, default=1000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    files = sorted(artifact_input_glob(artifact_input_root(args.directory), 'shuffle-*.parquet', recursive=False))
    if len(files) != args.expected:
        raise SystemExit(f"Expected {args.expected} shuffle files, found {len(files)}")
    table = pd.concat([pd.read_parquet(artifact_input_path(path)) for path in files], ignore_index=True)
    ids = sorted(table["shuffle_id"].unique().tolist())
    if ids != list(range(args.expected)):
        raise SystemExit("Shuffle IDs are incomplete or duplicated")
    output = artifact_input_root(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
