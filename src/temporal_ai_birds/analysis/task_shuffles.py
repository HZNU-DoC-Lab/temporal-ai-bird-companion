"""Reproduce Figure 1h from model features with fixed held-out ridge fits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from main_grid import METRICS, basis, fit_predict, prepare, select_penalty

SEED = 20261213
N_SHUFFLES = 1000
KEY = ["architecture", "scope"]
SUMMARY = ["groups", "intact", "null025", "median", "null975", "no_worse"]


def test_design(rows, rng):
    """Row zero is intact. Share one assignment per effective group across architectures."""
    cells = rows.groupby("condition_group").agg(
        base=("base_interval_seconds", "first"),
        count=("recurrence_depth", "first"),
        cue=("anchoring_probability", "first"),
        support=("sequence_template", lambda x: ",".join(sorted(set(x)))),
    )
    identity = ["recurrence_depth", "anchoring_probability", "base_interval_seconds"]
    if (rows.groupby("condition_group")[identity].nunique(dropna=False) != 1).any().any():
        raise ValueError("Inconsistent task descriptors in an effective group")
    index = cells.index.get_indexer(rows.condition_group)
    assignments = np.tile(np.arange(len(cells)), (N_SHUFFLES + 1, 1))
    movable = np.zeros(len(cells), dtype=bool)
    for positions in cells.groupby(["base", "support"]).indices.values():
        if len(positions) > 1:
            movable[positions] = True
            order = np.argsort(rng.random((N_SHUFFLES, len(positions))), axis=1)
            assignments[1:, positions] = positions[order]

    # Recompute the squares and interactions after permuting count and cue jointly.
    take = assignments[:, index]
    duration = np.broadcast_to(np.log(rows.actual_full.to_numpy()), take.shape)
    count = np.log(cells["count"].to_numpy()[take])
    cue = cells.cue.to_numpy()[take]
    indicators = [np.broadcast_to((rows.sequence_template == name).to_numpy(), take.shape)
                  for name in ("alternating", "ordinal")]
    design = np.stack([duration, count, cue, duration**2, count**2, cue**2,
                       duration * count, duration * cue, count * cue, *indicators], axis=-1)
    np.testing.assert_allclose(design[0], basis(rows, "NA"), rtol=0, atol=1e-12)
    return design, movable[index]


def replay(models):
    table, _ = prepare(models)
    x, y = basis(table, "NA"), table[METRICS].to_numpy()
    groups = table.condition_group.to_numpy()
    rng = np.random.default_rng(SEED)
    losses = []
    for fold in range(5):
        test = table.outer_fold.to_numpy() == fold
        rows = table.loc[test].reset_index(drop=True)
        u, movable = test_design(rows, rng)
        penalty = select_penalty(x[~test], y[~test], groups[~test], 20260929 + fold)
        pred, scale = fit_predict(x[~test], y[~test], u.reshape(-1, x.shape[1]), penalty)
        mae = np.abs((pred.reshape(*u.shape[:2], -1) - y[test]) / scale).mean(axis=2)
        for (arch, group), idx in rows.groupby(["architecture", "condition_group"]).indices.items():
            losses.append((arch, group, movable[idx[0]], mae[:, idx].mean(axis=1)))

    summary, draws = [], []
    for arch in sorted(table.architecture.unique()):
        for scope in ("all", "movable"):
            keep = [loss for family, _, can_move, loss in losses
                    if family == arch and (scope == "all" or can_move)]
            scores = np.stack(keep).mean(axis=0)
            intact, null = scores[0], scores[1:]
            summary.append([arch, scope, len(keep), intact, *np.percentile(null, [2.5, 50, 97.5]),
                            int((null <= intact).sum())])
            draws.extend((arch, scope, i, score) for i, score in enumerate(null, start=1))
    return (pd.DataFrame(summary, columns=KEY + SUMMARY),
            pd.DataFrame(draws, columns=KEY + ["shuffle", "mae"]))


def check(summary, reference):
    actual = summary.set_index(KEY, verify_integrity=True).sort_index()
    expected = reference.set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(actual[SUMMARY], expected[SUMMARY], rtol=0, atol=1e-10,
                               equal_nan=False)
    return float((actual[SUMMARY] - expected[SUMMARY]).abs().max().max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("data/model-inputs.tsv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    summary, draws = replay(pd.read_csv(args.models, sep="\t"))
    if args.reference:
        delta = check(summary, pd.read_csv(args.reference))
        print(f"Figure 1h: {N_SHUFFLES} shuffles, maximum absolute difference {delta:.3g}")
    args.output.mkdir(parents=True, exist_ok=False)
    summary.to_csv(args.output / "F1_shuffle.csv", index=False)
    draws.to_csv(args.output / "shuffle_errors.csv", index=False)
    print(summary.to_string(index=False))
