"""Refit the primary Stage08 grid from exported model-level features."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["rotationality", "trajectory_closure", "participation_ratio",
           "temporal_scaling_gamma", "sequentiality", "boundary_convergence"]
COHORT = "all-ready-template-adjusted-five-seed"
KEYS = ["architecture", "demand_cell_id", "condition_group", "outer_fold", "metric", "predictor"]
CELL = ["demand_cell_id", "architecture"]
DESIGN = ["condition_group", "outer_fold", "recurrence_depth", "anchoring_probability",
          "base_interval_seconds", "sequence_template"]
PENALTIES = [.01, .1, 1., 10., 100.]


def grouped_mean(values, groups):
    return float(np.mean([values[groups == group].mean() for group in np.unique(groups)]))


def fit_predict(x, y, test, penalty):
    xm, ym = x.mean(0), y.mean(0)
    xs, ys = x.std(0), y.std(0)
    xs = np.where(xs > 1e-10, xs, 1.)
    if np.any(ys <= 1e-10):
        raise ValueError("Constant training target")
    z = (x - xm) / xs
    beta = np.linalg.solve(z.T @ z + penalty * np.eye(x.shape[1]), z.T @ ((y - ym) / ys))
    return ((test - xm) / xs) @ beta * ys + ym, ys


def select_penalty(x, y, groups, seed):
    def key(group):
        return int(hashlib.sha256(f"{seed}|{group}".encode()).hexdigest()[:8], 16), group

    ordered = sorted(set(groups), key=key)
    count = min(4, len(ordered))
    lookup = {group: i % count for i, group in enumerate(ordered)}
    assignment = np.array([lookup[group] for group in groups])
    scores = []
    for penalty in PENALTIES:
        loss = np.full(len(y), np.nan)
        for fold in range(count):
            test = assignment == fold
            predicted, scale = fit_predict(x[~test], y[~test], x[test], penalty)
            loss[test] = np.abs((y[test] - predicted) / scale).mean(1)
        scores.append(grouped_mean(loss, groups))
    return PENALTIES[int(np.argmin(scores))]


def prepare(models):
    if models.model.duplicated().any() or models.duplicated(CELL + ["seed_index"]).any():
        raise ValueError("Duplicate model or seed within a cell")
    canonical = models.demand_cell_id.where(
        models.recurrence_depth != 1,
        models.demand_cell_id.str.rsplit("_H", n=1).str[0] + "_Hhomogeneous",
    )
    if not canonical.equals(models.condition_group):
        raise ValueError("Invalid effective task group")
    if set(models.outer_fold) != set(range(5)) or (
        models.groupby("condition_group").outer_fold.nunique() != 1
    ).any():
        raise ValueError("Invalid frozen folds or effective group crossing folds")
    if (models.groupby(CELL)[DESIGN].nunique(dropna=False) != 1).any().any():
        raise ValueError("Inconsistent task identity within a cell")
    groups = models.groupby(CELL).seed_index.transform(lambda x: sorted(x) == list(range(5)))
    finite = np.isfinite(models[METRICS]).all(axis=1)
    cell_finite = finite.groupby([models[k] for k in CELL]).transform("all")
    eligible = groups & cell_finite
    if not groups.equals(models.five_seed_complete) or not eligible.equals(models.six_index_eligible):
        raise ValueError("Derived eligibility disagrees with the archived model identities")
    fields = METRICS + ["actual_full", "nominal_full"]
    table = models.loc[eligible].groupby(CELL + DESIGN, as_index=False)[fields].mean()
    if not np.isfinite(table[fields]).all().all() or (table.actual_full <= 0).any():
        raise ValueError("Nonfinite features or invalid durations")
    return table, int(eligible.sum())


def basis(table, terms):
    columns = [np.log(table.actual_full.to_numpy())]
    if "N" in terms:
        columns.append(np.log(table.recurrence_depth.to_numpy()))
    if "A" in terms:
        columns.append(table.anchoring_probability.to_numpy())
    return np.column_stack(columns + [a * a for a in columns]
        + [a * b for i, a in enumerate(columns) for b in columns[i + 1:]]
        + [(table.sequence_template == template).to_numpy(float)
           for template in ("alternating", "ordinal")])


def reconstruct(models):
    table, eligible = prepare(models)
    groups, folds = table.condition_group.to_numpy(), table.outer_fold.to_numpy()
    y = table[METRICS].to_numpy()
    errors, penalties = [], []
    for predictor, terms in [("D", ""), ("D_N", "N"), ("D_A", "A"), ("D_NA", "NA")]:
        x = basis(table, terms)
        err = np.full_like(y, np.nan)
        for fold in range(5):
            test = folds == fold
            penalty = select_penalty(x[~test], y[~test], groups[~test], 20260929 + fold)
            pred, scale = fit_predict(x[~test], y[~test], x[test], penalty)
            err[test] = abs((y[test] - pred) / scale)
            penalties.append((fold, predictor, penalty, int(test.sum())))
        for i, metric in enumerate(METRICS):
            errors.append(table.assign(cohort=COHORT, predictor=predictor, metric=metric, mae=err[:, i])
                          [CELL + DESIGN + ["actual_full", "cohort", "predictor", "mae", "metric"]])
    return pd.concat(errors, ignore_index=True), pd.DataFrame(
        penalties, columns=["outer_fold", "predictor", "penalty", "held_out_cells"]), eligible


def compare(errors, reference):
    expected = reference.loc[reference.cohort == COHORT].set_index(KEYS).sort_index()
    found = errors.set_index(KEYS).sort_index()
    if not expected.index.is_unique or not found.index.is_unique or not found.index.equals(expected.index):
        raise ValueError("Held-out keys differ from the archived reference")
    for col in ("recurrence_depth", "anchoring_probability", "base_interval_seconds", "actual_full"):
        np.testing.assert_allclose(found[col], expected[col], rtol=1e-8, atol=1e-10)
    if not found.sequence_template.equals(expected.sequence_template):
        raise ValueError("Template labels differ from the archived reference")
    np.testing.assert_allclose(found.mae, expected.mae, rtol=1e-8, atol=1e-10)
    return (found.mae - expected.mae).abs().groupby(level=["architecture", "outer_fold"]).max()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    models = pd.read_csv(args.data / "model-inputs.tsv", sep="\t")
    errors, penalties, count = reconstruct(models)
    args.output.mkdir(parents=True, exist_ok=False)
    errors.to_csv(args.output / "metric-errors.tsv", sep="\t", index=False)
    penalties.to_csv(args.output / "penalties.csv", index=False)
    print(f"{len(models)} evaluated models, {count} eligible, {len(errors)} reconstructed errors")
    if args.reference:
        delta = compare(errors, pd.read_csv(args.reference, sep="\t"))
        delta.rename("max_abs_error_difference").to_csv(args.output / "comparison.csv")
        print(delta.to_string())
