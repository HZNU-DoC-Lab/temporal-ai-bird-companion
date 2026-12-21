"""Artificial-only demand mapping and confirmatory null generation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


@dataclass(slots=True)
class Standardizer:
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]

    @classmethod
    def fit(cls, values: ArrayLike, *, allow_constant: bool = False) -> "Standardizer":
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or len(array) < 2 or np.any(~np.isfinite(array)):
            raise ValueError("Standardization requires at least two finite rows")
        mean = np.mean(array, axis=0)
        scale = np.std(array, axis=0, ddof=1)
        if np.any(~np.isfinite(scale)) or (not allow_constant and np.any(scale <= 0)):
            raise ValueError("Cannot standardize constant or nonfinite columns")
        # Fixed one-hot and missingness columns can legitimately be constant in
        # a training fold. Their centered training values remain exactly zero.
        if allow_constant:
            scale = np.where(scale > 0, scale, 1.0)
        return cls(mean=mean, scale=scale)

    def transform(self, values: ArrayLike) -> NDArray[np.float64]:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.scale

    def inverse_transform(self, values: ArrayLike) -> NDArray[np.float64]:
        return np.asarray(values, dtype=np.float64) * self.scale + self.mean


@dataclass(slots=True)
class RidgeMapping:
    penalty: float
    coefficients: NDArray[np.float64]
    intercept: NDArray[np.float64]

    @classmethod
    def fit(cls, x: ArrayLike, y: ArrayLike, penalty: float) -> "RidgeMapping":
        predictors = np.asarray(x, dtype=np.float64)
        targets = np.asarray(y, dtype=np.float64)
        if predictors.ndim != 2 or targets.ndim != 2 or predictors.shape[0] != targets.shape[0]:
            raise ValueError("x and y must be two-dimensional with matching rows")
        x_mean = predictors.mean(axis=0)
        y_mean = targets.mean(axis=0)
        centered_x = predictors - x_mean
        centered_y = targets - y_mean
        gram = centered_x.T @ centered_x + penalty * np.eye(centered_x.shape[1])
        coefficients = np.linalg.solve(gram, centered_x.T @ centered_y)
        intercept = y_mean - x_mean @ coefficients
        return cls(float(penalty), coefficients, intercept)

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        return np.asarray(x, dtype=np.float64) @ self.coefficients + self.intercept


def group_labels(table: pd.DataFrame, columns: Iterable[str]) -> NDArray[np.str_]:
    selected = table[list(columns)].astype(str)
    return selected.agg("|".join, axis=1).to_numpy(dtype=str)


def leave_one_group_out_ridge(
    x: ArrayLike,
    y: ArrayLike,
    groups: ArrayLike,
    penalties: Iterable[float],
) -> tuple[float, pd.DataFrame]:
    predictors = np.asarray(x, dtype=np.float64)
    targets = np.asarray(y, dtype=np.float64)
    labels = np.asarray(groups)
    if predictors.shape[0] != targets.shape[0] or labels.shape != (predictors.shape[0],):
        raise ValueError("x, y, and groups must have matching observations")
    rows: list[dict[str, float | str]] = []
    unique_groups = np.unique(labels)
    for penalty in penalties:
        fold_losses: list[float] = []
        for group in unique_groups:
            test = labels == group
            train = ~test
            x_scaler = Standardizer.fit(predictors[train], allow_constant=True)
            y_scaler = Standardizer.fit(targets[train])
            model = RidgeMapping.fit(
                x_scaler.transform(predictors[train]),
                y_scaler.transform(targets[train]),
                float(penalty),
            )
            predicted = model.predict(x_scaler.transform(predictors[test]))
            observed = y_scaler.transform(targets[test])
            loss = float(np.mean(np.abs(observed - predicted)))
            fold_losses.append(loss)
            rows.append({"penalty": float(penalty), "group": str(group), "mae": loss})
        rows.append(
            {
                "penalty": float(penalty),
                "group": "__aggregate__",
                "mae": float(np.mean(fold_losses)),
            }
        )
    scores = pd.DataFrame(rows)
    aggregate = scores[scores["group"] == "__aggregate__"]
    best = float(aggregate.loc[aggregate["mae"].idxmin(), "penalty"])
    return best, scores


def inner_group_split(labels: ArrayLike, held_out: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Select development groups without observing the outer group's outcomes."""
    groups = np.asarray(labels).astype(str)
    available = np.unique(groups[groups != str(held_out)])
    if len(available) < 2:
        raise ValueError("Nested group selection requires at least three total groups")
    selected = np.random.default_rng(seed).permutation(available)[:max(1, int(np.ceil(len(available) * .1)))]
    validation = np.isin(groups, selected)
    training = (groups != str(held_out)) & ~validation
    return training, validation


def nested_table_ridge(table: pd.DataFrame, target_columns: list[str], labels: ArrayLike,
                       penalties: Iterable[float], *, seed: int = 20261008) -> tuple[float, pd.DataFrame, float]:
    """Train-only imputation/scaling; inner-cell tuning; untouched outer cells.

    Full-data leave-cell-out scores select the final penalty. Nested outer scores
    compare ridge with the independently nested GP, not the minimum tuning score.
    """
    from timing_geometry.features import fit_predictor_spec, transform_predictors
    from timing_geometry.seeding import child_seed
    groups = np.asarray(labels).astype(str)
    unique = np.unique(groups)
    candidates = [float(value) for value in penalties]
    if len(unique) < 3 or not candidates:
        raise ValueError("Nested ridge needs three groups and a nonempty penalty grid")
    if any(value <= 0 or not np.isfinite(value) for value in candidates):
        raise ValueError("Ridge penalties must be finite and positive")
    targets = table[target_columns].to_numpy(float)
    def designs(train, test):
        spec = fit_predictor_spec(table.loc[train])
        x = transform_predictors(table, spec)
        sx = Standardizer.fit(x[train], allow_constant=True)
        sy = Standardizer.fit(targets[train])
        return sx.transform(x[train]), sy.transform(targets[train]), sx.transform(x[test]), sy.transform(targets[test])
    def grid_losses(tx, ty, vx, vy, test_labels):
        # Reuse sufficient statistics/eigendecomposition across the full grid.
        xm, ym = tx.mean(0), ty.mean(0)
        xc, yc = tx-xm, ty-ym
        eigenvalues, basis = np.linalg.eigh(xc.T @ xc)
        cross = basis.T @ (xc.T @ yc)
        losses = {}
        for penalty in candidates:
            coefficients = basis @ (cross / (np.maximum(eigenvalues, 0.)[:, None] + penalty))
            errors = np.abs((vx-xm) @ coefficients + ym - vy)
            losses[penalty] = float(np.mean([errors[test_labels == group].mean() for group in np.unique(test_labels)]))
        return losses
    rows: list[dict[str, Any]] = []
    full_losses = {penalty: [] for penalty in candidates}
    outer_losses = []
    for index, outer in enumerate(unique):
        # Match the GP's fixed 10%-of-outer-training group development split.
        # No exhaustive quadratic inner sweep or evaluation-driven split choice.
        development, validation = inner_group_split(groups, outer, child_seed(seed, "mapping_gp_fold", index))
        inner_losses = grid_losses(*designs(development, validation), groups[validation])
        chosen = min(candidates, key=lambda penalty: (inner_losses[penalty], penalty))
        test = groups == outer
        losses = grid_losses(*designs(~test, test), groups[test])
        for penalty in candidates:
            loss = losses[penalty]
            full_losses[penalty].append(loss)
            rows.append(dict(penalty=penalty, group=outer, mae=loss, role="final_penalty_selection"))
            if penalty == chosen:
                outer_losses.append(loss)
                rows.append(dict(penalty=penalty, group=outer, mae=loss, role="nested_outer_evaluation",
                                 inner_validation_groups="|".join(np.unique(groups[validation]))))
    for penalty in candidates:
        rows.append(dict(penalty=penalty, group="__aggregate__", mae=float(np.mean(full_losses[penalty])),
                         role="final_penalty_selection"))
    best = min(candidates, key=lambda penalty: (np.mean(full_losses[penalty]), penalty))
    return best, pd.DataFrame(rows), float(np.mean(outer_losses))


def joint_demand_shuffle(
    table: pd.DataFrame,
    rng: np.random.Generator,
    *,
    demand_columns: tuple[str, ...] = (
        "recurrence_depth",
        "anchoring_probability",
        "sequence_template",
    ),
    stratum_column: str = "base_interval_seconds",
    cell_column: str = "demand_cell_id",
) -> pd.DataFrame:
    """Permute the three demand coordinates jointly within base-interval strata."""
    required = [cell_column, stratum_column, *demand_columns]
    missing = sorted(set(required) - set(table.columns))
    if missing:
        raise ValueError("Missing columns for demand shuffle: " + ", ".join(missing))
    cells = table[required].drop_duplicates(cell_column).copy()
    if cells.duplicated(cell_column).any():
        raise ValueError("demand_cell_id does not uniquely identify demand coordinates")
    assignments: list[pd.DataFrame] = []
    for _, stratum in cells.groupby(stratum_column, sort=True):
        donor = stratum[list(demand_columns)].to_numpy(copy=True)
        donor = donor[rng.permutation(len(donor))]
        assigned = stratum[[cell_column]].copy()
        assigned[list(demand_columns)] = donor
        assignments.append(assigned)
    mapping = pd.concat(assignments, ignore_index=True)
    shuffled = table.drop(columns=list(demand_columns)).merge(
        mapping, on=cell_column, how="left", validate="many_to_one"
    )
    return shuffled[table.columns]


class SparseVariationalGPMapping:
    """Six-output independent SVGPs with shared inducing locations and ARD Matérn 3/2 kernels."""

    def __init__(self, input_dimensions: int, output_dimensions: int, inducing_points: ArrayLike):
        try:
            import gpytorch
            import torch
        except ImportError as exc:  # pragma: no cover - environment guard
            raise RuntimeError("Install PyTorch and GPyTorch to use the primary mapping") from exc

        inducing = torch.as_tensor(inducing_points, dtype=torch.float32)
        if inducing.ndim != 2 or inducing.shape[1] != input_dimensions:
            raise ValueError("inducing_points have the wrong shape")
        batched_inducing = inducing.unsqueeze(0).repeat(output_dimensions, 1, 1)

        class _Model(gpytorch.models.ApproximateGP):
            def __init__(self) -> None:
                distribution = gpytorch.variational.CholeskyVariationalDistribution(
                    batched_inducing.shape[1], batch_shape=torch.Size([output_dimensions])
                )
                strategy = gpytorch.variational.VariationalStrategy(
                    self,
                    batched_inducing,
                    distribution,
                    learn_inducing_locations=True,
                )
                super().__init__(strategy)
                batch = torch.Size([output_dimensions])
                self.mean_module = gpytorch.means.ConstantMean(batch_shape=batch)
                self.covar_module = gpytorch.kernels.ScaleKernel(
                    gpytorch.kernels.MaternKernel(
                        nu=1.5, ard_num_dims=input_dimensions, batch_shape=batch
                    ),
                    batch_shape=batch,
                )

            def forward(self, x: Any) -> Any:
                mean = self.mean_module(x)
                covariance = self.covar_module(x)
                return gpytorch.distributions.MultivariateNormal(mean, covariance)

        self.torch = torch
        self.gpytorch = gpytorch
        self.model = _Model()
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood(
            batch_shape=torch.Size([output_dimensions])
        )

    @staticmethod
    def initialize_inducing_points(x: ArrayLike, count: int, seed: int) -> NDArray[np.float64]:
        predictors = np.asarray(x, dtype=np.float64)
        count = min(int(count), predictors.shape[0])
        try:
            from sklearn.cluster import KMeans
        except ImportError as exc:  # pragma: no cover - environment guard
            raise RuntimeError("scikit-learn is required for k-means inducing points") from exc
        return KMeans(n_clusters=count, random_state=seed, n_init=10).fit(predictors).cluster_centers_

    def fit(
        self,
        x_train: ArrayLike,
        y_train: ArrayLike,
        *,
        x_validation: ArrayLike | None = None,
        y_validation: ArrayLike | None = None,
        steps: int = 3000,
        learning_rate: float = 0.01,
        patience: int = 300,
        device: str | None = None,
    ) -> dict[str, Any]:
        torch = self.torch
        gpytorch = self.gpytorch
        selected = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(selected)
        self.likelihood.to(selected)
        train_x = torch.as_tensor(x_train, dtype=torch.float32, device=selected)
        train_y = torch.as_tensor(y_train, dtype=torch.float32, device=selected).T
        optimizer = torch.optim.Adam(
            list(self.model.parameters()) + list(self.likelihood.parameters()), lr=learning_rate
        )
        mll = gpytorch.mlls.VariationalELBO(
            self.likelihood, self.model, num_data=train_x.shape[0]
        )
        best = float("inf")
        best_step = 0
        best_state: tuple[dict[str, Any], dict[str, Any]] | None = None
        history: list[dict[str, float | int]] = []
        for step in range(1, steps + 1):
            self.model.train()
            self.likelihood.train()
            optimizer.zero_grad(set_to_none=True)
            loss = -mll(self.model(train_x), train_y).sum()
            loss.backward()
            optimizer.step()
            validation_loss = float(loss.item())
            if x_validation is not None and y_validation is not None:
                mean, _ = self.predict(x_validation, device=str(selected))
                validation_loss = float(np.mean(np.abs(mean - np.asarray(y_validation))))
            history.append({"step": step, "validation_mae_or_elbo": validation_loss})
            if validation_loss < best:
                best = validation_loss
                best_step = step
                best_state = (
                    copy.deepcopy(self.model.state_dict()),
                    copy.deepcopy(self.likelihood.state_dict()),
                )
            if step - best_step >= patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state[0])
            self.likelihood.load_state_dict(best_state[1])
        return {"best_step": best_step, "best_validation_loss": best, "history": history}

    def predict(self, x: ArrayLike, *, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        selected = torch.device(device or next(self.model.parameters()).device)
        values = torch.as_tensor(x, dtype=torch.float32, device=selected)
        self.model.eval()
        self.likelihood.eval()
        with torch.no_grad(), self.gpytorch.settings.fast_pred_var():
            distribution = self.likelihood(self.model(values))
        return (
            distribution.mean.T.cpu().numpy(),
            distribution.variance.T.cpu().numpy(),
        )
