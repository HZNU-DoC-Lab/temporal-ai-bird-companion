"""Post-design validation: grouped prediction, honest uncertainty and stress tests.

These analyses are not preregistered, and resamples are not independent animals.
"""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd

from .cross_system import METRICS, phase_grid, four_metrics, validate_split

DEMAND = ['recurrence_depth', 'anchoring_probability', 'base_interval_seconds', 'sequence_template']
PENALTIES = [.01, .1, 1., 10., 100.]


def seed_for(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)


def design(frame, duration_only=False):
    """Fixed basis, never learned from outcomes or the held-out fold."""
    numeric = frame[DEMAND[:3]].to_numpy(float)
    if not np.isfinite(numeric).all() or np.any(numeric[:, [0, 2]] <= 0):
        raise ValueError('Invalid task demands')
    if np.any((numeric[:, 1] < 0) | (numeric[:, 1] > 1)):
        raise ValueError('Anchoring probability outside [0,1]')
    templates = frame.sequence_template.astype(str)
    if not templates.isin(['homogeneous', 'alternating', 'ordinal']).all():
        raise ValueError('Unknown sequence template')
    duration = np.log(numeric[:, 2])
    if duration_only:
        return np.column_stack([duration, duration**2])
    base = np.column_stack([np.log(numeric[:, 0]), numeric[:, 1], duration])
    return np.column_stack([base, base**2, base[:, 0]*base[:, 1],
        base[:, 0]*base[:, 2], base[:, 1]*base[:, 2],
        (templates == 'alternating').astype(float), (templates == 'ordinal').astype(float)])


def folds(groups, count=5, seed=20260929):
    groups = np.asarray(groups).astype(str)
    unique = sorted(set(groups), key=lambda g: (seed_for(seed, g), g))
    if len(unique) < count:
        raise ValueError('Too few independent demand cells for grouped folds')
    lookup = {g: i % count for i, g in enumerate(unique)}
    return np.array([lookup[g] for g in groups])


def fit_predict(x, y, test, penalty):
    x, y, test = map(lambda a: np.asarray(a, float), (x, y, test))
    if not all(np.isfinite(a).all() for a in [x, y, test]):
        raise ValueError('Nonfinite mapping inputs')
    xm, ym = x.mean(0), y.mean(0)
    xs, ys = x.std(0), y.std(0)
    # Constant training predictors are retained as zero, never divided by zero.
    xs = np.where(xs > 1e-10, xs, 1.)
    if np.any(ys <= 1e-10):
        raise ValueError('Constant training target; standardized error not identifiable')
    z = (x-xm)/xs
    beta = np.linalg.solve(z.T@z + penalty*np.eye(x.shape[1]), z.T@((y-ym)/ys))
    return (((test-xm)/xs)@beta)*ys+ym, ym, ys


def grouped_mean(values, groups):
    values = np.asarray(values, float)
    return float(np.mean([values[np.asarray(groups) == g].mean() for g in np.unique(groups)]))


def select_penalty(x, y, groups, seed=20260929):
    assignment = folds(groups, min(4, len(np.unique(groups))), seed)
    scores = []
    for penalty in PENALTIES:
        loss = np.full(len(y), np.nan)
        for fold in np.unique(assignment):
            train, test = assignment != fold, assignment == fold
            predicted, _, scale = fit_predict(x[train], y[train], x[test], penalty)
            loss[test] = np.abs((y[test]-predicted)/scale).mean(1)
        scores.append(grouped_mean(loss, groups))
    return PENALTIES[int(np.argmin(scores))]


def nested_prediction(frame, metrics, *, seed=20260929, held_architecture=None):
    """Outer task-cell folds, inner task-cell tuning; no seed/cell leakage.

    Architecture transfer additionally removes the evaluated architecture from
    outer training. This tests both a novel cell and a novel architecture.
    """
    groups = frame.demand_cell_id.astype(str).to_numpy()
    if len(np.unique(groups)) < 10:
        raise ValueError('Need at least 10 distinct demand cells, not 10 seeds')
    assignment = folds(groups, 5, seed)
    x, xd = design(frame), design(frame, True)
    y = frame[metrics].to_numpy(float)
    records = []
    for fold in range(5):
        train, test = assignment != fold, assignment == fold
        if held_architecture is not None:
            train &= frame.architecture.to_numpy() != held_architecture
            test &= frame.architecture.to_numpy() == held_architecture
        if not test.any():
            continue
        if len(np.unique(groups[train])) < 5:
            raise ValueError('Insufficient architecture-transfer training cells')
        p = select_penalty(x[train], y[train], groups[train], seed+fold)
        pdur = select_penalty(xd[train], y[train], groups[train], seed+fold)
        pred, mean, scale = fit_predict(x[train], y[train], x[test], p)
        dur, _, _ = fit_predict(xd[train], y[train], xd[test], pdur)
        for i, row in enumerate(frame.loc[test].itertuples()):
            records.append(dict(demand_cell_id=row.demand_cell_id, architecture=row.architecture,
                outer_fold=fold, penalty=p, duration_penalty=pdur,
                demand_mae=float(np.abs((y[test][i]-pred[i])/scale).mean()),
                duration_mae=float(np.abs((y[test][i]-dur[i])/scale).mean()),
                mean_mae=float(np.abs((y[test][i]-mean)/scale).mean())))
    return pd.DataFrame(records)


def shuffle_demands(frame, seed):
    """Joint cell-level shuffle within base-duration strata; all seeds stay linked."""
    rng = np.random.default_rng(seed)
    cells = frame[['demand_cell_id', *DEMAND]].drop_duplicates()
    if cells.demand_cell_id.duplicated().any():
        raise ValueError('Cell has inconsistent task demands')
    cells = cells.sort_values('demand_cell_id').reset_index(drop=True)
    columns = [d for d in DEMAND if d != 'base_interval_seconds']
    exchangeable = False
    for _, group in cells.groupby('base_interval_seconds'):
        exchangeable |= len(group) > 1
        cells.loc[group.index, columns] = group[columns].to_numpy()[rng.permutation(len(group))]
    if not exchangeable:
        raise ValueError('No exchangeable cells within duration strata')
    return frame.drop(columns=DEMAND).merge(cells, on='demand_cell_id', validate='many_to_one')


def prediction_summary(scores):
    return {name: grouped_mean(scores[name], scores.demand_cell_id.to_numpy())
            for name in ['demand_mae', 'duration_mae', 'mean_mae']}


def bootstrap_subjects(table, metrics, *, repeats=2000, seed=20260929):
    rows = []
    for keys, group in table.groupby(['system', 'dataset_id', 'variant']):
        if keys[0] == 'artificial':
            continue  # Seeds and task cells require a different hierarchy.
        if group.subject.duplicated().any():
            raise ValueError('Expected exactly one estimate per independent subject')
        values = group[metrics].to_numpy(float)
        rng = np.random.default_rng(seed_for(seed, *keys))
        samples = (values[rng.integers(0, len(values), size=(repeats, len(values)))].mean(1)
                   if len(values) > 1 else None)
        for i, metric in enumerate(metrics):
            rows.append(dict(system=keys[0], dataset_id=keys[1], variant=keys[2],
                metric=metric, n_subjects=len(group), estimate=float(values[:, i].mean()),
                ci95_low=None if samples is None else float(np.quantile(samples[:, i], .025)),
                ci95_high=None if samples is None else float(np.quantile(samples[:, i], .975)),
                interval='none: single-animal case' if samples is None else
                    'unadjusted subject-bootstrap percentile; conditional on session/measurement estimates'))
    return rows


def observation_stress(train, test, train_ids, test_ids, *, seed=20260929, repeats=20):
    """Paired fixed perturbations; tests assay dependence, not real EEG equivalence."""
    validate_split(train, test, train_ids, test_ids)
    if min(len(train), len(test)) < 4:
        raise ValueError('Insufficient independent trials')
    usable = np.flatnonzero(train.std((0, 1)) > np.finfo(float).eps)
    if len(usable) < 16:
        raise ValueError('Insufficient variable simultaneous channels')
    rng = np.random.default_rng(seed)
    rows = []
    for repeat in range(repeats):
        channels = rng.choice(usable, 16, False)
        a = train[rng.choice(len(train), 4, False)][:, :, channels]
        b = test[rng.choice(len(test), 4, False)][:, :, channels]
        aa, bb = phase_grid(a), phase_grid(b)
        rotation, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        def smooth(x):
            return np.apply_along_axis(lambda v: np.convolve(np.pad(v, (3, 3), mode='edge'),
                np.ones(7)/7, mode='valid'), 1, x)
        variants = {'reference': (aa, bb), 'phase25': (phase_grid(a, 25), phase_grid(b, 25)),
            'phase101': (phase_grid(a, 101), phase_grid(b, 101)),
            'extra_smooth7': (smooth(aa), smooth(bb)),
            'interior_10_90_percent': (aa[:, 5:46], bb[:, 5:46]),
            'orthogonal_channel_mixing': (aa@rotation, bb@rotation)}
        for variant, (left, right) in variants.items():
            rows.append(dict(repeat=repeat, stress=variant, **four_metrics(left, right)))
    return rows


def template_comparison(train, test, train_labels, test_labels, *, seed=20260929, repeats=20, trials_per_split=4):
    """Independent-trial prediction: shared phase path vs condition-specific paths."""
    train, test = phase_grid(train), phase_grid(test)
    ta, tb = np.asarray(train_labels).astype(str), np.asarray(test_labels).astype(str)
    n = int(trials_per_split)
    if n < 2:
        raise ValueError('Need at least two trials per split')
    conditions = sorted(c for c in set(ta)&set(tb) if min((ta == c).sum(), (tb == c).sum()) >= n)
    if len(conditions) < 2:
        raise ValueError(f'At least two conditions with {n} train/test trials are required')
    usable = np.flatnonzero(train.std((0, 1)) > np.finfo(float).eps)
    if len(usable) < 16:
        raise ValueError('Insufficient variable simultaneous channels')
    rng = np.random.default_rng(seed)
    records = []
    for repeat in range(repeats):
        channels = rng.choice(usable, 16, False)
        a = np.stack([train[rng.choice(np.flatnonzero(ta == c), n, False)][:, :, channels] for c in conditions])
        b = np.stack([test[rng.choice(np.flatnonzero(tb == c), n, False)][:, :, channels] for c in conditions])
        center = a.mean((0, 1, 2))
        scale = np.sqrt(np.mean((a-center)**2))
        if scale <= 1e-12:
            raise ValueError('Constant training sample')
        individual = a.mean(1)
        shared = individual.mean(0)
        # Same TOTAL number of training trials as each condition-specific template.
        # This diagnostic separates pooling/noise reduction from condition detail.
        order = rng.permutation(len(conditions))
        counts = np.full(len(conditions), n//len(conditions))
        counts[order[:n % len(conditions)]] += 1
        common_trials = np.concatenate([a[i, rng.choice(n, int(count), False)]
            for i, count in enumerate(counts) if count])
        shared_matched = common_trials.mean(0)
        # Mean per-trial error; never tune a template on evaluation data.
        individual_mse = float(np.mean(((b-individual[:, None])/scale)**2))
        shared_mse = float(np.mean(((b-shared)/scale)**2))
        matched_mse = float(np.mean(((b-shared_matched)/scale)**2))
        records.append(dict(repeat=repeat, conditions=len(conditions), trials_per_split=n,
            shared_pooled_training_trials=n*len(conditions), shared_matched_training_trials=len(common_trials),
            shared_phase_mse=shared_mse, condition_specific_mse=individual_mse,
            improvement_over_shared=shared_mse-individual_mse, shared_matched_mse=matched_mse,
            improvement_over_matched_shared=matched_mse-individual_mse))
    return records


def exploratory_atlas(frame, metrics, *, seed=20260929, bootstraps=20):
    """Retain every candidate k; task-cell-disjoint discovery and assessment."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    groups = frame.demand_cell_id.astype(str).to_numpy()
    if len(np.unique(groups)) < 20:
        raise ValueError('Atlas assessment needs at least 20 distinct task cells')
    test = folds(groups, 5, seed) == 0
    train = ~test
    y = frame[metrics].to_numpy(float)
    center, scale = y[train].mean(0), y[train].std(0)
    if np.any(scale <= 1e-10):
        raise ValueError('Constant atlas coordinate')
    z = (y-center)/scale
    _, _, components = np.linalg.svd(z[train], full_matrices=False)
    coordinates = frame[['demand_cell_id', 'architecture']].copy()
    coordinates['split'] = np.where(test, 'assessment', 'discovery')
    for i in range(len(metrics)):
        coordinates[f'pc{i+1}'] = z@components[i]
    rng = np.random.default_rng(seed)
    cells = sorted(set(groups[train]))
    rows = []
    for k in [2, 3, 4, 6]:
        model = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(z[train])
        labels = model.predict(z)
        coordinates[f'cluster_k{k}'] = labels
        stability = []
        for b in range(bootstraps):
            sampled = rng.choice(cells, len(cells), replace=True)
            ix = np.concatenate([np.flatnonzero(train & (groups == c)) for c in sampled])
            candidate = KMeans(n_clusters=k, random_state=seed+b+1, n_init=5).fit(z[ix])
            stability.append(float(adjusted_rand_score(labels[test], candidate.predict(z[test]))))
        rows.append(dict(k=k, heldout_cells=int(len(set(groups[test]))),
            median_bootstrap_assignment_ARI=float(np.median(stability)),
            min_bootstrap_assignment_ARI=float(min(stability)),
            max_bootstrap_assignment_ARI=float(max(stability)),
            bootstrap_ARI=stability, chosen_partition=False))
    return coordinates, rows
