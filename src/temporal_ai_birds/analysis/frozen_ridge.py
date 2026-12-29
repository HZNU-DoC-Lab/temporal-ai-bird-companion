"""Extracted verbatim from f311a6f and the archived matched analysis."""
import hashlib,numpy as np
PENALTIES = [.01, .1, 1., 10., 100.]
def seed_for(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)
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
def X(f,add):
 x=[np.log(f.actual_full.to_numpy())]
 if add:x.extend([np.log(f.recurrence_depth.to_numpy()),f.anchoring_probability.to_numpy()])
 return np.column_stack(x+[v*v for v in x]+[v*w for j,v in enumerate(x) for w in x[j+1:]]+[(f.sequence_template=='alternating').to_numpy(float),(f.sequence_template=='ordinal').to_numpy(float)])
