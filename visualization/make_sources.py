"""Run with path to the public study repository. Writes only aggregated source data and integrity metadata."""
from pathlib import Path
import sys
import hashlib
import os
import pandas as pd, numpy as np
if len(sys.argv) != 2:
    raise SystemExit('Usage: python make_sources.py PATH_TO_REPOSITORY')
repo = Path(sys.argv[1]).resolve()
out = Path(os.environ.get('TEMPORAL_SOURCE', Path(__file__).resolve().parent / 'source'))
out.mkdir(parents=True, exist_ok=True)
rows = []
src = {}


def load(path):
    p = repo / path
    src[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_csv(p, sep='\t' if p.suffix == '.tsv' else ',')


def t(n):
    return load('data/' + n + '.tsv')


def save(label, df, what):
    df.to_csv(out / (label + '.csv'), index=False, float_format='%.14g')
    rows.append((label, len(df), what))
group = ['architecture', 'condition_group', 'outer_fold']
m = t('model-inputs').query('six_index_eligible').copy()
assert len(m) == 4160 and (m.detection_failures == 160).sum() == 1455
m['silent'] = (m.detection_failures == 160).astype(int)
m['any_miss'] = m.detection_failures / 160
e = t('metric-errors')
e = e[e.cohort.eq('all-ready-template-adjusted-five-seed')]
g = e.groupby(group + ['metric', 'predictor']).mae.mean().unstack().reset_index()
b = m.groupby(group).agg(
    N=('recurrence_depth', 'first'),
    cue=('anchoring_probability', 'first'),
    interval=('base_interval_seconds', 'first'),
    D_seconds=('actual_full', 'mean'),
    silent_fraction=('silent', 'mean'),
    empty_fraction=('any_miss', 'mean'),
    S=('sequentiality', 'mean'),
    seeds=('seed_index', 'size'),
).reset_index()
z = g.groupby(group)[['D', 'D_A', 'D_N', 'D_NA']].mean().reset_index().merge(b, validate='1:1')
z['subset'] = np.select([z.silent_fraction == 0, z.silent_fraction == 1], ['All', 'Zero'], default='Some')
save(
    'F1_groups',
    z,
    'metric-errors.tsv and model-inputs.tsv. Equal-weight effective groups with average errors and measured features. Subset indicates how many models have any detection.',
)
save('F1_shuffle', t('task-shuffle'), 'task-shuffle.tsv. Quantiles across shuffled references.')
save(
    'F2_features',
    g,
    'metric-errors.tsv. Errors averaged over nominal variants sharing an effective condition.',
)
a = t('primary')


def gain(v):
    return 100 * (1 - v.D_NA.mean() / v.D.mean())
for arch, q in z.groupby('architecture'):
    r = a[(a.scope == 'all') & (a.architecture == arch)].iloc[0]
    np.testing.assert_allclose(gain(q), r.reduction_percent)
    print(
        arch,
        'group loss range',
        q[['D', 'D_NA']].max().values,
        'wins',
        sum(q.D > q.D_NA),
        'Nmeans',
        q.groupby('N').S.mean().round(4).to_dict(),
    )
    print('subsets', [(k, len(v), round(gain(v), 3)) for k, v in q.groupby('subset')])
    print('single predictors', 100 * (1 - q[['D_A', 'D_N']].mean().values / q.D.mean()))
    gg = g[g.architecture == arch]
    print('no seq by fold', [(k, round(gain(v), 3)) for k, v in gg.query('metric!="sequentiality"').groupby('outer_fold')])
    for metric, w in gg.groupby('metric'):
        np.testing.assert_allclose(
            gain(w),
            a[(a.architecture == arch) & (a.metric == metric)].reduction_percent.item(),
        )
    print(
        'no seq',
        gain(gg.query('metric!="sequentiality"')),
        'no seq or convergence',
        gain(gg.query('metric!="sequentiality" and metric!="boundary_convergence"')),
    )
    print('gain by n', [(k, round(gain(v), 3)) for k, v in q.groupby('N')])
print('group duration', z.D_seconds.min(), z.D_seconds.max())
for key, inp in [('F3_effects', 'effects'), ('F3_behaviour', 'behavior_summary'), ('F4_summary', 'tau-effects'), ('F6_GP', 'H2-decomposition'), ('S1_controls', 'controls'), ('S1_coverage', 'model-counts'), ('S3_tapping', 'H3-tempo'), ('S3_rates', 'paired'), ('S3_song', 'birds')]:
    save(key, t(inp), inp + '.tsv. Exported statistics.')
v = t('predictions').groupby(['panel', 'arch', 'model_spec', 'cell', 'fold'])[['base', 'demand', 'delta']].mean().reset_index()
save('F3_cells', v, 'predictions.tsv. Mean across six indices, paired by cell.')
save(
    'F3_support',
    t('blocks').groupby('panel').agg(blocks=('cell', 'size'), detected=('all_positive', 'sum'), overlap=('joint_range', 'sum'), exact=('exact', 'sum')).reset_index(),
    'blocks.tsv. Numbers of blocks passing each screen.',
)
print('range', v.query("panel=='three' and model_spec=='P0' and arch=='rate_rnn'").delta.to_list())
q = t('models').query("arch=='rate_rnn'")
measures = ['event_fraction', 'trial_coverage', 'mean_abs_s', 'mean_signed_s', 'mean_abs_normalized']
base = q[q.tau == 1].set_index('model')[measures]
d = q[q.tau != 1].set_index('model')
for c in measures:
    d[c] = d[c] - base[c].reindex(d.index)
u = t('rate-tau').rename(columns={'multiplier': 'tau'})
d = d.reset_index().merge(
    u[['model', 'tau', 'change_rotationality', 'change_sequentiality', 'change_participation_ratio', 'change_temporal_scaling_gamma', 'change_trajectory_closure', 'change_boundary_convergence']],
    on=['model', 'tau'],
    validate='1:1',
)
cols = measures + [c for c in d if c.startswith('change_')]
v = d.groupby(['cell', 'tau'])[cols].mean().reset_index()
for row in t('tau-effects').itertuples():
    series = v.loc[v.tau == row.multiplier, row.metric].dropna()
    np.testing.assert_allclose(series.mean(), row.mean_change)
    assert len(series) == row.cells
save(
    'F4_cells',
    v,
    'models.tsv and rate-tau.tsv. Paired change relative to same parent at 1.0, then cell means. Blank if no estimable pair.',
)
print(v.groupby('tau').mean(numeric_only=True).T.round(5))
scores = []
for mod in ['eeg', 'meg']:
    x = load('data/figures/human/' + mod + '_scores.csv')
    x['modality'] = mod
    scores.append(x)
    y = load('data/figures/human/' + mod + '_null.csv')
    for r in x[x.context == 'pooled'].itertuples():
        w = y[y['mode'] == r.mode].mae
        assert len(w) == 1000 and (w < r.model - 1e-12).sum() == r.null_better and (((w - r.model).abs() <= 1e-12).sum() == r.null_tied)
        np.testing.assert_allclose(np.quantile(w, [0.025, 0.5, 0.975]), [r.null025, r.null50, r.null975])
save(
    'F6_calibration',
    pd.concat(scores),
    'data/figures/human eeg_scores.csv and meg_scores.csv. mode and context identify scoring subsets.',
)
h = load('data/figures/human/meg_duration.csv')
for _, v in h.groupby('mode'):
    ix = v.p.argsort()
    f = v.iloc[ix]
    np.testing.assert_allclose(
        np.minimum(1, np.maximum.accumulate(f.p.to_numpy() * np.arange(12, 0, -1))),
        f.holm12,
    )
save('F5_MEG', h, 'data/figures/human/meg_duration.csv. All 24 comparisons.')
for key, inp in [('F5_behaviour', 'T5-human'), ('F4_mouse', 'T10-mouse'), ('Table_levels', 'T12-eeg-levels'), ('Table_changes', 'T8-eeg')]:
    save(key, load('publication/tables/' + inp + '.csv'), inp + '.csv. Aggregate study summaries.')
ev = 'publication/EVIDENCE.md'
src[ev] = hashlib.sha256((repo / ev).read_bytes()).hexdigest()
evrows = [s.strip('|').split('|') for s in (repo / ev).read_text(encoding='utf8').splitlines() if s.startswith('|') and s[1].isdigit()]
times = pd.DataFrame([r for r in evrows if len(r) == 8], columns='total n_beh one three n_meg meg_one meg_three trials'.split(), dtype=float)
signs = pd.DataFrame([r for r in evrows if len(r) == 5], columns='total n_meg positive effect median'.split(), dtype=float)
q = times.merge(signs, on=['total', 'n_meg'], validate='1:1')
e = h.query("metric=='window_endpoint_distance' and mode=='paired'").sort_values('total')
q['extra_time_n'] = e.n.to_numpy() - e.nonpositive.to_numpy()
np.testing.assert_allclose(q.total, e.total)
np.testing.assert_allclose(q.effect, e.effect)
np.testing.assert_allclose(q.three - q.one, load('publication/tables/T5-human.csv').relative3_minus1_s)
np.testing.assert_allclose(q.meg_three - q.meg_one, e.dt)
assert q.trials.sum() == 5719 and (q.positive <= q.n_meg).all()
f = h.sort_values('p')
np.testing.assert_allclose(
    np.minimum(1, np.maximum.accumulate(f.p.to_numpy() * np.arange(24, 0, -1))),
    f.holm24,
)
save(
    'F5_times',
    q,
    ev + '. Means in seconds, MEG paired direction counts and medians from source aggregates. Positive duration counts use meg_duration.csv.',
)
z = t('cohorts')
np.testing.assert_allclose(z.behavior_s, load('publication/tables/T10-mouse.csv').behavior_delay_seconds)
save(
    'S3_cohorts',
    z,
    'cohorts.tsv. Mouse counts are per intervention. Late trial selection is post-treatment.',
)
native = d.query("kind=='native'").groupby(['cell', 'tau'])[cols].mean().reset_index()
save(
    'Table_native',
    native,
    'models.tsv and rate-tau.tsv. Native device evaluations alone, 59 parent models.',
)
save(
    'Table_transfer',
    t('architecture'),
    'architecture.tsv. Alternative training scopes. Distinct from primary model.',
)
save(
    'Table_mechanisms',
    t('all-benchmark-scores').groupby('family', as_index=False).lowest_fixed_score.sum(),
    'all-benchmark-scores.tsv. Number of tasks with lowest complexity-adjusted score.',
)
save(
    'Table_train',
    t('training-quality-all-models')[['completed_updates', 'best_update']].describe().reset_index(),
    'training-quality-all-models.tsv. Description over all 4262 runs.',
)
save('Table_tapping', t('contrast'), 'contrast.tsv. Descriptive ST and SRTT task summaries.')
save(
    'Table_songforecast',
    t('forecast').query("system=='bird'"),
    'forecast.tsv. Separate physical-time dynamics prediction in one bird.',
)
save('Table_support', t('support_ranges'), 'support_ranges.tsv. Empirical ranges by architecture.')
# Supplementary Note 7. Compute the two post hoc sensitivity summaries.
eligible = t('model-inputs').query('six_index_eligible').copy()
dets = eligible.groupby(group, as_index=False).agg(worst_empty=('detection_failures', 'max'))
dets['worst_empty'] = dets.worst_empty / 160
save('Table_threshold', dets, 'model-inputs.tsv. Largest fraction of trials with no detection across contributing models, for the stricter criterion in Table 12.')
h = eligible[eligible.sequence_template.eq('homogeneous')].copy()
h['seconds'] = h.recurrence_depth * h.base_interval_seconds
h = h[h.seconds.between(5, 5.8)]
raw = h.groupby(['architecture', 'recurrence_depth', 'base_interval_seconds', 'seconds', 'anchoring_probability'], as_index=False).agg(
    models=('seed_index', 'size'),
    sequentiality=('sequentiality', 'mean'),
    rotation=('rotationality', 'mean'),
    closure=('trajectory_closure', 'mean'),
)
assert len(raw) == 30 and (raw.models == 5).all()
save(
    'Table_production',
    raw,
    'model-inputs.tsv. Homogeneous nominal tasks with 5.0 to 5.8 s production before tempo variation, by cue probability. Five seeds per row.',
)
pd.DataFrame(rows, columns=['file_stem', 'rows', 'origin']).to_csv(out / 'index.csv', index=False)
pd.DataFrame(src.items(), columns=['repo_path', 'sha256']).to_csv(out / 'checksums.csv', index=False)
