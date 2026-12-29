"""Rebuild Supplementary Tables 1–13 and their legends."""
from redraw import root, read, gain, names, byarch, labels, feat, arch
tables = {}


def add(k, title, headers, widths, values, note):
    tables[str(k)] = (title, headers.split('|'), widths, values, note)


def fmt(x, d=3):
    return f'{x:.{d}f}'.replace('-', '−')


def pcs(v, d=2):
    return [fmt(x, d) for x in v]
q = read('F1_groups')
v = []
for a, t in zip(names, byarch(q)):
    for fold, r in list(t.groupby('outer_fold')) + [('All', t)]:
        v.append([a, str(fold + 1) if fold != 'All' else fold, str(len(r))] + pcs(r[['D', 'D_A', 'D_N', 'D_NA']].mean(), 4) + [fmt(gain(r), 2)])
add(1, 'Prediction errors in the primary task grid', 'Family|Fold|Groups|Duration|+ Cue|+ Count|+ Both|Gain (%)', [19, 12, 16, 22, 18, 20, 20, 18], v, 'The four error columns compare predictors for the same held-out conditions. Gain compares the full predictor with the baseline containing log trial duration, its quadratic term and interval-template indicators. “All” is computed over groups, irrespective of fold size.')
g = read('F2_features')
v = []
for a, t in zip(names, byarch(g)):
    for lab, m in zip(labels, feat):
        r = t[t.metric == m]
        v.append([a, lab] + pcs(r[['D', 'D_NA']].mean(), 4) + [fmt(gain(r), 2), str(sum((gain(i) > 0 for _, i in r.groupby('outer_fold')))), fmt(gain(t[t.metric != m]), 2)])
add(2, 'Feature-specific error and sensitivity to omission', 'Family|Feature|Duration|Full|Gain (%)|Folds|Omit (%)', [17, 35, 20, 18, 18, 14, 20], v, 'The Folds column counts outer folds with lower error out of five. The Omit column gives the percentage gain recalculated for the five remaining features, with the fitted models held fixed. Rotation denotes rotationality, dimension the participation ratio and convergence the boundary-to-midpoint ratio.')
v = []
for a, t in zip(names, byarch(q)):
    for h in ['All', 'Some', 'Zero']:
        r = t[t.subset == h]
        v.append([a, h, len(r), *pcs(r[['D', 'D_NA']].mean(), 4), fmt(gain(r), 2)])
add(
    3,
    'Predictions stratified by response detection',
    'Family|Models detecting|Groups|Duration|Full|Gain (%)',
    [17, 41, 18, 23, 23, 21],
    v,
    'Each effective group is classified by whether all, some or zero contributing networks had at least one detected response. This exploratory classification uses observed outcomes. The same predictors were retained in all three strata.',
)
fx = read('F3_effects')
be = read('F3_behaviour')
v = []
for pan in ['four', 'three']:
    for r in be[be.panel == pan].itertuples():
        x = fx[(fx.panel == pan) & (fx.arch == r.arch)].set_index('spec')
        v.append([
            names[arch.index(r.arch)],
            r.n_seeds,
            f'{r.detected_models}/{r.models}',
            fmt(r.hit_rate * 100),
            f'{r.all_trials:,}',
            fmt(r.conditional_s * 1000, 1),
            fmt(x.loc['P0', 'gain_pct'], 2),
            fmt(x.loc['P1_adjusted', 'gain_pct'], 2),
        ])
add(
    4,
    'Behaviour and predictive gains on the 12 shared tasks',
    'Family|Seeds|Detected|Detection %|Complete|MAE (ms)|Gain %|Adj. %',
    [20, 12, 18, 23, 20, 20, 15, 15],
    v,
    'Detected counts networks producing at least one above-threshold response. Complete counts trials with N retained responses out of 1,920 or 9,600 trials. Detection fractions use 4,800 or 24,000 requested responses as denominators. Conditional timing MAE is calculated using ordinal event matching and averaged across networks with at least one detected response. Gains refer to internal activity before and after adjustment. Seed sets overlap.',
)
s = read('F4_summary')
n = read('Table_native')
v = []
for m in [0.8, 0.9, 1.1, 1.2]:
    x = s[s.multiplier == m].set_index('metric')
    w = n[n.tau == m]
    r = x.loc['event_fraction']
    y = x.loc['mean_abs_s']
    v.append([
        fmt(m, 1),
        fmt(100 * r.mean_change, 2),
        fmt(r.leave_one_cell_out_min * 100, 2) + ' to ' + fmt(r.leave_one_cell_out_max * 100, 2),
        fmt(100 * w.event_fraction.mean(), 2),
        fmt(x.loc['trial_coverage', 'mean_change'] * 100, 2),
        str(int(y.estimable)) + ' / ' + str(int(y.cells)),
        fmt(y.mean_change, 3),
    ])
add(
    5,
    'Changing the rate time constant',
    'Factor|Hit (pp)|Omission range|Native (pp)|Full (pp)|Pairs / cells|Δ MAE (s)',
    [16, 17, 35, 23, 20, 23, 22],
    v,
    'Hit and Full give changes in target detection and complete trials in percentage points. The range omits each task in turn. Native excludes the transferred model and reweights the 12 tasks equally. Pairs and cells apply to conditional absolute timing error only.',
)
v = []
c = read('F6_calibration').query("context=='pooled'")
for _, r in c.iterrows():
    v.append([
        r.modality.upper(),
        {'scale': 'Scale', 'scale_cue': 'Scale + cue', 'frozen': 'Frozen'}[r['mode']],
        *pcs([r['mean'], r.total, r.duration, r.model], 5),
        str(int(r.null_better)) + ' / ' + str(int(r.null_tied)),
    ])
add(
    7,
    'Human transfer scores and shuffled forecasts',
    'Source|Fit|Mean|Total|Interval|Model|Better / tied',
    [17, 26, 20, 21, 21, 21, 25],
    v,
    'Mean, total duration, interval and model use the same calibration option in each row. Better and tied are counts among 1,000 shuffled forecasts, using tolerance 10⁻¹². The calibrated EEG rows match duration at the reported precision. Units are absolute residuals on the fixed feature scales.',
)
v = read('F5_MEG')
for i, mode in enumerate(['paired', 'duration_HC3']):
    rows = []
    for m, lab in zip(['window_endpoint_distance', 'rotationality', 'participation_ratio', 'sequentiality'], ['Endpoint', 'Rotation', 'Dimension', 'Sequentiality']):
        for r in v[(v.metric == m) & (v['mode'] == mode)].itertuples():
            rows.append([lab, fmt(r.total, 1)] + pcs([r.effect, r.low, r.high, r.p, r.holm12, r.holm24], 4))
    add(
        9 + i,
        ['Paired MEG differences', 'MEG differences at equal response duration'][i],
        'Feature|Time (s)|Estimate|Lower|Upper|P|Holm 12|Holm 24',
        [29, 17, 19, 17, 17, 17, 19, 19],
        rows,
        'Three intervals minus one in 20 people. Bounds are pointwise two-sided 95% intervals. ' + ['Paired t tests use 19 degrees of freedom.', 'HC3 intercept tests use 18 degrees of freedom.'][i] + ' Holm 12 adjusts within this table. Holm 24 combines both tables.',
    )
v = []
for r in read('F6_GP').itertuples():
    if r.metric != 'all6':
        v.append([r.dataset, labels[feat.index(r.metric)]] + pcs([r.mean, r.duration, r.gp, r.vs_mean], 4))
add(
    6,
    'Six-feature transfer error in the two original samples',
    'Sample|Feature|Mean|Duration|GP|GP − mean',
    [23, 37, 20, 22, 21, 24],
    v,
    'A positive final column means the Gaussian process had higher error. The feature scales come from artificial data. DMFC refers to one macaque recording and EEG15 to 15 people. The six outcomes each receive one sixth of the aggregate weight.',
)
v = read('F5_times')
rows = [[fmt(r.total, 1), *pcs([r.one, r.three, r.meg_one, r.meg_three], 4), str(int(r.trials)), str(int(r.positive)), fmt(r.median, 4)] for r in v.itertuples()]
add(
    8,
    'Mean reproduction times and MEG endpoint differences',
    'Target|One|Three|MEG one|MEG three|Trials|Larger|Median',
    [16, 16, 16, 19, 22, 14, 16, 17],
    rows,
    'Times are in seconds. One and Three give the means of 23 participant means. MEG columns use 20 participants and accepted trials only. Larger counts people with greater endpoint separation under three intervals. Median gives the median difference across all 20 people in normalised units.',
)
v = read('S3_cohorts')
rows = [[lab, int(r.animals), int(r.sessions), int(r.behavior_positive), int(r.neural_negative), int(r.both_directions), int(r.late_arm_negative)] for lab, r in zip(['ALM', 'D1 SPNs'], v.itertuples())]
add(
    11,
    'Directions of mouse effects within protocol',
    'Protocol|Mice|Sessions|Later lick|Neural lag|Both|Late subset',
    [23, 14, 19, 21, 21, 14, 23],
    rows,
    'Later lick and Neural lag give counts of mice with a positive latency difference and negative progress difference, respectively. Both requires both directions within mouse. Late subset counts animals with a lag after restricting trials to those without a lick before 1.4 s. The two protocols are analysed separately.',
)
df = read('F1_groups').merge(
    read('Table_threshold'),
    on=['architecture', 'condition_group', 'outer_fold'],
    validate='1:1',
)
v = []
for label, a in zip(['GRU', 'LSTM'], byarch(df)):
    for measure, cut in [('Mean', 0), ('Mean', 50), ('Mean', 75), ('Mean', 90), ('Mean', 95), ('Each', 95)]:
        z = a[a['empty_fraction' if measure == 'Mean' else 'worst_empty'] <= 1 - cut / 100 + 1e-10]
        v.append([
            label,
            measure,
            str(cut),
            str(len(z)),
            fmt(z.D.mean(), 4),
            fmt(z.D_NA.mean(), 4),
            fmt(gain(z), 2),
            fmt(100 * (z.D_NA < z.D).mean(), 1),
        ])
add(
    12,
    'Prediction gains by response detection threshold',
    'Family|Rule|Min. %|Groups|Duration|Full|Gain %|Better %',
    [19, 16, 16, 18, 21, 18, 19, 20],
    v,
    'Mean applies the threshold to the group average across all contributing networks. Each requires every network to meet it. Duration and Full are mean standardised absolute errors. Gain is the percentage reduction in error relative to Duration. Better is the percentage of groups with strictly lower error under Full.',
)
z = read('Table_production')
v = []
for (family, n, t, seconds), g in z.groupby(['architecture', 'recurrence_depth', 'base_interval_seconds', 'seconds']):
    v.append([
        family.upper(),
        str(n),
        fmt(t, 3),
        fmt(seconds, 3),
        str(len(g)),
        str(int(g.models.sum())),
        *pcs(g[['sequentiality', 'rotation', 'closure']].mean(), 3),
    ])
add(
    13,
    'Activity in tasks with similar nominal production times',
    'Family|N|T (s)|NT (s)|Cells|Models|Seq.|Rotation|Closure',
    [19, 8, 15, 18, 14, 18, 16, 21, 20],
    v,
    'N is target count and T the base interval. NT excludes calibration and the trailing window. The Cells column counts eligible cue probabilities. Each cell contains five networks. Seq. is whole-trial sequentiality. Closure is a normalised distance, with smaller values indicating a closer return. Values are descriptive means.',
)
if __name__ == '__main__':
    import csv
    folder = root / 'tables'
    folder.mkdir(exist_ok=True)
    notes = []
    for n in sorted(tables, key=int):
        title, headers, _, rows, footnote = tables[n]
        filename = f'Supplementary_Table_{n}.csv'
        with (folder / filename).open('w', newline='', encoding='utf-8-sig') as fp:
            writer = csv.writer(fp)
            writer.writerow(headers)
            for row in rows:
                writer.writerow([str(v).replace('−', '-') for v in row])
        notes.append(f'## Supplementary Table {n} | {title}\n\n{footnote}')
    (folder / 'Legends.md').write_text('\n\n'.join(notes) + '\n', encoding='utf-8')
