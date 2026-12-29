"""Render original plates from aggregate study exports. Python 3, numpy, pandas and matplotlib."""
from pathlib import Path
import os
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, NullLocator
from matplotlib.lines import Line2D
base = Path(__file__).resolve().parent
root = Path(os.environ.get('TEMPORAL_OUTPUT', base / 'build'))
source = Path(os.environ.get('TEMPORAL_SOURCE', base / 'source'))
(root / 'panels').mkdir(parents=True, exist_ok=True)
out = root / 'artwork'
out.mkdir(exist_ok=True)
G, R, O, M, B = ('#455145', '#8b3c24', '#c08160', '#93c497', '#e9decd')
C = [G, R, O, M]
mk = ['o', 's', '^', 'D']
names = ['GRU', 'LSTM', 'Rate RNN', 'TCN']
arch = ['gru', 'lstm', 'rate_rnn', 'tcn']
feat = [
    'sequentiality',
    'rotationality',
    'trajectory_closure',
    'participation_ratio',
    'temporal_scaling_gamma',
    'boundary_convergence',
]
labels = ['Sequentiality', 'Rotation', 'Closure', 'Dimension', 'Scaling', 'Convergence']


def read(n):
    return pd.read_csv(source / (n + '.csv'))


def gain(v):
    return 100 * (1 - v.D_NA.mean() / v.D.mean())


def settings():
    """Shared print and vector settings for all quantitative panels."""
    return {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
        'font.size': 7,
        'axes.labelsize': 7,
        'axes.titlesize': 7,
        'axes.titleweight': 'bold',
        'axes.linewidth': 0.55,
        'axes.edgecolor': G,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.major.width': 0.5,
        'ytick.major.width': 0.5,
        'xtick.major.size': 2.3,
        'ytick.major.size': 2.3,
        'xtick.major.pad': 2.5,
        'ytick.major.pad': 2.5,
        'axes.labelpad': 3,
        'lines.linewidth': 1,
        'lines.markersize': 4.5,
        'text.color': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'legend.fontsize': 6.6,
        'legend.frameon': True,
        'legend.edgecolor': 'white',
        'legend.framealpha': 1,
        'legend.handlelength': 1.35,
        'legend.handletextpad': 0.4,
        'legend.columnspacing': 1.15,
        'legend.borderpad': 0.1,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'svg.hashsalt': 'temporal',
    }
# Each tuple gives the axis count, panel-letter offset and height in mm.
layout = {
    'Fig1_bh': (7, 1, 148),
    'Fig2': (8, 0, 200),
    'Fig3': (8, 0, 200),
    'Fig4': (6, 0, 151),
    'Fig5': (6, 0, 151),
    'FigS1': (6, 0, 151),
    'FigS2': (6, 0, 151),
    'FigS3': (6, 0, 151),
    'FigS4': (6, 0, 151),
}


def block(name, first, count):
    return [(name, i) for i in range(first, first + count)]
# Analysis IDs follow the original exports. F4 supplies Fig. 3 and Fig. S2.
routes = {
    'F1': block('Fig1_bh', 0, 7),
    'F2': block('Fig2', 0, 8),
    'F3': block('Fig3', 0, 6),
    'F4': [('Fig3', 6)] + block('FigS2', 0, 3) + [('Fig3', 7)] + block('FigS2', 3, 3),
    'F5': block('Fig4', 0, 6),
    'F6': block('Fig5', 0, 6),
    'S1': block('FigS1', 0, 6),
    'S2': block('FigS3', 0, 6),
    'S3': block('FigS4', 0, 6),
}
plates = {}


def new(key, titles):
    ax = []
    assert len(titles) == len(routes[key])
    for (name, i), title in zip(routes[key], titles):
        count, offset, height = layout[name]
        if name not in plates:
            plates[name] = plt.figure(figsize=(183 / 25.4, height / 25.4))
        fig = plates[name]
        col = i % 2
        row = i // 2
        if count == 7 and i < 3:
            left = [0.092, 0.426, 0.759][i]
            marker = [0.005, 0.338, 0.669][i]
            width = 0.216
            top = 12.8
            h = 28
        else:
            if count == 7:
                col = (i - 3) % 2
                row = 1 + (i - 3) // 2
            left = 0.122 + 0.496 * col
            marker = 0.009 + 0.496 * col
            width = 0.35
            stride = 48 if count == 7 else 49.2
            top = 13.2 + stride * row
            h = stride - 19.5
        a = fig.add_axes([left, 1 - (top + h) / height, width, h / height])
        fig.text(
            marker,
            1 - (top - 4.3) / height,
            chr(97 + i + offset),
            fontsize=9,
            va='baseline',
            fontweight='bold',
        )
        fig.text(left, 1 - (top - 4.3) / height, title, fontsize=7.4, va='baseline', fontweight='bold')
        a.tick_params(color=G)
        a.yaxis.set_major_locator(MaxNLocator(nbins=4))
        a.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.append(a)
    return ax


def save_all():
    for name, fig in plates.items():
        assert len(fig.axes) == layout[name][0]
        for fmt in ('svg', 'pdf', 'png'):
            fig.savefig(
                (root / 'panels' if '_' in name else out) / (name + '.' + fmt),
                dpi=450,
                facecolor='white',
                metadata={'Date': None} if fmt == 'svg' else {'CreationDate': None} if fmt == 'pdf' else {},
            )
        plt.close(fig)


def grid(a, d='y'):
    a.set_axisbelow(True)
    a.grid(axis=d, color=B, lw=0.55)


def zero(a, dim='y'):
    (a.axhline if dim == 'y' else a.axvline)(0, color=G, lw=0.65, ls=(0, (3, 2)), zorder=1)


def key(a, lab, co, ma, loc='best', ncol=2, **kw):
    a.legend([Line2D([0], [0], ls='none', marker=m, color=c, ms=4.3, markeredgecolor=G if c in [M, B] else c, mew=0.45) for c, m in zip(co, ma)], lab, loc=loc, ncol=ncol, **kw)


def points(a, x, y, i, s=21, **kw):
    a.scatter(x, y, s=s, c=C[i], marker=mk[i], ec=G if i > 1 else C[i], lw=0.45, zorder=4, **kw)


def cats(a, lab, xlab):
    a.set_yticks(range(len(lab)), lab)
    a.set_ylim(len(lab) - 0.45, -0.55)
    a.set_xlabel(xlab)
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0, pad=4)
    grid(a, 'x')


def paired(a, v, w, lab, xlab, lim=None):
    cats(a, lab, xlab)
    for j, (x, y) in enumerate(zip(v, w)):
        a.plot([x, y], [j - 0.11, j + 0.11], color=O, lw=1)
    for i, vs in enumerate([v, w]):
        points(a, vs, np.arange(len(lab)) + (2 * i - 1) * 0.11, i, 17)
    if lim:
        a.set_xlim(*lim)


def byarch(df):
    return [df[df.architecture == s] for s in arch[:2]]


def two(a, x, ys):
    for i, v in enumerate(ys):
        a.plot(x, v, c=C[i], marker=mk[i], ms=4, lw=1.05, label=names[i])


def duo(a):
    key(a, names[:2], C, mk, 'upper right')


def win_data():
    """Count groups with strictly lower error than the duration baseline."""
    rows = []
    for v in byarch(read('F1_groups')):
        for term in ('D_A', 'D_N', 'D_NA'):
            n = (v[term] < v.D).sum()
            rows.append((v.architecture.iloc[0], term, len(v), n, 100 * n / len(v)))
    return pd.DataFrame(rows, columns=['architecture', 'predictor', 'total', 'lower_MAE', 'pct'])


def stratified():
    """Compute each count-by-cue mean over effective task groups."""
    g = read('F1_groups')
    v = read('F2_features').query("metric=='sequentiality'")
    keys = ['architecture', 'condition_group', 'outer_fold']
    df = v.merge(g[keys + ['N', 'cue']], on=keys, validate='one_to_one')
    assert len(df) == len(g) == 741
    t = df.groupby(['architecture', 'N', 'cue']).agg(
        groups=('D', 'size'),
        duration=('D', 'mean'),
        full=('D_NA', 'mean'),
    ).reset_index()
    t['MAE_saved'] = t.duration - t.full
    return t


def write_summaries():
    d = root / 'derived'
    d.mkdir(exist_ok=True)
    win_data().to_csv(d / 'Fig1d.csv', index=False)
    stratified().to_csv(d / 'Fig2ef.csv', index=False)


def f1():
    """Figure 1b–h. Task groups, predictive gains, folds and shuffles."""
    ax = new(
        'F1',
        ['Trial duration', 'Prediction error', 'Groups improved', 'GRU held-out conditions', 'LSTM held-out conditions', 'Error reduction in each test fold', 'Intact and shuffled task assignments'],
    )
    a, b, wins, c, d, e, f = ax
    z = read('F1_groups')
    q = byarch(z)
    ns = [1, 2, 3, 4, 6, 8]
    for i, v in enumerate(q):
        a.scatter(v.N + (i - 0.5) * 0.27, v.D_seconds, s=6, marker=mk[i], color=C[i], linewidth=0, alpha=0.72)
    a.set_ylim(0.76, 750)
    a.set_yscale('log')
    a.set_yticks([1, 3, 10, 30, 100], ['1', '3', '10', '30', '100'])
    a.yaxis.set_minor_locator(NullLocator())
    a.set_xticks(ns)
    a.set(xlabel='Requested targets', ylabel='Duration (s)')
    grid(a)
    key(a, names[:2], C, mk, 'upper left', ncol=2)
    vs = [v[['D', 'D_A', 'D_N', 'D_NA']].mean().values for v in q]
    paired(b, *vs, ['Duration', '+ Cues', '+ Count', '+ Both'], 'Standardized MAE', (0.35, 0.68))
    b.set_xticks([0.4, 0.5, 0.6])
    counts = win_data()
    paired(wins, *[sub.pct.values for sub in byarch(counts)], ['+ Cues', '+ Count', '+ Both'], 'Groups with lower MAE (%)', (48, 97))
    wins.set_xticks([50, 60, 70, 80, 90])
    wins.axvline(50, c=G, ls='--', lw=0.6, zorder=1)
    for i, (p, v) in enumerate(zip([c, d], q)):
        p.plot([0.04, 20], [0.04, 20], lw=0.8, c=O, ls='--')
        p.scatter(v.D, v.D_NA, c=C[i], marker=mk[i], s=6, alpha=0.67, lw=0)
        p.set(
            xscale='log',
            yscale='log',
            xlim=(0.04, 20),
            ylim=(0.04, 20),
            xlabel='Duration MAE',
            ylabel='Full MAE',
        )
        for k in [p.xaxis, p.yaxis]:
            k.set_ticks([0.05, 0.2, 1, 5, 20], labels=['0.05', '0.2', '1', '5', '20'])
            k.set_minor_locator(NullLocator())
        grid(p, 'both')
    for i, v in enumerate(q):
        points(e, np.arange(1, 6) + (i - 0.5) * 0.16, [gain(w) for _, w in v.groupby('outer_fold')], i)
    e.set(xticks=range(1, 6), xlabel='Held-out fold', ylabel='MAE reduction (%)', ylim=(0, 37))
    grid(e)
    key(e, names[:2], C, mk, 'lower left')
    h = read('F1_shuffle').query("scope=='all'").set_index('architecture').loc[arch[:2]]
    cats(f, names[:2], 'Standardized MAE')
    f.set_ylim(1.5, -1.1)
    for i, r in enumerate(h.itertuples()):
        f.plot([r.null025, r.null975], [i, i], lw=2.4, color=O)
        f.plot(r.median, i, marker='|', ms=7, mew=1.3, color=R)
        points(f, r.intact, i, i)
    f.legend(
        [Line2D([], [], marker='o', c=G, ls=''), Line2D([], [], marker='s', c=R, ls=''), Line2D([], [], lw=2, c=O, marker='|', mec=R)],
        ['GRU', 'LSTM', 'Shuffled'],
        loc='upper left',
        ncol=3,
    )


def f2():
    """Figure 2. Features, omissions and count-by-cue strata."""
    ax = new(
        'F2',
        ['Prediction gains by feature', 'Gain after omitting one feature', 'GRU sequentiality', 'LSTM sequentiality', 'GRU sequentiality error reduction', 'LSTM sequentiality error reduction', 'Sequentiality across held-out folds', 'Boundary convergence across held-out folds'],
    )
    a, b, c, d, p1, p2, e, f = ax
    q = byarch(read('F2_features'))
    z = byarch(read('F1_groups'))
    paired(a, *[[gain(v[v.metric == s]) for s in feat] for v in q], labels, 'MAE reduction (%)', (-38, 66))
    zero(a, 'x')
    paired(b, *[[gain(v[v.metric != s]) for s in feat] for v in q], labels, 'Remaining MAE reduction (%)', (0, 39))
    b.set_ylim(5.65, -1.85)
    key(b, names[:2], C, mk, 'upper left')
    for p, v in zip([c, d], z):
        df = v.groupby(['N', 'cue']).S.mean().unstack()
        for i, (_, s) in enumerate(df.items()):
            p.plot(
                s.index,
                s,
                marker=mk[i],
                c=C[i],
                mec=G if i > 1 else C[i],
                mew=0.45,
                ms=4,
                ls=['-', '--', '-.', ':'][i],
            )
        p.set(xticks=df.index, xlabel='Requested targets', ylabel='Mean sequentiality', ylim=(0.13, 0.51))
        grid(p)
        key(p, ['0', '1/3', '2/3', '1'], C, mk, 'upper right', title='Cue probability', title_fontsize=6.6)
    for p, v in zip([p1, p2], byarch(stratified())):
        frame = v.pivot(index='cue', columns='N', values='MAE_saved')
        pal = mpl.colors.LinearSegmentedColormap.from_list('saved', [(0, B), (0.24, M), (1, G)])
        for iy, row in enumerate(frame.values):
            for ix, x in enumerate(row):
                col = O if x < 0 else pal(min(0.54, x / 2.2 * 0.54))
                p.add_patch(mpl.patches.Rectangle(
                    (ix - 0.5, iy - 0.5),
                    1,
                    1,
                    facecolor=col,
                    edgecolor='white',
                    lw=1.25,
                ))
                p.text(
                    ix,
                    iy,
                    f'{x:.2f}'.replace('-', '−'),
                    fontsize=7,
                    color='black',
                    va='center',
                    ha='center',
                )
        p.set(
            xlim=(-0.5, 5.5),
            ylim=(3.5, -0.5),
            xticks=range(6),
            xticklabels=frame.columns,
            yticks=range(4),
            yticklabels=['0', '1/3', '2/3', '1'],
            xlabel='Requested targets',
            ylabel='Cue probability',
        )
        for sp in p.spines.values():
            sp.set_visible(False)
        p.tick_params(length=0)
    for p, met in zip([e, f], [feat[0], feat[-1]]):
        for i, v in enumerate(q):
            r = v[v.metric == met].groupby('outer_fold').mean(numeric_only=True)
            points(p, np.arange(1, 6) + (i - 0.5) * 0.18, r.D - r.D_NA, i)
        p.set(xlabel='Held-out fold', ylabel='MAE reduction', xticks=range(1, 6))
        grid(p)
        zero(p)
        if p == e:
            p.set_ylim(-0.02, 0.62)
            key(p, names[:2], C, mk, 'lower left')
        else:
            p.margins(y=0.15)


def f3():
    """Figure 3a–f. Cross-architecture comparisons."""
    ax = new(
        'F3',
        ['Four architectures at the first seed', 'Three recurrent families at five seeds', 'Detection and timing at the first seed', 'Behavioural overlap across families', 'Error reduction in individual tasks', 'Rate RNN by task and cue availability'],
    )
    a, b, c, d, e, f = ax
    fx = read('F3_effects')
    be = read('F3_behaviour')
    cs = read('F3_cells')
    su = read('F3_support')
    for p, pan, n in [(a, 'four', 4), (b, 'three', 3)]:
        sub = fx[fx.panel == pan].pivot(index='arch', columns='spec', values='gain_pct').loc[arch[:n]]
        cats(p, names[:n], 'MAE reduction (%)')
        zero(p, 'x')
        for j, r in enumerate(sub.itertuples()):
            p.plot([r.P0, r.P1_adjusted], [j, j], c=O, lw=1.3)
            p.plot(r.P0, j, 'o', mfc='white', mec=G, mew=1)
            p.plot(r.P1_adjusted, j, 's', c=R, ms=3.8)
        p.set_xlim(-13, 40)
        p.set_ylim(n - 0.5, -1.35)
        p.legend(
            [Line2D([], [], marker='o', mfc='white', mec=G, ls=''), Line2D([], [], marker='s', color=R, ls='')],
            ['Unadjusted', 'Adjusted'],
            loc='upper left',
            ncol=2,
        )
    q = be[be.panel == 'four'].set_index('arch').loc[arch]
    for i, r in enumerate(q.itertuples()):
        x, y = (100 * r.hit_rate, 1000 * r.conditional_s)
        points(c, x, y, i, 28)
        c.annotate(
            names[i],
            (x, y),
            xytext=[(0, 6), (-5, 6), (6, -2), (-20, 7)][i],
            textcoords='offset points',
            fontsize=6.8,
        )
    c.set(xlim=(20, 96), ylim=(135, 435), xlabel='Targets detected (%)', ylabel='Conditional MAE (ms)')
    grid(c, 'both')
    cats(d, ['Four families', 'Three families'], 'Condition–seed blocks (%)')
    d.set_xlim(0, 106)
    d.set_ylim(1.58, -1.04)
    for j, r in enumerate(su.set_index('panel').loc[['four', 'three']].itertuples()):
        for x, h, col in [(0, r.blocks, B), (0, r.detected, O), (0, r.overlap, G)]:
            d.barh(j, 100 * h / r.blocks, height=0.46, color=col)
        d.text(97, j, f'{r.overlap}/{r.blocks}', ha='right', va='center')
    d.legend([mpl.patches.Patch(color=k) for k in [G, O, B]], ['Overlap', 'Detected only', 'Other'], ncol=3, loc='upper left', fontsize=6.2, handlelength=1)
    w = cs[(cs.panel == 'three') & (cs.model_spec == 'P0')]
    cats(e, names[:3], 'MAE saved per condition')
    zero(e, 'x')
    for i, A in enumerate(arch[:3]):
        v = -w[w.arch == A].delta.sort_values().values
        points(e, v, i + np.linspace(-0.23, 0.23, 12), i, 11)
        e.scatter(v.mean(), i, marker='D', fc='white', ec='black', s=18, zorder=6, lw=0.75)
    w = w[w.arch == 'rate_rnn'].sort_values('cell')
    vs = -w.delta.values.reshape(4, 3)
    for i, v in enumerate(vs):
        f.plot(
            range(3),
            v,
            c=C[i],
            marker=mk[i],
            mec=G if i > 1 else C[i],
            mew=0.45,
            ls=['-', '--', '-.', ':'][i],
        )
    f.set(
        xticks=range(3),
        xticklabels=['0.627', '1.312', '2.744'],
        xlabel='Base interval (s)',
        ylabel='MAE reduction',
        ylim=(-0.58, 0.18),
    )
    grid(f)
    zero(f)
    key(
        f,
        ['1, off', '1, on', '4, off', '4, on'],
        C,
        mk,
        'lower left',
        title='Targets, cues',
        title_fontsize=6.5,
    )


def f4():
    """Figures 3g–h and S2. Time constants and mouse intervention summaries."""
    ax = new(
        'F4',
        ['Detection after changing the time constant', 'Complete trials', 'Signed timing error', 'Absolute timing error', 'Sequentiality after changing the time constant', 'Rotationality', 'Mouse first-lick latency', 'Mouse neural progress'],
    )
    d = read('F4_cells')
    h = read('F4_summary')
    fields = [
        'event_fraction',
        'trial_coverage',
        'mean_signed_s',
        'mean_abs_s',
        'change_sequentiality',
        'change_rotationality',
    ]
    for j, (p, k) in enumerate(zip(ax, fields)):
        r = d.pivot(index='tau', columns='cell', values=k)
        r *= 100 if j < 2 else 1
        for _, s in r.items():
            p.plot(s.index, s, c=B, lw=0.8, marker='o', mfc=M, mec=G, mew=0.25, ms=2.6)
        p.plot(r.index, r.mean(axis=1), color=R, marker='D', ms=4.2, lw=1.35, zorder=4)
        if j < 4:
            u = h[h.metric == k]
            lo = u.leave_one_cell_out_min * (100 if j < 2 else 1)
            hi = u.leave_one_cell_out_max * (100 if j < 2 else 1)
            xs = u.multiplier + 0.016
            p.vlines(xs, lo, hi, color=G, lw=1.05, zorder=5)
            for val in [lo, hi]:
                p.hlines(val, xs - 0.0045, xs + 0.0045, color=G, lw=0.8, zorder=5)
        p.set(
            xticks=r.index,
            xlim=(0.765, 1.235),
            xlabel='Time constant multiplier',
            ylabel=['Change (pp)', 'Change (pp)', 'Change (s)', 'Change (s)', 'Index change', 'Index change'][j],
        )
        zero(p)
        grid(p)
        p.margins(y=0.11)
    z = read('F4_mouse')
    for p, cols, xlim in [(ax[6], ['behavior_delay_seconds', 'behavior_ci_low', 'behavior_ci_high'], (-0.12, 2.55)), (ax[7], ['neural_progress_seconds', 'neural_ci_low', 'neural_ci_high'], (-0.8, 0.07))]:
        cats(p, ['ALM', 'D1 SPNs'], 'Intervention minus control (s)')
        zero(p, 'x')
        for j, (_, row) in enumerate(z.iterrows()):
            p.plot([row[cols[1]], row[cols[2]]], [j, j], color=C[j], lw=1.25)
            points(p, row[cols[0]], j, j, 24)
        p.set_xlim(*xlim)


def f5():
    """Figure 4. Human interval reproduction and MEG."""
    ax = new(
        'F5',
        ['Reproduction time in 23 participants', 'Accepted MEG trials in 20 participants', 'Extra time across all 23 participants', 'Extra time in the MEG sample', 'MEG endpoint separation', 'Larger MEG endpoint separation'],
    )
    a, b, c, d, e, f = ax
    z = read('F5_times')
    v = read('F5_MEG').query("metric=='window_endpoint_distance'")
    q = read('F5_behaviour')
    x = np.arange(3)
    labels = [str(i) for i in z.total]
    for p, k, l in [(a, 'one', 'three'), (b, 'meg_one', 'meg_three')]:
        cats(p, [a + ' s' for a in labels], 'Reproduced time (s)')
        p.set_xlim(1.35, 3.84)
        p.set_ylim(2.55, -1.3)
        for j, r in z.iterrows():
            p.plot([r[k], r[l]], [j, j], c=O, lw=1.3)
            points(p, r[k], j, 0, 21)
            points(p, r[l], j, 1, 19)
            p.plot(r.total, j, marker='|', mec=G, ms=8, mew=1.05, ls='none')
        p.legend([Line2D([], [], marker=k, color=co, ls='none', ms=size) for k, co, size in [('o', G, 4), ('s', R, 4), ('|', G, 7)]], ['One', 'Three', 'Target'], loc='upper left', ncol=3)
    interval(c, x, q.relative3_minus1_s * 1000, q.low_s * 1000, q.high_s * 1000)
    c.set(ylabel='Difference (ms)', ylim=(0, 670))
    u = v[v['mode'] == 'paired'].sort_values('total')
    interval(d, x, u.dt * 1000, u.dt_min * 1000, u.dt_max * 1000, 1)
    zero(d)
    d.set(ylabel='Difference (ms)', ylim=(-500, 1550))
    for j, k in enumerate(['paired', 'duration_HC3']):
        df = v[v['mode'] == k].sort_values('total')
        interval(e, x + (j - 0.5) * 0.18, df.effect, df.low, df.high, j)
    zero(e)
    e.set(ylabel='Difference in distance', ylim=(-0.45, 1.52))
    key(e, ['Paired', 'Adjusted'], C, mk, 'upper left')
    f.bar(x, 20, color=B, width=0.5)
    f.bar(x, z.positive, color=G, width=0.5)
    f.set(ylabel='Participants', yticks=[0, 5, 10, 15, 20], ylim=(0, 21))
    for i, value in enumerate(z.positive):
        f.text(i, value + 0.77, f'{int(value)}/20', ha='center', fontsize=6.9)
    for p in [c, d, e, f]:
        p.set(xticks=x, xticklabels=labels, xlim=(-0.48, 2.48), xlabel='Target duration (s)')
        grid(p)


def f6():
    """Figure 5. Neural prediction baselines and calibration."""
    ax = new(
        'F6',
        ['Macaque frontal cortex', 'Interval production EEG', 'Macaque errors by feature', 'EEG errors by feature', 'Human recordings before calibration', 'After calibration across participants'],
    )
    a, b, c, d, e, f = ax
    h = read('F6_GP')
    v = read('F6_calibration').query("context=='pooled'")
    for i, (p, w, ds) in enumerate([(a, c, 'DMFC'), (b, d, 'EEG15')]):
        q = h[h.dataset == ds].set_index('metric')
        x = q.loc['all6']
        cats(p, ['Mean', 'Duration', 'Frozen GP', 'Shuffled'], 'Six-feature MAE')
        for j, col in enumerate(['mean', 'duration', 'gp']):
            points(p, x[col], j, [0, 3, 1][j], 25)
        p.plot([x.null_low, x.null_high], [3, 3], c=O, lw=2.2)
        p.plot(x.null_median, 3, '|', ms=7, mew=1.3, c=R)
        p.margins(x=0.12)
        wv = q.loc[feat].vs_mean
        cats(w, labels, 'GP minus mean MAE')
        zero(w, 'x')
        for j, x in enumerate(wv):
            w.plot([0, x], [j, j], c=O, lw=1.2)
            w.plot(x, j, 'o', c=R if x > 0 else G, ms=4.1)
        w.set_xlim(-0.39, 1.15)
    u = v[v['mode'] == 'frozen'].set_index('modality').loc[['eeg', 'meg']]
    cats(e, ['Cueing EEG', 'Timing MEG'], 'Four-feature MAE')
    e.set_ylim(1.55, -1.18)
    for i, col in enumerate(['mean', 'total', 'model']):
        points(e, u[col], np.arange(2) + 0.18 * (i - 1), [0, 3, 1][i], 20)
    key(e, ['Mean', 'Total duration', 'Model'], [G, M, R], ['o', 'D', 's'], 'upper left', 3)
    e.set_xlim(0.56, 2.1)
    u = v[v['mode'] != 'frozen']
    cats(f, ['EEG', 'EEG + cue', 'MEG'], 'Model minus reference MAE')
    f.set_ylim(2.57, -1.24)
    zero(f, 'x')
    for j, ref in enumerate(['mean', 'total']):
        for i, (_, r) in enumerate(u.iterrows()):
            y = i + 0.23 * (j - 0.5)
            f.plot([r[ref + '_lo'], r[ref + '_hi']], [y, y], lw=1.2, c=[G, R][j])
            points(f, r['vs_' + ref], y, j, 16)
    key(f, ['Mean', 'Total duration'], C, mk, 'upper left')
    f.set_xticks([-0.02, -0.01, 0, 0.01])
    f.set_xlim(-0.022, 0.011)


def s1():
    """Figure S1. Training, detection and sensitivity checks."""
    ax = new(
        'S1',
        ['Training and input controls in GRUs', 'Training and input controls in LSTMs', 'Detection across the primary grid', 'Error reduction by detection status', 'Prediction gain across target counts', 'Influence of the largest baseline error'],
    )
    a, b, c, d, e, f = ax
    h = read('S1_controls')
    z = byarch(read('F1_groups'))
    for p, x in zip([a, b], byarch(h)):
        x = x.set_index('family').loc[[
            'primary',
            'untrained',
            'explicit_tempo',
            'fixed_tempo',
            'explicit_target_position',
        ]]
        paired(
            p,
            x.D_MAE,
            x.D_NA_MAE,
            ['Trained', 'Untrained', 'Tempo input', 'Fixed tempo', 'Position input'],
            'Standardized MAE',
            (0.34, 2.06),
        )
        p.set_ylim(4.58, -1.52)
        key(p, ['Duration', 'Full'], C, mk, 'upper left')
    for i, r in enumerate(z):
        vals = np.sort(r.empty_fraction.values)
        c.step(
            vals,
            np.arange(1, len(r) + 1) / len(r) * 100,
            where='post',
            c=C[i],
            ls=['-', '--'][i],
            lw=1.35,
        )
    c.set(
        xlabel='Fraction of trials with no detections',
        ylabel='Cumulative groups (%)',
        xticks=[0, 0.25, 0.5, 0.75, 1],
    )
    grid(c)
    c.legend([Line2D([], [], ls=style, c=co, lw=1.3) for style, co in zip(['-', '--'], C)], names[:2], loc='upper left', ncol=2)
    paired(d, *[[gain(q[q.subset == k]) for k in ['All', 'Some', 'Zero']] for q in z], ['All', 'Some', 'None'], 'MAE reduction (%)', (0, 36))
    two(e, [1, 2, 3, 4, 6, 8], [[gain(v) for _, v in x.groupby('N')] for x in z])
    e.set(xticks=[1, 2, 3, 4, 6, 8], xlabel='Requested targets', ylabel='MAE reduction (%)', ylim=(0, 48))
    grid(e)
    key(e, names[:2], C, mk, 'upper center')
    paired(f, *[[gain(q), gain(q.drop(q.D.idxmax()))] for q in z], ['All groups', 'Largest omitted'], 'MAE reduction (%)', (18, 31))
    key(f, names[:2], C, mk, 'upper left')
    f.set_ylim(1.65, -1.15)


def interval(p, x, y, lo, hi, i=0):
    p.vlines(x, lo, hi, color=C[i], lw=1.1)
    points(p, x, y, i, 17)


def s2():
    """Figure S3. Duration and MEG contrasts."""
    ax = new(
        'S2',
        ['Extra time relative to target duration', 'Longer reproduction in the MEG sample', 'Endpoint distance', 'Rotationality', 'Participation ratio', 'Sequentiality'],
    )
    a, b, *w = ax
    q = read('F5_behaviour')
    v = read('F5_MEG')
    x = np.arange(3)
    interval(a, x, q.relative3_minus1 * 100, q.low * 100, q.high * 100)
    a.set(ylabel='Difference (% of target)', ylim=(0, 25))
    u = read('F5_times')
    b.bar(x, 20, color=B, width=0.5)
    b.bar(x, u.extra_time_n, color=R, width=0.5)
    for i, val in enumerate(u.extra_time_n):
        b.text(i, val + 0.68, f'{int(val)}/20', ha='center', fontsize=6.8)
    b.set(ylabel='Participants', ylim=(0, 21), yticks=[0, 5, 10, 15, 20])
    for p, met in zip(w, ['window_endpoint_distance', 'rotationality', 'participation_ratio', 'sequentiality']):
        for j, k in enumerate(['paired', 'duration_HC3']):
            df = v[(v.metric == met) & (v['mode'] == k)].sort_values('total')
            interval(p, x + (j - 0.5) * 0.16, df.effect, df.low, df.high, j)
        zero(p)
        p.set_ylabel('Index difference')
        p.margins(y=0.12)
    for p in ax:
        p.set(xticks=x, xticklabels=['1.6', '2.4', '3.6'], xlim=(-0.48, 2.48), xlabel='Target duration (s)')
        grid(p)
    key(w[0], ['Paired', 'Adjusted'], C, mk, 'upper left', ncol=2)


def s3():
    """Figure S4. Macaque, bird and mouse comparisons."""
    ax = new(
        'S3',
        ['Macaque tapping intervals', 'Macaque firing rates', 'Song-related activity in four recordings', 'Direction of both mouse effects', 'Progress before early-lick exclusion', 'Progress after early-lick exclusion'],
    )
    a, b, c, d, e, f = ax
    for p, endpoint, yl in [(a, 'mean_interval_ms', 'Interval change (ms)'), (b, 'Hz', 'Firing-rate change (Hz)')]:
        z = read('S3_rates')
        z = z[(z.endpoint == endpoint) & (z.ms != 'overall')]
        interval(p, range(5), z.CC_minus_SC, z.descriptive_lo, z.descriptive_hi)
        p.set(xticks=range(5), xticklabels=z.ms, xlim=(-0.35, 4.35), xlabel='Pacing interval (ms)', ylabel=yl)
        grid(p)
        zero(p)
    z = read('S3_song')
    cats(c, z.series, 'Correlation')
    c.set_ylim(3.6, -1.55)
    zero(c, 'x')
    for j, col in enumerate(['r', 'reverse', 'shift']):
        points(c, z[col], np.arange(4) + (j - 1) * 0.18, j, 15)
    key(c, ['Aligned', 'Reversed', 'Shifted'], C, mk, 'upper left', 3)
    z = read('F4_mouse')
    q = read('S3_cohorts')
    cats(d, ['ALM', 'D1 SPNs'], 'Mice with later licking and a neural lag')
    d.set(xticks=[0, 3, 6, 9, 12], xlim=(0, 13))
    d.barh([0, 1], q.animals, color=B, height=0.48)
    d.barh([0, 1], q.both_directions, color=[G, R], height=0.48)
    for i, r in enumerate(q.itertuples()):
        d.text(r.animals + 0.25, i, f'{r.both_directions}/{r.animals}', va='center', fontsize=6.8)
    for p, cols in zip([e, f], [['neural_progress_seconds', 'neural_ci_low', 'neural_ci_high'], ['seconds', 'lo', 'hi']]):
        cats(p, ['ALM', 'D1 SPNs'], 'Intervention minus control (s)')
        zero(p, 'x')
        for j, (_, r) in enumerate(z.iterrows()):
            p.plot([r[cols[1]], r[cols[2]]], [j, j], color=C[j], lw=1.2)
            points(p, r[cols[0]], j, j, 22)
        p.set_xlim(-0.8, 0.07)
if __name__ == '__main__':
    with mpl.rc_context(settings()):
        for fn in (f1, f2, f3, f4, f5, f6, s1, s2, s3):
            fn()
        write_summaries()
        save_all()
