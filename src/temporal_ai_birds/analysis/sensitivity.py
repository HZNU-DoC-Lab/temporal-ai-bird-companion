"""Post hoc checks for Figs. 1h and 3g,h and Supplementary Note 5."""

from pathlib import Path
import numpy as np
import pandas as pd


def read(path):
    return pd.read_csv(
        path, sep="\t" if path.suffix == ".tsv" else ",", float_precision="round_trip"
    )


def same(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, equal_nan=False)


def network(root):
    models = read(root / "data/models.tsv")
    models = models[(models.arch == "rate_rnn") & models.tau.isin([1.0, 1.2])].copy()
    keys = ["cell", "model", "seed", "eval_seed"]
    a, b = [models[models.tau == x].set_index(keys).sort_index() for x in [1.0, 1.2]]
    if (
        not a.index.equals(b.index)
        or not a.index.is_unique
        or len(a) != 60
        or not a.reset_index()
        .groupby("cell")
        .seed.apply(lambda x: sorted(x) == list(range(5)))
        .all()
    ):
        raise ValueError("Expected the same five networks per task")
    same(a.expected, b.expected)
    for z in [a, b]:
        same(z.detected / z.expected, z.event_fraction)
    raw = read(root / "data/rate-tau.tsv")
    raw = (
        raw[raw.multiplier == 1.2]
        .set_index(["demand_cell_id", "model", "seed_index", "evaluation_seed"])
        .sort_index()
    )
    if not raw.index.equals(a.index):
        raise ValueError("Unmatched time constant records")
    changes = pd.DataFrame(
        dict(
            baseline=a.event_fraction,
            perturbed=b.event_fraction,
            change_sequentiality=raw.change_sequentiality.values,
        ),
        index=a.index,
    )
    cells = changes.groupby(level="cell").mean()
    cells["change_detection_pp"] = 100 * (cells.perturbed - cells.baseline)
    cells["responsive"] = (changes.baseline > 0).groupby(level="cell").any()
    reference = read(root / "visualization/source/F4_cells.csv")
    ref = reference[reference.tau == 1.2].set_index("cell").sort_index()
    if not ref.index.equals(cells.index):
        raise ValueError("Different figure tasks")
    same(cells.change_detection_pp, 100 * ref.event_fraction)
    same(cells.change_sequentiality, ref.change_sequentiality)
    groups = []
    for name, g in [("all", cells), ("responsive", cells[cells.responsive])]:
        groups.append(
            dict(
                tasks=name,
                n=len(g),
                increased=int((g.change_sequentiality > 0).sum()),
                change_sequentiality=g.change_sequentiality.mean(),
                change_detection_pp=g.change_detection_pp.mean(),
            )
        )
    return {"rate_tasks": cells.reset_index(), "rate_summary": pd.DataFrame(groups)}


def permutations(root):
    path = root / "outputs/shuffles"
    summary = read(path / "F1_shuffle.csv")
    draws = read(path / "shuffle_errors.csv")
    results = []
    for r in summary[summary.scope == "all"].itertuples():
        s = draws[(draws.scope == r.scope) & (draws.architecture == r.architecture)]
        if sorted(s.shuffle) != list(range(1, 1001)) or not np.isfinite(s.mae).all():
            raise ValueError("Invalid shuffles")
        k = int((s.mae <= r.intact).sum())
        if k != r.no_worse:
            raise ValueError("Permutation count mismatch")
        results.append(
            dict(
                architecture=r.architecture,
                groups=r.groups,
                intact=r.intact,
                draws=len(s),
                no_worse=k,
                p_one_sided=(k + 1) / (len(s) + 1),
            )
        )
    if sorted(r["architecture"] for r in results) != ["gru", "lstm"]:
        raise ValueError("Missing architecture")
    return {"permutation": pd.DataFrame(results)}


def meg(root):
    data = root / "data/sensitivity"
    counts = read(data / "meg_counts.csv").set_index("pT")
    cond = read(data / "meg_conditions.csv")
    draws = read(data / "meg_draws.csv")
    checks = read(data / "meg_shuffle_check.csv").set_index("pT")
    if (
        len(draws) != 16000
        or set(counts.index) != {3, 4, 5, 50}
        or cond.duplicated(["pT", "n", "total"]).any()
    ):
        raise ValueError("Incomplete MEG data")
    for key, target in [
        ("retained", "retained"),
        ("removed", "removed_vs_50"),
        ("people", "cells"),
    ]:
        same(cond.groupby("pT")[key].sum(), counts.sort_index()[target])
    output = []
    from development.scripts.meg_duration import holm

    for cohort, suffix, stats in [
        ("available", "H2_comparison", "H3_comparison"),
        ("complete", "complete_people", "complete_H3"),
    ]:
        h2 = read(data / f"meg_{suffix}.csv")
        h3 = read(data / f"meg_{stats}.csv")
        if len(h3) != 96 or h3.duplicated(["pT", "total", "mode", "metric"]).any():
            raise ValueError("MEG contrast mismatch")
        if cohort == "available":
            ref = root / "data/figures/human"
            for table, file, keys in [
                (h2, "meg_scores", ["mode", "context"]),
                (h3, "meg_duration", ["total", "mode", "metric"]),
            ]:
                prior = read(ref / (file + ".csv"))
                if "context" in prior:
                    prior = prior[prior.context == "pooled"]
                pd.testing.assert_frame_equal(
                    table[table.pT == 50]
                    .set_index(keys)
                    .sort_index()
                    .drop(columns="pT"),
                    prior.set_index(keys).sort_index(),
                    check_dtype=False,
                    atol=1e-9,
                    rtol=0,
                )
        for pt in counts.index:
            group = h3[h3.pT == pt]
            same(holm(group.p), group.holm24)
            for _, x in group.groupby("mode"):
                if len(x) != 12:
                    raise ValueError("Incomplete family")
                same(holm(x.p), x.holm12)
            row = h2[(h2.pT == pt) & (h2["mode"] == "scale")].iloc[0]
            null = draws[
                (draws.pT == pt) & (draws.cohort == cohort) & (draws["mode"] == "scale")
            ]
            if sorted(null.shuffle) != list(range(1, 1001)):
                raise ValueError("Invalid MEG draws")
            better = int((null.mae < row.model - 1e-12).sum())
            tied = int((abs(null.mae - row.model) <= 1e-12).sum())
            same([better, tied], [row.null_better, row.null_tied])
            same(
                np.percentile(null.mae, [2.5, 50, 97.5]),
                [row.null025, row.null50, row.null975],
            )
            if cohort == "available":
                same(
                    [null.mae.min(), null.mae.median(), row.model, better, tied],
                    checks.loc[
                        pt, ["best_shuffle", "median_shuffle", "ai", "better", "tied"]
                    ],
                )
            output.append(
                dict(
                    cohort=cohort,
                    pT=pt,
                    people=row.people,
                    better=better,
                    tied=tied,
                    model_minus_total=row.model - row.total,
                    lo=row.total_lo,
                    hi=row.total_hi,
                    min_adjusted=group[group["mode"] == "duration_HC3"].holm12.min(),
                    min_combined=group.holm24.min(),
                )
            )
    return pd.DataFrame(output)


def ica(root):
    """Cross-check released group summaries and recompute Holm adjustments."""
    from development.scripts.meg_duration import holm

    def load(name):
        return read(root / ("data/sensitivity/ica_" + name + ".csv"))

    coverage = load("counts").set_index("branch")
    qc = load("component_summary").set_index("stat")
    if not coverage.index.is_unique or set(coverage.index) != {
        "SSS50",
        "ICA10",
        "ICA10_paper",
    }:
        raise ValueError("Incorrect MEG branch keys")
    h2, h3, draws, exclusions, conditions = map(
        load, ["H2_comparison", "H3_comparison", "draws", "exclusions", "conditions"]
    )
    if len(draws) != 4000 or len(h2) != 6 or len(h3) != 72 or len(conditions) != 18:
        raise ValueError("Unexpected MEG comparison size")
    rows = []
    for name in ["ICA10", "ICA10_paper"]:
        n = coverage.loc[name]
        trials = conditions[conditions.branch == name]
        reasons = exclusions[exclusions.branch == name]
        same(
            [
                trials.usable.sum(),
                reasons.loc[reasons.reason == "retained", "trials"].sum(),
                reasons.trials.sum(),
            ],
            [n.retained, n.analysed_trials, qc.loc["sum", "all"]],
        )
        same(
            reasons.loc[reasons.original, "trials"].sum(),
            coverage.loc["SSS50", "retained"],
        )
        if (
            len(trials) != 6
            or not trials.people.eq(20).all()
            or n.people_all6 != 20
            or n.cells != 120
            or n.min_trials < 8
        ):
            raise ValueError("Incomplete MEG cohort")
        comparisons = h3[h3.branch == name]
        if (
            len(comparisons) != 24
            or not comparisons.n.eq(20).all()
            or comparisons.duplicated(["total", "metric", "mode"]).any()
        ):
            raise ValueError("Paired trial grid mismatch")
        same(holm(comparisons.p), comparisons.holm24)
        for mode in ["paired", "duration_HC3"]:
            part = comparisons[comparisons["mode"] == mode]
            if len(part) != 12:
                raise ValueError("Incomplete correction family")
            same(holm(part.p), part.holm12)
        for mode in ["frozen", "scale"]:
            subset = h2[(h2.branch == name) & (h2["mode"] == mode)]
            if len(subset) != 1:
                raise ValueError("Invalid prediction key")
            r = subset.iloc[0]
            err = draws[(draws.branch == name) & (draws["mode"] == mode)].sort_values(
                "shuffle"
            )
            same(err.shuffle, np.arange(1, 1001))
            delta = err.mae - r.model
            same(
                [(delta < -1e-12).sum(), (delta.abs() <= 1e-12).sum()],
                [r.null_better, r.null_tied],
            )
            same(
                np.percentile(err.mae, [2.5, 50, 97.5]),
                [r.null025, r.null50, r.null975],
            )
            same(
                [r.model - r.total, r.model - r["mean"], r.model - r.duration],
                [r.vs_total, r.vs_mean, r.vs_duration],
            )
            rows.append(
                dict(
                    branch=name,
                    mode=mode,
                    people=r.people,
                    trials=n.retained,
                    ai_minus_total=r.vs_total,
                    better=r.null_better,
                )
            )
    return pd.DataFrame(rows)


def combined_meg(root):
    """Correct the six full-sample families once, using raw two-sided probabilities."""
    from development.scripts.meg_duration import holm, METRICS
    from itertools import product

    data = root / "data/sensitivity"
    threshold = read(data / "meg_H3_comparison.csv")
    ica_frames = read(data / "ica_H3_comparison.csv")
    keys = ["total", "metric", "mode"]
    original = threshold.loc[threshold.pT.eq(50)].drop(columns="pT")
    repeat = ica_frames.loc[ica_frames.branch.eq("SSS50")].drop(columns="branch")
    pd.testing.assert_frame_equal(
        original.set_index(keys).sort_index(),
        repeat.set_index(keys).sort_index(),
        rtol=0,
        atol=1e-10,
        check_dtype=False,
    )
    joined = pd.concat(
        [
            threshold.rename(columns={"pT": "branch"}).assign(
                branch=threshold.pT.astype(str)
            ),
            ica_frames[ica_frames.branch != "SSS50"],
        ],
        ignore_index=True,
    )
    keys = ["branch"] + keys
    expected = set(
        product(
            ["50", "3", "4", "5", "ICA10", "ICA10_paper"],
            [1.6, 2.4, 3.6],
            METRICS,
            ["paired", "duration_HC3"],
        )
    )
    if joined.duplicated(keys).any() or set(joined.set_index(keys).index) != expected:
        raise ValueError("Missing, duplicate or unexpected MEG comparison")
    joined["holm144"] = holm(joined.p)
    ref = read(data / "meg_holm144.csv")
    pd.testing.assert_frame_equal(
        joined.set_index(keys).sort_index(),
        ref.set_index(keys).sort_index(),
        check_dtype=False,
        atol=1e-10,
        rtol=0,
    )
    # The aggregate checks below do not refit participant-level regressions.
    loo = read(data / "ica_loo.csv").set_index("branch").sort_index()
    full = (
        joined.loc[
            (joined.total == 1.6)
            & (joined.metric == "window_endpoint_distance")
            & (joined["mode"] == "duration_HC3")
            & joined.branch.isin(["ICA10", "ICA10_paper"])
        ]
        .set_index("branch")
        .sort_index()
    )
    if (
        not loo.index.equals(full.index)
        or not loo.total.eq(1.6).all()
        or not loo.refits.eq(full.n).all()
        or not loo.nonpositive_full.eq(full.nonpositive).all()
        or not loo.positive.between(0, loo.refits).all()
        or not loo.ci_positive.between(0, loo.positive).all()
        or not (loo.low_min.gt(0) == loo.ci_positive.eq(loo.refits)).all()
        or not (loo.effect_min <= loo.effect_max).all()
    ):
        raise ValueError("Inconsistent 1.6 s case-deletion summary")
    same(loo.full, full.effect)
    same(
        loo.max_abs_shift,
        np.maximum(abs(loo.effect_min - loo.full), abs(loo.effect_max - loo.full)),
    )
    same(loo.signed_shift.abs(), loo.max_abs_shift)
    return joined.sort_values("p")


def main():
    root = Path.cwd()
    out = root / "outputs/sensitivity"
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in {**network(root), **permutations(root)}.items():
        pd.testing.assert_frame_equal(
            frame, read(root / f"data/sensitivity/{name}.csv"), rtol=0, atol=1e-10
        )
        frame.to_csv(out / (name + ".csv"), index=False)
        if name != "rate_tasks":
            print(frame.to_string(index=False))
    summary = meg(root)
    checks = ica(root)
    combined = combined_meg(root)
    combined.to_csv(out / "meg_holm144.csv", index=False)
    print(
        "Holm across MEG procedures:",
        len(combined),
        "tests,",
        int((combined.holm144 < 0.05).sum()),
        "below 0.05",
    )
    checks.to_csv(out / "ica_checks.csv", index=False)
    print(checks.to_string(index=False))
    summary.to_csv(out / "threshold_checks.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
