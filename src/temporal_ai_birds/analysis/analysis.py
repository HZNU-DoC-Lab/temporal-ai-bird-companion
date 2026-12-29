"""Reproduce model comparisons and check available biological effect estimates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.ability import calculate
from research.main_grid import reconstruct, compare

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"


def table(name):
    return pd.read_csv(DATA / (name + ".tsv"), sep="\t")


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10, equal_nan=True)


def main_grid():
    models = table("model-inputs")
    train = table("training-quality-all-models")
    assert models.model.is_unique and train.model.is_unique
    assert set(models.model) == set(train.model)
    kept = models[models.six_index_eligible]
    assert (kept.groupby(["architecture", "demand_cell_id"]).seed_index.nunique() == 5).all()
    assert models.groupby("condition_group").outer_fold.nunique().max() == 1
    ref = table("primary")
    errors, penalties, eligible = reconstruct(models)
    if eligible != len(kept):
        raise ValueError("Primary grid eligibility mismatch")
    delta = compare(errors, table("metric-errors"))
    errors.to_csv(OUT / "metric-errors.tsv", sep="\t", index=False)
    penalties.to_csv(OUT / "grid-penalties.csv", index=False)
    delta.rename("max_abs_error_difference").to_csv(OUT / "grid-comparison.csv")
    rows = []
    for r in ref.itertuples():
        sub = errors[errors.architecture == r.architecture]
        if r.scope == "fold":
            sub = sub[sub.outer_fold == int(r.value)]
        if r.scope == "metric":
            sub = sub[sub.metric == r.metric]
        # Templates that reduce to the same task share a single group weight.
        m = sub.groupby(["condition_group", "predictor"]).mae.mean().unstack()
        vals = m.mean()
        close(vals[["D","D_A","D_N","D_NA"]], [r.D,r.D_A,r.D_N,r.D_NA])
        gain = 100 * (1 - vals.D_NA / vals.D)
        close(gain, r.reduction_percent)
        rows.append([r.architecture,r.scope,r.value,len(m),vals.D,vals.D_NA,gain])
    pd.DataFrame(rows, columns=["arch","scope","value","groups","duration","demand","gain_pct"]).to_csv(
        OUT/"main.csv",index=False,lineterminator="\n",float_format="%.8f")
    return len(kept), int((kept.detection_failures == 160).sum())


def matched():
    q = table("paired_behavior")
    assert not q.duplicated(["cell","arch","seed"]).any()
    assert q.groupby("condition_group").outer_fold.nunique().max() == 1
    assert (q.trials == 160).all()
    assert (q.mean_abs_s.isna() == (q.detected == 0)).all()
    close(q.detected / q.expected, q.event_fraction)
    close(q.error_mass, (q.mean_abs_normalized * q.event_fraction).where(q.detected > 0, 0))
    v = calculate(q, DATA)
    for name, df in v.items():
        if name == "paired_behavior":
            continue
        pd.testing.assert_frame_equal(df, table(name), check_dtype=False, rtol=1e-8, atol=1e-10)
        df.to_csv(OUT/(name+".csv"),index=False,lineterminator="\n",float_format="%.9g")
    d = v["predictions"]
    cell = d.groupby(["panel","arch","model_spec","cell","fold"])[["base","demand","delta"]].mean()
    cell.to_csv(OUT/"cell-errors.csv",lineterminator="\n",float_format="%.9g")
    return len(q), len(d)


def controls():
    ref = table("controls")
    close(ref.reduction_percent, 100*(1-ref.D_NA_MAE/ref.D_MAE))
    controls = table("primary-controls-all-models")
    count = controls.groupby(["family","architecture"]).size()
    assert count.equals(ref.set_index(["family","architecture"]).actual_unique_models.sort_index())
    mech = table("all-benchmark-scores")
    assert not mech.duplicated(["demand_cell_id","family"]).any()
    assert mech.groupby("demand_cell_id").family.nunique().eq(3).all()
    assert mech.groupby("demand_cell_id").lowest_fixed_score.sum().eq(1).all()
    mech.groupby("family").lowest_fixed_score.sum().to_csv(OUT/"mechanisms.csv",lineterminator="\n")
    return int((controls.family!="primary").sum()), mech.demand_cell_id.nunique()


def biology():
    h = table("H2-decomposition")
    out = []
    for dataset, g in h.groupby("dataset"):
        overall = g[g.metric == "all6"].iloc[0]
        metrics = g[g.metric != "all6"]
        assert metrics.metric.nunique() == 6
        for col in ["mean","duration","gp"]:
            close(metrics[col].mean(),overall[col])
        if dataset == "DMFC":
            sh = table("shuffle-losses")
            assert sh.shuffle_id.nunique() == len(sh) == 1000
            v = sh.standardized_six_index_mae
            close(v.quantile([.025,.5,.975]),overall[["null_low","null_median","null_high"]].astype(float))
            assert (v <= overall.gp).sum() == overall.shuffle_no_worse
        out.append([dataset, overall.gp, overall["mean"], overall.duration,
                    100*(overall.gp/overall["mean"]-1), overall.shuffle_no_worse])
    pd.DataFrame(out,columns=["source","gp","mean","duration","excess_pct","shuffle_no_worse"]).to_csv(
        OUT/"biological.csv",index=False,lineterminator="\n",float_format="%.8f")
    s = table("H3-tempo")
    v = s["continue"] - s.sync
    close(v,s.CC_minus_SC)
    close((v.sum()-v)/(len(v)-1), s.change_without_target)
    m = table("H4-intervention-main-table").set_index("intervention").sort_index()
    c = table("cohorts").set_index("intervention").sort_index()
    assert m.index.equals(c.index)
    close(m.independent_animals,c.animals)
    close(m.behavior_delay_seconds,c.behavior_s)
    close(m.neural_progress_seconds,c.progress_s)
    return round(float(v.mean()),6)


def perturbations():
    m = table("models")
    pert = table("rate-tau")
    assert not m.duplicated(["model","tau"]).any()
    assert not pert.duplicated(["model","multiplier"]).any()
    ref = table("tau-effects")
    rows = []
    for k, g in pert.groupby("multiplier"):
        base = m[(m.tau==1)&(m.arch=="rate_rnn")].set_index("model").sort_index()
        trial = m[m.tau==k].set_index("model").sort_index()
        assert trial.index.equals(base.index) and set(g.model)==set(base.index)
        shift = (trial.event_fraction-base.event_fraction).groupby(base.cell).mean()
        close(shift.mean(),ref.loc[(ref.metric=="event_fraction")&(ref.multiplier==k),"mean_change"].item())
        cells = g.groupby("demand_cell_id")[["change_sequentiality","change_rotationality"]].mean()
        rows.append([k,len(g),shift.mean(),*cells.mean()])
    pd.DataFrame(rows,columns=["multiplier","models","hit_change","seq_change","rot_change"]).to_csv(
        OUT/"perturbations.csv",index=False,lineterminator="\n",float_format="%.8f")
    return len(pert)


def run():
    if not __debug__:
        raise RuntimeError("Assertions required. Run without -O.")
    OUT.mkdir(exist_ok=True)
    n, zeros = main_grid()
    reps, predictions = matched()
    ctrl, cells = controls()
    result = dict(main_models=n,zero_detection=zeros,representative_models=reps,
                  heldout_metric_errors=predictions,controls=ctrl,mechanism_cells=cells,
                  sct_change_ms=biology(),perturbations=perturbations())
    (OUT/"checks.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8",newline="\n")
    print(result)


if __name__ == "__main__":
    run()
