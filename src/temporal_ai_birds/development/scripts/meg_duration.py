"""Exploratory within-person timing sensitivity for the public MEG summary.

Run with the original public runtime: python meg_duration.py SUMMARY_DIR COMMIT.
All usable task epochs contribute to condition mean first-to-last response time.
The intercept compares tasks at zero duration difference. No causal interpretation.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

METRICS = ["window_endpoint_distance", "rotationality", "participation_ratio", "sequentiality"]


def holm(p):
    p = np.asarray(p, float)
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Invalid family")
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(adjusted, 1)[np.argsort(order)]


def estimate(y, x=None):
    n = len(y)
    if x is None:
        effect = np.mean(y)
        se = np.std(y, ddof=1) / np.sqrt(n)
        df = n - 1
    else:
        design = np.column_stack([np.ones(n), x])
        if np.linalg.matrix_rank(design) != 2:
            raise ValueError("No duration variation")
        inv = np.linalg.pinv(design)
        beta = inv @ y
        residual = y - design @ beta
        leverage = np.diag(design @ inv)
        if max(leverage) >= 1 - 1e-10:
            raise ValueError("HC3 undefined")
        se = np.linalg.norm(inv[0] * residual / (1 - leverage))
        effect = beta[0]
        df = n - 2
    width = t.ppf(.975, df) * se
    return dict(effect=effect, low=effect-width, high=effect+width,
                p=2*t.sf(abs(effect/se), df))


def analyze(panel):
    keys = ["subject", "total"]
    if panel.duplicated(keys + ["n"]).any() or set(panel.n) != {1, 3}:
        raise ValueError("Invalid cells")
    cols = METRICS + ["seconds", "presses"]
    one, three = [panel[panel.n == k].set_index(keys)[cols] for k in (1, 3)]
    diff = (three - one).reset_index()
    if diff.isna().any().any() or not diff.presses.eq(2).all():
        raise ValueError("Pairing or response count mismatch")
    rows = []
    for total, frame in diff.groupby("total"):
        x = frame.seconds.to_numpy()
        for metric in METRICS:
            y = frame[metric].to_numpy()
            for mode, covariate in [("paired", None), ("duration_HC3", x)]:
                rows.append(dict(total=total, metric=metric, mode=mode, n=len(y),
                                 dt=x.mean(), dt_min=x.min(), dt_max=x.max(),
                                 nonpositive=sum(x <= 0), **estimate(y, covariate)))
    table = pd.DataFrame(rows)
    table["holm12"] = table.groupby("mode").p.transform(holm)
    table["holm24"] = holm(table.p)
    return diff, table


def verified(folder, name):
    from research_runtime import read, file_digest
    state = read(folder.parent.parent / "state.json")
    file = folder / name
    if state["status"] != "completed" or state["attempt_id"] != folder.name:
        raise ValueError("Parent attempt mismatch")
    sha = file_digest(file)
    if not any(r["path"] == "results/" + folder.name + "/" + name and r["sha256"] == sha
               for r in state["artifacts"]):
        raise ValueError(name)
    return file


def compute(parent, out):
    import json
    sources = json.loads(verified(parent, "sources.json").read_text())["inputs"]["sources"]
    data = pd.read_csv(verified(parent, "geometry.tsv"), sep="\t")
    reference = pd.read_csv(verified(parent, "H3.tsv"), sep="\t")
    pieces = []
    for root in sources:
        events = pd.read_csv(verified(Path(root), "events.tsv"), sep="\t")
        events = events[events.used].copy()
        if not events.valid.all() or not (events.end > events.start).all():
            raise ValueError("Invalid response markers")
        events["subject"] = events.uid.str.split("_").str[0]
        events["seconds"] = (events.end - events.start) / 1000
        pieces.append(events)
    events = pd.concat(pieces)
    if events.uid.duplicated().any():
        raise ValueError("Duplicate trial")
    keys = ["subject", "total", "n"]
    times = events.groupby(keys, as_index=False).agg(seconds=("seconds", "mean"), trials=("uid", "size"))
    panel = data.merge(times, on=keys, how="outer", validate="one_to_one")
    if not panel.usable.eq(panel.trials).all() or len(panel) != 120 or panel.subject.nunique() != 20:
        raise ValueError("Incomplete parent")
    # Parent trial parser requires exactly the ordered response markers 1 through n+1.
    panel["presses"] = panel.n + 1
    diff, scores = analyze(panel)
    check = scores[scores["mode"] == "paired"].merge(
        reference, left_on=["total", "metric"], right_on=["seconds", "metric"], validate="one_to_one")
    if len(check) != 12:
        raise ValueError("Missing comparison")
    np.testing.assert_allclose(check.effect, check["diff"], atol=1e-12, rtol=0)
    for name, frame in [("panel", panel), ("differences", diff), ("sensitivity", scores)]:
        frame.to_csv(out / (name + ".tsv"), sep="\t", index=False)


if __name__ == "__main__":
    from research_runtime import Task, digest, file_digest, read, atomic
    from transfer_analysis import resources
    parent = Path(sys.argv[1]).resolve()
    research = Path("../../..").resolve()
    pool = read(research / "operations/resource-pool-policy-20261203-r01/host-pool.json")
    queue = Path(pool["shared_queue_root"])
    base = research / "outputs/temporal-ai-bird/standard-runs"
    site = dict(shared_queue_root=str(queue), outputs_root=str(base),
                resource_limits=dict(cpu=pool["cpu_pool_ceiling"], gpu=0,
                    memory_bytes=pool["memory_pool_bytes"], native_state_path=str(queue / "state.json")))
    config = dict(revision=sys.argv[2], parent=str(parent), role="exploratory paired sensitivity")
    code = file_digest(Path(__file__))
    inputs = file_digest(parent.parent.parent / "state.json")
    rid = "birds-duration-" + digest([config, code, inputs])[:12]
    task = Task(base / rid / "authority", dict(project="temporal-ai-bird",
                study_id="human-public-extension", run_id=rid, config_id=digest(config),
                source_id=code, input_id=inputs, workflow_id=code, stage="Stage15", parameters=config))
    task.register()
    job = dict(cpu=1, gpu=0, memory_bytes=2 * 1024**3)
    print(rid, task.id, flush=True)
    with task.claim(admission=lambda: resources(site, job, task)):
        if not task.reused:
            out = task.root / "results" / task.attempt
            out.mkdir(parents=True)
            compute(parent, out)
            atomic(out / "receipt.json", dict(config=config, code=code, inputs=inputs))
            task.complete([str(p.relative_to(task.root)) for p in out.iterdir()])
    if not task.verify():
        raise ValueError("Output verification failed")
    out = task.root / "results" / read(task.root / "state.json")["attempt_id"]
    print(out)
    print((out / "sensitivity.tsv").read_text())
