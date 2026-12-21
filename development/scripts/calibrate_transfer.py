"""Exploratory calibration of frozen public forecasts. No model selection.

Run from the public input directory with the original local runtime on PYTHONPATH.
Usage: python calibrate_transfer.py eeg|meg COMMIT [--after-pid PID]
"""
import argparse
import json
import os
from pathlib import Path
import select
import time

import numpy as np
import pandas as pd

SEED = 20261220
LABELS = ["mean", "total", "duration", "model"]


def calibrate(x, y, contexts, people, hold):
    """Weighted least squares with group intercepts and nonnegative metric slopes.

    x: scenarios x observations x metrics. Only other people supply outcomes.
    All scenarios including shuffles get identical calibration opportunities.
    """
    train = people != hold
    test = ~train
    counts = pd.Series(people).value_counts()
    weights = np.array([1 / counts[i] for i in people])
    xc = np.empty_like(x)
    yc = np.empty_like(y)
    intercept = np.empty_like(y)
    for key in np.unique(contexts):
        mask = contexts == key
        use = mask & train
        if not use.any():
            raise ValueError("No training support for context")
        xc[:, mask] = x[:, mask] - np.average(x[:, use], 1, weights=weights[use])[:, None]
        intercept[mask] = np.average(y[use], 0, weights=weights[use])
        yc[mask] = y[mask] - intercept[mask]
    centered = xc[:, train]
    weighted = centered * weights[train, None]
    denom = (weighted * centered).sum(1)
    numer = (weighted * yc[train]).sum(1)
    gain = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1e-14)
    gain = np.maximum(gain, 0)
    return intercept[test] + gain[:, None] * xc[:, test], gain


def summarize(loss, people, contexts, mode):
    for group in ["pooled", *sorted(set(contexts))]:
        keep = contexts == group if group != "pooled" else np.ones(len(people), bool)
        ids = np.unique(people[keep])
        err = np.stack([loss[:, keep & (people == i)].mean((1, 2)) for i in ids])
        scores = err.mean(0)
        null = scores[len(LABELS):]
        row = dict(mode=mode, context=group, people=len(ids), cells=int(keep.sum()),
                   **dict(zip(LABELS, scores)))
        row["null025"], row["null50"], row["null975"] = np.percentile(null, [2.5, 50, 97.5])
        delta = null - row["model"]
        row["null_better"] = int(sum(delta < -1e-12))
        row["null_tied"] = int(sum(abs(delta) <= 1e-12))
        draw = np.random.default_rng(SEED).integers(len(ids), size=(2000, len(ids)))
        for j, name in enumerate(LABELS[:3]):
            diff = err[:, 3] - err[:, j]
            row["vs_" + name] = diff.mean()
            if len(ids) > 1:
                row[name + "_lo"], row[name + "_hi"] = np.percentile(
                    diff[draw].mean(1), [2.5, 97.5])
        yield row


def score(kind, parent, out):
    cells = pd.read_csv("cells.tsv", sep="\t")
    cells["index"] = cells.index
    frozen = np.load("forecast.npz")
    metrics = list(frozen["metrics"])
    scale = frozen["scale"]
    if len(metrics) != 4 or not np.all(scale > 0):
        raise ValueError("Invalid metric scale")
    raw = pd.read_csv(parent / "geometry.tsv", sep="\t")
    valid = raw.dropna(subset=metrics)
    key = ["n", "total"]
    lookup = cells[cells.source == kind].rename(columns={"recurrence_depth": "n"})
    data = valid.merge(lookup, on=key, validate="many_to_one")
    if len(data) != len(valid) or data.duplicated(["subject", "context", *key]).any():
        raise ValueError("Unmatched or duplicate observation")
    ix = data["index"].to_numpy(int)
    people = data.subject.to_numpy()
    contexts = data.context.to_numpy()
    y = data[metrics].to_numpy(float)
    x = np.stack([np.broadcast_to(frozen["mean"], y.shape),
                  *[frozen[k][ix] for k in LABELS[1:]], *frozen["null"][:, ix]])
    if len(x) != len(LABELS) + 1000 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid prediction panel")
    if kind == "eeg" and (len(lookup) != 2 or set(contexts) != {"rhythm", "random", "repeat"}):
        raise ValueError("Unexpected cue support")
    if kind == "meg":
        for _, group in lookup.groupby("total"):
            if set(group.n) != {1, 3} or np.allclose(*frozen["model"][group["index"]]):
                raise ValueError("Missing count contrast")
    rows = []
    arrays = {}
    source = pd.read_csv(parent / "H2.tsv", sep="\t")
    for mode in ["frozen", "scale"] + (["scale_cue"] if kind == "eeg" else []):
        pred = x.copy()
        groups = contexts if mode == "scale_cue" else np.zeros(len(y))
        if mode != "frozen":
            gains = []
            for person in np.unique(people):
                pred[:, people == person], gain = calibrate(x, y, groups, people, person)
                gains.append(gain)
            arrays[mode + "_gain"] = np.stack(gains)
        loss = abs(pred - y) / scale
        arrays[mode] = pred
        for row in summarize(loss, people, contexts, mode):
            if mode == "frozen" and row["context"] != "pooled":
                ref = source[(source.context == row["context"]) & (source.metric == "common4")]
                cols = LABELS + ["null025", "null50", "null975"]
                np.testing.assert_allclose([row[c] for c in cols], ref[cols].to_numpy().reshape(-1),
                                           rtol=0, atol=1e-10)
            rows.append(row)
    data.to_csv(out / "observations.tsv", sep="\t", index=False)
    np.savez_compressed(out / "folds.npz", metrics=metrics, metric_scale=scale,
                        subjects=np.unique(people), labels=LABELS, **arrays)
    pd.DataFrame(rows).to_csv(out / "scores.tsv", sep="\t", index=False)
    return dict(people=len(set(people)), used=len(data), available=len(raw), rows=len(rows))


def run(kind, commit):
    from transfer_analysis import Task, atomic, digest, file_digest, read, resources
    pool = read(Path("../../..").resolve() / "operations/resource-pool-policy-20261203-r01/host-pool.json")
    queue = Path(pool["shared_queue_root"])
    base = Path("../../..").resolve() / "outputs/temporal-ai-bird/standard-runs"
    site = dict(shared_queue_root=str(queue), outputs_root=str(base),
                resource_limits=dict(cpu=pool["cpu_pool_ceiling"], gpu=0,
                                     memory_bytes=pool["memory_pool_bytes"],
                                     native_state_path=str(queue / "state.json")))
    binding = read(Path(kind + "-neural-result.json"))
    root = Path(binding["root"])
    state = read(root / "state.json")
    parent = Path(binding["receipt"]).parent
    if (state["status"] != "completed" or state["task_id"] != binding["task"]
            or state["attempt_id"] != binding["attempt"]
            or parent != root / "results" / binding["attempt"]):
        raise ValueError("Unverified parent")
    for name in ["geometry.tsv", "H2.tsv", "receipt.json"]:
        artifact = parent / name
        if not any(root / r["path"] == artifact and r["sha256"] == file_digest(artifact)
                   for r in state["artifacts"]):
            raise ValueError(name)
    for name in ["forecast.npz", "cells.tsv", "summary.json"]:
        if file_digest(Path(name)) != binding["inputs"][name]:
            raise ValueError(name)
    code = file_digest(Path(__file__))
    params = dict(commit=commit, parent=binding["task"], attempt=binding["attempt"],
                  kind=kind, seed=SEED, role="exploratory participant-held-out calibration")
    inputs = digest([binding["inputs"], state["artifacts"]])
    rid = "birds-calibration-" + kind + "-" + digest([code, params, inputs])[:12]
    task = Task(base / rid / "authority", dict(project="temporal-ai-bird",
                study_id="human-public-extension", run_id=rid, config_id=digest(params),
                source_id=code, input_id=inputs, workflow_id=code, stage="Stage14", parameters=params))
    task.register()
    print(rid, task.id, flush=True)
    job = dict(cpu=1, gpu=0, memory_bytes=6 * 1024**3)
    with task.claim(admission=lambda: resources(site, job, task)):
        if not task.reused:
            out = task.root / "results" / task.attempt
            out.mkdir(parents=True)
            result = score(kind, parent, out)
            atomic(out / "receipt.json", dict(params=params, result=result, code=code, inputs=inputs))
            task.complete([str(p.relative_to(task.root)) for p in out.iterdir()])
    if not task.verify():
        raise ValueError("Output verification failed")
    out = task.root / "results" / read(task.root / "state.json")["attempt_id"]
    print(out, flush=True)
    print((out / "scores.tsv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["meg", "eeg"])
    parser.add_argument("commit")
    parser.add_argument("--after-pid", type=int)
    args = parser.parse_args()
    if args.after_pid and not Path(args.kind + "-neural-result.json").exists():
        fd = os.pidfd_open(args.after_pid)
        command = Path(f"/proc/{args.after_pid}/cmdline").read_bytes().split(b"\0")
        if command[1:3] != [b"chain.py", args.kind.encode()] and command[2:4] != [b"chain.py", args.kind.encode()]:
            raise ValueError("Unexpected upstream")
        print("Waiting for parent", args.after_pid, flush=True)
        select.select([fd], [], [])
        os.close(fd)
    if json.loads(Path(args.kind + "-chain.json").read_text())["status"] != "scored":
        raise ValueError("Parent has no complete neural score")
    for delay in (0, 60, 300, 900):
        time.sleep(delay)
        try:
            run(args.kind, args.commit)
            break
        except BlockingIOError:
            if delay == 900:
                raise
