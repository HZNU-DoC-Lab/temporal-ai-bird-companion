"""Replay both post hoc ICA variants. Supply private local inputs and an empty output path."""

from __future__ import annotations
import argparse
from pathlib import Path
from collections import defaultdict
import gc
import tempfile
import numpy as np
import pandas as pd
import meg_thresholds as o
from meg_thresholds import DATA, METRICS, analyze, score

BRANCHES = {"ICA10": 2000, "ICA10_paper": 20000}


def filter_runs(files, root):
    original = set()
    dest = None
    for src in files:
        raw, dest = o.read_run(src, dest)
        mag = mne.pick_types(raw.info, meg="mag", exclude="bads")
        for row in o.trials(src.with_name(src.name.replace("_meg.fif", "_events.tsv"))):
            if row["valid"]:
                try:
                    o.epoch(raw, row, mag, True)
                except ValueError:
                    continue
                original.add(row["uid"])
        dst = root / src.name
        assert len(mne.pick_types(raw.info, meg=False, ecg=True)) and len(
            mne.pick_types(raw.info, meg=False, eog=True)
        )
        raw.pick(["meg", "eog", "ecg"])
        raw.notch_filter(freqs=[50, 100, 150], picks="meg", n_jobs=1)
        raw.filter(l_freq=None, h_freq=160.0, picks="meg", n_jobs=1)
        raw.resample(250.0, n_jobs=1)
        raw.save(dst, fmt="double", overwrite=False)
        raw.close()

        name = src.name.replace("_meg.fif", "_events.tsv")
        (root / name).write_bytes(src.with_name(name).read_bytes())
    return sorted(root.glob("*_meg.fif")), original


def scan(cache):
    for path in cache:
        e = path.with_name(path.name.replace("_meg.fif", "_events.tsv"))
        raw = mne.io.read_raw_fif(path, preload=True)
        assert raw.info["sfreq"] == 250
        rows = list(o.trials(e))
        ev = pd.read_csv(e, sep="\t", encoding="utf-8-sig", keep_default_na=False)
        groups = ev.trial_type.eq("trial_start").cumsum()
        rp = ev[ev.trial_type.str.startswith("rp_on/") & (groups > 0)].copy()
        rp["uid"] = [e.name + ":" + str(k) for k in groups.loc[rp.index]]
        rp = rp[~rp.uid.duplicated(keep=False)]
        assert rp.uid.tolist() == [row["uid"] for row in rows]
        assert len(rows) == len(rp) and len(rows) > 0
        for row, x in zip(rows, rp.itertuples()):
            assert int(x.trial_type.split("/")[1][0]) == row["n"]
            row["rp"] = int(x.sample)
        events = np.array(
            [[raw.first_samp + round(row["rp"] / 4), 0, 1] for row in rows], int
        )
        yield raw, events, rows
        raw.close()
        del raw


def epochs(raw, events, fit):
    if fit:
        raw.filter(1.0, None, picks="meg", n_jobs=1)
    return mne.Epochs(
        raw,
        events,
        event_id={"hold": 1},
        tmin=-5.0,
        tmax=10.0,
        preload=True,
        baseline=None,
        picks="meg",
        proj=False,
        reject_by_annotation=True,
        event_repeated="drop",
        reject={"mag": 5e-11} if fit else None,
    )


def concat(data):
    return mne.concatenate_epochs(data, on_mismatch="warn")


def artifacts(raw, ecg, eog):
    mid = raw.times[-1] / 2.0
    cropped = raw.copy().crop(
        tmin=max(0.0, mid - 18.75), tmax=min(raw.times[-1], mid + 18.75)
    )
    c = mne.preprocessing.create_ecg_epochs(
        cropped, baseline=(None, -0.2), tmin=-0.5, tmax=0.5
    )
    del cropped
    e = mne.preprocessing.create_eog_epochs(
        raw,
        ch_name=[
            raw.ch_names[k] for k in mne.pick_types(raw.info, meg=False, eog=True)
        ],
        baseline=(None, -0.2),
    )
    for part, dest in [(c, ecg), (e, eog)]:
        if len(part):
            part.drop_bad(reject={"mag": 5e-11})
            if len(part):
                dest.append(part)


def estimate(cache, out):
    parts = []
    ecg = []
    eog = []
    n = 0
    uids = []
    for raw, events, rows in scan(cache):
        artifacts(raw, ecg, eog)
        ep = epochs(raw, events, True)
        n += len(rows)
        uids.extend(rows[j]["uid"] for j in ep.selection)
        parts.append(ep)

    fitdata = concat(parts)
    del parts, ep, raw
    gc.collect()
    print("ICA_FIT", len(fitdata), n, flush=True)
    model = mne.preprocessing.ICA(
        method="picard",
        random_state=42,
        n_components=0.999,
        max_iter=1500,
        fit_params=dict(fastica_it=5),
    )
    model.fit(fitdata, decim=4)
    del fitdata
    gc.collect()

    co, cs = (
        model.find_bads_ecg(concat(ecg), method="ctps", threshold=0.1, ch_name=None)
        if ecg
        else ([], [])
    )
    eo, es = (
        model.find_bads_eog(concat(eog), threshold=4.0, ch_name=None)
        if eog
        else ([], [])
    )
    model.exclude = sorted(set(int(i) for i in co + eo))
    model.save(out / "solution-ica.fif")
    np.savez(out / "scores.npz", ecg=cs, eog=es)
    qc = dict(
        fit=len(uids),
        all=n,
        ecg_epochs=sum(map(len, ecg)),
        eog_epochs=sum(map(len, eog)),
        ecg=list(map(int, co)),
        eog=list(map(int, eo)),
        removed=model.exclude,
        components=int(model.n_components_),
        iterations=int(model.n_iter_),
    )

    return qc, set(uids)


def extract(cache, solution, fitted, grad_limit):
    model = mne.preprocessing.read_ica(solution / "solution-ica.fif")
    bag = defaultdict(list)
    audit = []
    channels = None
    sub = cache[0].name.split("_")[0]
    for raw, events, rows in scan(cache):
        mag = mne.pick_types(raw.info, meg="mag", exclude="bads")
        grad = mne.pick_types(raw.info, meg="grad", exclude="bads")
        names = [raw.ch_names[k] for k in mag]
        assert (
            len(names) >= 16
            and len(grad) > 0
            and (channels is None or names == channels)
        )
        channels = names
        model.apply(raw)
        for row in rows:
            row.update(
                used=False,
                fit=row["uid"] in fitted,
                subject=sub,
                reason="behaviour",
                covered=False,
            )
            audit.append(row)
            if not row["valid"]:
                continue
            left = round(row["rp"] / 4) - 1250
            right = left + 3751
            if left < 0 or right > raw.n_times:
                row["reason"] = "incomplete_epoch"
                continue
            x = raw.get_data(start=left, stop=right, reject_by_annotation="NaN")
            if not np.isfinite(x).all():
                row["reason"] = "annotation"
                continue
            ptp = np.ptp(x, axis=1)
            a = round(row["start"] / 4)
            b = round(row["end"] / 4)
            row.update(
                mag_pT=float(ptp[mag].max() * 1e12),
                grad_fTcm=float(ptp[grad].max() * 1e13),
                covered=a >= left and b <= right,
            )
            if row["mag_pT"] > 10 or row["grad_fTcm"] > grad_limit:
                row["reason"] = "threshold"
                continue
            if not row["covered"]:
                row["reason"] = "response_outside_epoch"
                continue
            try:
                values = o.epoch(raw, dict(row, start=a, end=b), names, True)
            except ValueError as ex:
                row["reason"] = str(ex)
                continue
            row.update(used=True, reason="retained")
            bag[row["n"], row["total"]].append(
                (row["uid"], values, (row["end"] - row["start"]) / 1000.0)
            )

    ev = pd.DataFrame(audit)
    panel = []
    for n in [1, 3]:
        for t in [1.6, 2.4, 3.6]:
            records = bag[n, t]
            k = len(records)
            rec = dict(
                subject=sub,
                context="reproduction",
                n=n,
                total=t,
                usable=k,
                trials=k,
                seconds=np.nan,
                presses=n + 1,
            )
            if k >= 8:
                ids, values, times = zip(*records)
                vals = np.stack(values)
                rec["seconds"] = np.mean(times)
                metrics = o.matched_geometry(vals[::2], vals[1::2], ids[::2], ids[1::2])
                rec.update(pd.DataFrame(metrics).mean().to_dict())
            panel.append(rec)
    return pd.DataFrame(panel), ev


def check(data, name, keys, out):
    ref = pd.read_csv(DATA / f"ica_{name}.csv", float_precision="round_trip")
    ref = ref[ref.branch.isin(BRANCHES)]
    if data.duplicated(keys).any():
        raise ValueError("Duplicate " + name)
    pd.testing.assert_frame_equal(
        data[ref.columns].set_index(keys).sort_index(),
        ref.set_index(keys).sort_index(),
        check_dtype=False,
        rtol=0,
        atol=1e-9,
    )
    data.to_csv(out / f"ica_{name}.csv", index=False)


def deletion_summary(differences, branch):
    """Refit the 1.6 s endpoint regression after omitting each paired observation."""
    from meg_duration import estimate

    pairs = differences[differences.total == 1.6].sort_values("subject")
    if len(pairs) != 20 or pairs.subject.nunique() != len(pairs):
        raise ValueError("Expected 20 unique pairs at 1.6 s")
    x = pairs.seconds.to_numpy()
    y = pairs.window_endpoint_distance.to_numpy()
    full = estimate(y, x)["effect"]
    fits = pd.DataFrame(
        [estimate(np.delete(y, j), np.delete(x, j)) for j in range(len(pairs))]
    )
    changes = fits.effect - full
    j = changes.abs().idxmax()
    return dict(
        branch=branch,
        total=1.6,
        full=full,
        refits=len(fits),
        positive=int((fits.effect > 0).sum()),
        ci_positive=int((fits.low > 0).sum()),
        effect_min=fits.effect.min(),
        effect_max=fits.effect.max(),
        low_min=fits.low.min(),
        high_max=fits.high.max(),
        nominal_p_min=fits.p.min(),
        nominal_p_max=fits.p.max(),
        max_abs_shift=abs(changes[j]),
        signed_shift=changes[j],
        nonpositive_full=int((x <= 0).sum()),
        nonpositive_left=int((np.delete(x, j) <= 0).sum()),
    )


def evaluate(panels, out):
    forecasts = pd.read_csv(DATA / "meg_forecasts.csv", float_precision="round_trip")
    tables = defaultdict(list)
    cohort = None
    for branch in BRANCHES:
        v = panels[branch]
        if (
            len(v) != 120
            or v.subject.nunique() != 20
            or v.duplicated(["subject", "n", "total"]).any()
            or not v.context.eq("reproduction").all()
        ):
            raise ValueError("Expected one row per participant and condition")
        if cohort is not None and set(v.subject) != cohort:
            raise ValueError("Cohort mismatch")
        cohort = set(v.subject)
        if not (
            np.isfinite(v[METRICS + ["seconds"]]).all().all()
            and (v.seconds > 0).all()
            and v.trials.eq(v.usable).all()
            and (v.usable >= 8).all()
            and v.presses.eq(v.n + 1).all()
        ):
            raise ValueError("Ineligible cell")
        cells = (
            v.groupby(["n", "total"], as_index=False)
            .agg(usable=("usable", "sum"), people=("subject", "size"))
            .rename(columns={"total": "seconds"})
        )
        tables["conditions"].append(cells.assign(branch=branch))
        scores, draws = score(v, forecasts)
        differences, stats = analyze(v)
        tables["loo"].append(pd.DataFrame([deletion_summary(differences, branch)]))
        for name, table in [
            ("H2_comparison", scores),
            ("H3_comparison", stats),
            ("draws", draws),
        ]:
            tables[name].append(table.assign(branch=branch))
    for name, keys in [
        ("conditions", ["n", "seconds"]),
        ("H2_comparison", ["mode"]),
        ("H3_comparison", ["mode", "metric", "total"]),
        ("draws", ["mode", "shuffle"]),
        ("loo", ["total"]),
    ]:
        frame = pd.concat(tables[name], ignore_index=True)
        check(frame, name, ["branch"] + keys, out)
        print(name, len(frame))


def reproduce(paths, out):
    import mne as library

    global mne
    mne = library
    mne.set_log_level("ERROR")
    persons = defaultdict(list)
    for line in paths.read_text(encoding="utf-8-sig").splitlines():
        f = Path(line.strip())
        if not (
            "_task-tiwm_" in f.name and f.name.endswith("_meg.fif") and f.is_file()
        ):
            raise ValueError("Expected TIWM FIF")
        persons[f.name.split("_")[0]].append(f)
    if len(persons) != 20:
        raise ValueError("Expected the original 20 participants")
    frames = defaultdict(list)
    qc_rows = []
    exclusions = []
    for sub, files in sorted(persons.items()):
        files = sorted(files)
        if len(files) != 8 or any(
            f"run-{i:02}_" not in path.name for i, path in enumerate(files, 1)
        ):
            raise ValueError("Expected runs 01 to 08")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            root = Path(tmp)
            cache, original = filter_runs(files, root)
            qc, ids = estimate(cache, root)
            qc_rows.append(
                {k: len(v) if isinstance(v, list) else v for k, v in qc.items()}
            )
            for name, grad in BRANCHES.items():
                panel, events = extract(cache, root, ids, grad)
                events["original"] = events.uid.isin(original)
                exclusions.append(
                    events.groupby(["reason", "original"])
                    .size()
                    .rename("trials")
                    .reset_index()
                    .assign(branch=name)
                )
                frames[name].append(panel)
    counts = (
        pd.concat(exclusions)
        .groupby(["branch", "reason", "original"], as_index=False)
        .trials.sum()
    )
    check(counts, "exclusions", ["branch", "reason", "original"], out)
    qc_frame = (
        pd.DataFrame(qc_rows)
        .agg(["min", "median", "max", "sum"])
        .rename_axis("stat")
        .reset_index()
    )
    ref = pd.read_csv(DATA / "ica_component_summary.csv")
    pd.testing.assert_frame_equal(qc_frame[ref.columns], ref, check_dtype=False)
    qc_frame.to_csv(out / "ica_component_summary.csv", index=False)
    return {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--runs", type=Path)
    g.add_argument("--panels", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.panels:
        panels = {
            b: pd.read_csv(args.panels / b / "geometry.tsv", sep="\t") for b in BRANCHES
        }
    else:
        panels = reproduce(args.runs, args.out)
    evaluate(panels, args.out)


if __name__ == "__main__":
    main()
