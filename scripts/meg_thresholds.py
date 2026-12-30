"""Recompute MEG threshold contrasts locally. No participant-level data are distributed."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "src/temporal_ai_birds/development"
sys.path[:0] = [str(DEV / "src"), str(DEV / "scripts")]
from timing_geometry.cross_system import METRICS, matched_geometry
from calibrate_transfer import calibrate, summarize, LABELS
from meg_duration import analyze

LEVELS = [50, 3, 4, 5]
DATA = ROOT / "data/sensitivity"


def score(panel, forecast):
    """Evaluate the same forecast for each person and hold out one person for calibration."""
    cols = ["n", "total"]
    xkeys = forecast[cols].drop_duplicates().reset_index(drop=True)
    cells = panel.merge(xkeys.reset_index(), on=cols, validate="many_to_one")
    if len(cells) != len(panel) or cells.duplicated(["subject", *cols]).any():
        raise ValueError("Invalid MEG panel")
    scenarios = ["scale"] + LABELS + ["shuffle_" + str(i + 1) for i in range(1000)]
    grid = forecast.set_index(["scenario", *cols])[METRICS]
    index = [
        (s, n, t)
        for s in scenarios
        for n, t in xkeys.itertuples(index=False, name=None)
    ]
    if len(grid) != len(index) or len(xkeys) != 6 or not grid.index.is_unique:
        raise ValueError("Invalid forecast grid")
    matrix = grid.loc[index].to_numpy().reshape(len(scenarios), 6, len(METRICS))
    if (
        not np.isfinite(matrix).all()
        or (matrix[0] <= 0).any()
        or not (matrix[0] == matrix[0, 0]).all()
    ):
        raise ValueError("Invalid predictions or scales")
    x = matrix[1:, cells["index"].to_numpy(int)]
    people = cells.subject.to_numpy()
    y = cells[METRICS].to_numpy()
    groups = np.zeros(len(y))
    predicted = x.copy()
    for person in np.unique(people):
        predicted[:, people == person], _ = calibrate(x, y, groups, people, person)
    rows = []
    draws = []
    for mode, pred in [("frozen", x), ("scale", predicted)]:
        loss = abs(pred - y) / matrix[0, 0]
        rows.append(next(summarize(loss, people, cells.context.to_numpy(), mode)))
        null = np.stack(
            [loss[4:, people == i].mean((1, 2)) for i in np.unique(people)]
        ).mean(0)
        draws.append(
            pd.DataFrame(dict(mode=mode, shuffle=np.arange(1, len(null) + 1), mae=null))
        )
    return pd.DataFrame(rows), pd.concat(draws, ignore_index=True)


def evaluate(panels, out):
    forecast = pd.read_csv(DATA / "meg_forecasts.csv", float_precision="round_trip")
    good = {k: v.dropna(subset=METRICS) for k, v in panels.items()}
    complete = set.intersection(
        *(
            set(v.groupby("subject").filter(lambda g: len(g) == 6).subject)
            for v in good.values()
        )
    )
    frames = defaultdict(list)
    for pt in LEVELS:
        for cohort in ["available", "complete"]:
            panel = good[pt]
            if cohort == "complete":
                panel = panel[panel.subject.isin(complete)]
            pairs = panel.groupby(["subject", "total"]).filter(lambda g: len(g) == 2)
            _, stats = analyze(pairs)
            results, null = score(panel, forecast)
            frames["meg_draws"].append(null.assign(pT=pt, cohort=cohort))
            if cohort == "available":
                frames["meg_H2_comparison"].append(results.assign(pT=pt))
                frames["meg_H3_comparison"].append(stats.assign(pT=pt))
            else:
                frames["meg_complete_H3"].append(stats.assign(pT=pt))
                frames["meg_complete_people"].append(
                    results[results["mode"] == "scale"].assign(
                        pT=pt,
                        trials=panel.trials.sum(),
                        paired=stats[stats["mode"] == "paired"].holm12.min(),
                        adjusted=stats[stats["mode"] == "duration_HC3"].holm12.min(),
                        combined=stats.holm24.min(),
                    )
                )
    for key, values in frames.items():
        table = pd.concat(values, ignore_index=True)
        if (DATA / (key + ".csv")).exists():
            ref = pd.read_csv(DATA / (key + ".csv"))
            pd.testing.assert_frame_equal(
                table[ref.columns], ref, check_dtype=False, rtol=0, atol=1e-9
            )
        table.to_csv(out / (key + ".csv"), index=False)
        print(key, len(table))


# Event parsing, SSS and filtering follow the acquisition analysis.


def read_run(path, destination):
    import mne

    stem = path.name.split("_")[0]
    table = path.with_name(path.name.replace("_meg.fif", "_channels.tsv"))
    channels = pd.read_csv(table, sep="\t", encoding="utf-8-sig")
    calibration = path.with_name(stem + "_acq-calibration_meg.dat")
    cross = path.with_name(stem + "_acq-crosstalk_meg.fif")
    with mne.io.read_raw_fif(path, allow_maxshield=True, preload=False) as raw:
        if raw.info["sfreq"] != 1000:
            raise ValueError("Unexpected event clock")
        lookup = {name.replace(" ", ""): name for name in raw.ch_names}
        bad = {
            lookup[name.replace(" ", "")]
            for name in channels.loc[channels.status == "bad", "name"]
            if name.startswith("MEG")
        }
        raw.info["bads"] = sorted(bad.union(raw.info["bads"]))
        if destination is None:
            destination = raw.info["dev_head_t"]
            if destination is None:
                raise ValueError("Missing reference head transform")
        cleaned = mne.preprocessing.maxwell_filter(
            raw,
            calibration=str(calibration),
            cross_talk=str(cross),
            destination=destination,
            origin="auto",
            st_duration=None,
        )
        if not cleaned.info["proc_history"] or cleaned.n_times != raw.n_times:
            raise ValueError("Missing SSS history or changed time axis")
        print("SSS", path.name, raw.n_times, len(bad), flush=True)
        return cleaned, destination


def trials(p):
    events = pd.read_csv(p, keep_default_na=False, sep="\t", encoding="utf-8-sig")
    for i, g in events.groupby(events.trial_type.eq("trial_start").cumsum()):
        if not i:
            continue
        r = g[g.trial_type.str.startswith("rp_on/")]
        if len(r) != 1:
            continue
        _, item, total, *other = r.trial_type.iloc[0].split("/")
        n = int(item[0])
        t = dict(short=1.6, medium=2.4, long=3.6)[total]
        a = g[g.trial_type.str.startswith("response/onset/")]
        good = (
            list(a.trial_type) == ["response/onset/" + str(j) for j in range(1, n + 2)]
            and "missing_response" not in g.trial_type.values
            and a["sample"].iloc[0] > r["sample"].iloc[0]
            and (np.diff(a["sample"]) > 0).all()
        )
        yield dict(
            uid=p.name + ":" + str(i),
            n=n,
            total=t,
            context="reproduction",
            valid=good,
            start=int(a["sample"].iloc[0]) if good else None,
            end=int(a["sample"].iloc[-1]) if good else None,
            order="".join(other),
        )


def epoch(raw, r, picks, meg):
    sf = raw.info["sfreq"]
    a, b = r["start"], r["end"]
    if not 0 <= a < b <= raw.n_times:
        raise ValueError("sample range")
    x = raw.get_data(picks=picks, start=a, stop=b, reject_by_annotation="NaN")
    if not np.isfinite(x).all() or x.shape[1] < 51:
        raise ValueError("bad samples")
    if meg:
        if np.ptp(x, axis=1).max() > 5e-11:
            raise ValueError("mag artifact")
        x *= 1e15
    else:
        x -= x.mean(0)
        x *= 1e6
    x = sosfiltfilt(butter(4, 30, fs=sf, output="sos"), x)
    x -= x.mean(axis=1, keepdims=True)
    if not meg and (abs(x).max() > 100 or np.ptp(x, axis=1).max() > 200):
        raise ValueError("eeg artifact")
    return np.stack(
        [np.interp(np.linspace(0, len(z) - 1, 101), np.arange(len(z)), z) for z in x],
        axis=1,
    )


def process(paths):
    import mne

    dest = names = None
    bags = defaultdict(list)
    peaks = []
    for path in paths:
        raw, dest = read_run(path, dest)
        try:
            chans = [
                raw.ch_names[i]
                for i in mne.pick_types(raw.info, meg="mag", exclude="bads")
            ]
            if len(chans) < 16 or (names is not None and names != chans):
                raise ValueError("Channel mismatch")
            names = chans
            for row in trials(
                path.with_name(path.name.replace("_meg.fif", "_events.tsv"))
            ):
                a, b = row["start"], row["end"]
                if not row["valid"] or not 0 <= a < b <= raw.n_times or b - a < 51:
                    continue
                x = raw.get_data(
                    picks=names, start=a, stop=b, reject_by_annotation="NaN"
                )
                if not np.isfinite(x).all():
                    continue
                peak = np.ptp(x, axis=1).max() * 1e12
                peaks.append(peak)
                if peak > 50:
                    continue
                values = epoch(raw, row, names, True)
                bags[row["n"], row["total"]].append(
                    (row["uid"], peak, values, (b - a) / 1000)
                )
        finally:
            raw.close()
    if len(bags) != 6:
        raise ValueError("Missing baseline condition")
    rows = []
    for (n, t), records in bags.items():
        for pt in LEVELS:
            take = [r for r in records if r[1] <= pt]
            record = dict(
                subject=paths[0].name.split("_")[0],
                n=n,
                total=t,
                context="reproduction",
                usable=len(take),
                trials=len(take),
                pT=pt,
                presses=n + 1,
            )
            if len(take) >= 8:
                ids, _, values, times = zip(*take)
                record["seconds"] = np.mean(times)
                states = np.stack(values)
                geom = matched_geometry(states[::2], states[1::2], ids[::2], ids[1::2])
                record.update(pd.DataFrame(geom).mean().to_dict())
            rows.append(record)
    return rows, peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--panels",
        type=Path,
        help="Local parent containing one panel.tsv per threshold directory",
    )
    group.add_argument(
        "--runs",
        type=Path,
        help="Private text list of 160 absolute FIF paths from ds006720",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.panels:
        panels = {
            pt: pd.read_csv(args.panels / str(pt) / "panel.tsv", sep="\t")
            for pt in LEVELS
        }
    else:
        paths = defaultdict(list)
        for line in args.runs.read_text(encoding="utf8").splitlines():
            path = Path(line.strip())
            if "_task-tiwm_" not in path.name or not path.name.endswith("_meg.fif"):
                raise ValueError("Expected timing runs")
            paths[path.name.split("_")[0]].append(path)
        if len(paths) != 20:
            raise ValueError("Expected the original 20-person cohort")
        rows = []
        peaks = []
        for files in paths.values():
            files.sort(key=lambda f: f.name)
            if len(files) != 8 or any(
                f"run-{i:02}" not in f.name for i, f in enumerate(files, 1)
            ):
                raise ValueError("Expected runs 01-08")
            values, ptps = process(files)
            rows.extend(values)
            peaks.extend(ptps)
        q = pd.read_csv(DATA / "meg_peak_quantiles.csv")
        np.testing.assert_allclose(
            np.quantile(peaks, q["quantile"]), q.pT, atol=1e-8, rtol=1e-6
        )
        table = pd.DataFrame(rows)
        panels = {pt: table[table.pT == pt].drop(columns="pT") for pt in LEVELS}
    check_panels(panels, args.out)
    evaluate(panels, args.out)


def check_panels(panels, out):
    expected = pd.read_csv(DATA / "meg_conditions.csv")
    counts = pd.read_csv(DATA / "meg_counts.csv").set_index("pT")
    for pt, v in panels.items():
        if (
            v.duplicated(["subject", "n", "total"]).any()
            or len(v) != 120
            or set(v.subject) != set(panels[50].subject)
        ):
            raise ValueError("Incomplete or duplicated task grid")
        plan = v.assign(ok=v[METRICS].notna().all(axis=1))
        if (
            not (plan.ok == (v.usable >= 8)).all()
            or not (v.trials.fillna(0) == v.usable).all()
        ):
            raise ValueError("Incorrect trial counts")
        cells = plan.groupby(["n", "total"]).agg(
            retained=("usable", "sum"), people=("ok", "sum")
        )
        ref = expected[expected.pT == pt].set_index(["n", "total"]).sort_index()
        pd.testing.assert_frame_equal(cells, ref[list(cells)], check_dtype=False)
        if plan.loc[plan.ok, "subject"].nunique() != counts.loc[pt, "people_any"]:
            raise ValueError("Eligibility mismatch")
        cells.to_csv(out / f"coverage_{pt}.csv")


if __name__ == "__main__":
    main()
