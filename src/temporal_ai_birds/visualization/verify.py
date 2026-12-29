"""Regression checks for the v3 manuscript data, derived tables and artwork."""
import csv
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import fitz
import numpy as np
import pandas as pd


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_files(folder, manifest, key):
    with manifest.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    missing = [row[key] for row in rows if not (folder / row[key]).is_file()]
    check(not missing, f"Missing required manuscript inputs in {folder}: {missing}")
    print(f"Located {len(rows)} inputs listed in {manifest.name}.")


def check_numbers(source, build):
    groups = pd.read_csv(source / "F1_groups.csv")
    wins = pd.read_csv(build / "derived" / "Fig1d.csv")
    summary = pd.read_csv(build / "derived" / "Fig2ef.csv")
    check(len(summary) == 48 and summary.groups.sum() == 741, "Count-by-cue strata")
    check((summary.MAE_saved > 0).sum() == 47, "Count-by-cue improvement")
    np.testing.assert_allclose(summary.duration - summary.full, summary.MAE_saved, atol=1e-10)
    for name, count, gain in [("gru", 367, 21.02), ("lstm", 374, 26.17)]:
        data = groups[groups.architecture == name]
        check(len(data) == count, f"{name} group count")
        np.testing.assert_allclose(100 * (1 - data.D_NA.mean() / data.D.mean()), gain, atol=.005)
        for row in wins[wins.architecture == name].itertuples():
            check((data[row.predictor] < data.D).sum() == row.lower_MAE, "Figure 1d wins")
    times = pd.read_csv(source / "F5_times.csv")
    np.testing.assert_allclose((times.three - times.one) * 1000, [249, 369, 430], atol=.5)
    meg = pd.read_csv(source / "F5_MEG.csv")
    contrast = meg.query("metric == 'window_endpoint_distance' and mode == 'duration_HC3' and total == 2.4")
    np.testing.assert_allclose(contrast.holm12.item(), .0714, atol=.00005)
    for n in range(1, 14):
        data = pd.read_csv(build / "tables" / f"Supplementary_Table_{n}.csv")
        check(not data.empty, f"Supplementary Table {n} is empty")


def check_artwork(build, assembled):
    counts = {"Fig1_bh": "bcdefgh", "Fig2": "abcdefgh", "Fig3": "abcdefgh",
              "Fig4": "abcdef", "Fig5": "abcdef"}
    counts.update({f"FigS{i}": "abcdef" for i in range(1, 5)})
    if assembled:
        counts["Fig1"] = "bcdefgh"  # The 'a' is inside the supplied image.
    for stem, letters in counts.items():
        path = build / ("panels" if stem == "Fig1_bh" else "artwork") / stem
        svg = ET.parse(path.with_suffix(".svg"))
        labels = {"".join(el.itertext()) for el in svg.iter("{http://www.w3.org/2000/svg}text")}
        check(set(letters) <= labels, f"Missing panel letters in {stem}")
        with fitz.open(path.with_suffix(".pdf")) as pdf:
            page = pdf[0]
            check(len(pdf) == 1 and abs(page.rect.width * 25.4 / 72 - 183) < .05, stem)
            check(len(page.get_drawings()) > 30, f"Expected vector data in {stem}")
            check(len(page.get_image_info()) == int(stem == "Fig1"), f"Raster count in {stem}")
            check(all(page.rect.contains(fitz.Rect(w[:4])) for w in page.get_text("words")), stem)
        with fitz.open(path.with_suffix(".png")) as raster:
            check(abs(raster[0].get_image_info()[0]["width"] - 183 / 25.4 * 450) < 2, stem)
    print("Checked 59 quantitative panels, 13 tables and selected v3 numerical results.")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    destination = Path(os.environ.get("TEMPORAL_OUTPUT", here / "build"))
    check_numbers(Path(os.environ.get("TEMPORAL_SOURCE", here / "source")), destination)
    check_artwork(destination, (destination / "artwork" / "Fig1.pdf").exists())
