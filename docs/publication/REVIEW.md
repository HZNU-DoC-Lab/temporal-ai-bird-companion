[Original command paths / 原始命令路径](../runtime.md)

# Review edition · 20 December 2026

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../methods.md) · [Figures and analyses](../results-map.md) · [Reproduction guide](../reproduction.md) · [Data sources](../data-availability.md) · [Downloads](../../DOWNLOADS.md)

[Manuscript figures](../paper_figures/README.md) · [Archived figures](README.md)

The [stage results](../manuscript/RESULTS.md) and [evidence matrix](COVERAGE.md) explain what changed. The original [19 December atlas](README.md) stays intact. This edition places new analyses beside the figures they qualify. This paper companion contains the generator and reviewed data. The [download index](../../DOWNLOADS.md) lists the figures, 140 archival plotting tables and 32 manuscript aggregate tables. The four review PDFs can be regenerated locally. The [review script](../../src/temporal_ai_birds/publication/review.py) checks the new CSVs against regenerated tables.

## Rebuild from the repository root

Use Python 3.12 in a clean environment. Install the original dependencies plus SciPy and PyMuPDF. Choose an unused output directory. No network access is needed after installation.

```bash
python -m pip install -r requirements.txt scipy==1.17.0 pymupdf==1.26.5
python -B reproducibility/verify.py
python -B publication/verify.py
python -B publication/review.py outputs/review-20261220
```

## Generated reports

The program redraws the 19 December atlas in temporary storage, checks the numeric sources and PDF text, then retains the original vector exports. It creates the following documents alongside figures, tables, panel sources, [plot-index.csv](../../src/temporal_ai_birds/publication/review.py), [panels.csv](../../src/temporal_ai_birds/publication/review.py) and [SHA256SUMS](../../src/temporal_ai_birds/publication/review.py). The report names below link to the script that generates the local PDFs.

- [Birds_Statistical_Results_Report.pdf](../../src/temporal_ai_birds/publication/review.py) explains methods, results, uncertainty and competing interpretations in English.
- [Birds_Main_Figures.pdf](../../src/temporal_ai_birds/publication/review.py) keeps F1-F7. F4c continues F4 with held-out scale calibration. F5c continues F5 with paired times and neural distances.
- [Birds_Supplementary_Information.pdf](../../src/temporal_ai_birds/publication/review.py) contains S1-S13 and T1-T15. S10 shows shuffles, S11-S12 show the four MEG features, S13 gives within-person and within-animal sign counts. T13 includes the individual interval and total-time comparators, T14 includes both correction families, T15 separates behaviour and MEG timing.
- [Birds_Full_Results_Package.pdf](../../src/temporal_ai_birds/publication/review.py) includes all three documents with a contents page, continuous numbering and bookmarks.

## Scope and source map

The [original index](../../data/aggregates/figures/index.csv) maps reusable data to the archived sources. Derived tables T13 and T14 use the pooled rows of [EEG](../../data/aggregates/figures/human/eeg_scores.csv) and [MEG](../../data/aggregates/figures/human/meg_scores.csv), and [paired regressions](../../data/aggregates/figures/human/meg_duration.csv). T15 is generated from the de-identified site aggregates in [EVIDENCE](EVIDENCE.md). The full precision files distinguish a count of lower errors from ties. The earlier meg_H3 bootstrap intervals are distinct from T14 paired t and HC3 intervals. The 12-condition training study and human sensitivity analyses have different estimands.

The existing [R example](../../scripts/checks/redraw.R) reads the reusable tables. For example, open the [F5cb panel table](../../data/aggregates/figures/review/source/F5cb.csv) in base R with `read.csv("data/figures/review/source/F5cb.csv")`. In the review output the panel names append a lowercase letter to the figure ID. All new percentages and numerical intervals use the underlying estimates before rounding. The format of the declared input files is fixed. A changed study requires scientific review of the interpretation.

No refitting, personal record linkage, animal reidentification or protected scoring is part of the rebuild. It reproduces the presentation from authorized summaries, not raw-signal preprocessing. Existing controlled outputs remain at their source. The archive records exact revision and rebuild dependencies. To reverse this edition, revert its review commit without changing the scientific release.
