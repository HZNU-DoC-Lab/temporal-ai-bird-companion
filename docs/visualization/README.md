[Original command paths / 原始命令路径](../runtime.md)

# Manuscript figure reproduction

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../methods.md) · [Figures and analyses](../results-map.md) · [Reproduction guide](../reproduction.md) · [Data sources](../data-availability.md) · [Downloads](../../DOWNLOADS.md)

[Source table index](../../data/panels/index.csv) · [Manuscript figures](../paper_figures/README.md)

Reproduce the quantitative panels for Figures 1–5, Supplementary Figures 1–4 and Supplementary Tables 1–13. This is an independent plotting directory for the 20 December 2026 v3 study export, revision `c0bff00887e77d20cd5529722f5e1f515d630282`. It reads saved predictions and summary statistics. It runs no model training, new experiments or participant-level analysis.

## Run from the repository root

The folder is included alongside the existing statistical-review atlas. Use a separate Python 3.12 environment for the manuscript layout.

```bash
python3.12 -m venv visualization/.venv
source visualization/.venv/bin/activate
python -m pip install -r visualization/requirements.txt
python visualization/build.py
```

The commands use the aggregate source tables bundled here by default. Python 3.12.16 was used for validation. On Windows, activate with `visualization\.venv\Scripts\Activate.ps1`. Install Liberation Sans for the closest typography. Arial and DejaVu Sans are fallbacks. Rendering can vary with fonts and graphics libraries.

### Choose the inputs

- The [source](../../data/panels) directory contains 32 aggregate tables and two indexes, regenerated from public repository inputs. The default build reads these directly.
- Use `--repo .` to regenerate the aggregate sources from the current repository inputs listed in [inputs.csv](../../data/panels/inputs.csv).
- To force extraction from a different location, run `python visualization/build.py --repo /path/to/temporal-ai-bird`.
- To use a separate v3 CSV directory, run `python visualization/build.py --source /path/to/source`.
- To assemble Figure 1, pass `--panel-a /path/to/Fig1a.png` or place the authorised PNG in [visualization/panels/](../../src/temporal_ai_birds/visualization/build.py). Panel a is author artwork and includes its own label. The script preserves the aspect ratio. The original export measures 2,006 × 693 pixels.

Figure 1a is separately licensed author artwork. The public build produces Figure 1b–h; an authorised local PNG can be supplied for assembly. Generated plots, local artwork and environments are ignored by Git.

### Outputs

These folders appear after the build. Each folder name links to the script that creates its contents.

With panel a, look in [visualization/build/](../../src/temporal_ai_birds/visualization/build.py). Without it, look in [visualization/build-statistics/](../../src/temporal_ai_birds/visualization/build.py). Each run regenerates files in the relevant output folder.

| Folder | Contents |
| --- | --- |
| [artwork/](../../src/temporal_ai_birds/visualization/redraw.py) | Figures 2–5 and S1–S4 plus [Figure 1](../../src/temporal_ai_birds/visualization/assemble.py) when the PNG is supplied. Each figure is 183 mm wide in PDF and SVG, with a 450 dpi PNG copy. |
| [panels/](../../src/temporal_ai_birds/visualization/redraw.py) | Figure 1b–h in PDF, SVG and PNG, plus a PDF of the illustration if available. |
| [derived/](../../src/temporal_ai_birds/visualization/redraw.py) | Effective group counts and prediction gains for Fig. 1d and Fig. 2e,f. |
| [tables/](../../src/temporal_ai_birds/visualization/export_tables.py) | Thirteen supplementary CSVs and a Markdown file of legends. |
| [source/](../../src/temporal_ai_birds/visualization/make_sources.py) | Aggregate CSVs generated only in repository mode. |

## Code guide

| File | Function |
| --- | --- |
| [build.py](../../src/temporal_ai_birds/visualization/build.py) | Select inputs, launch each step and run checks. |
| [make_sources.py](../../src/temporal_ai_birds/visualization/make_sources.py) | Aggregate the study exports and verify group counts, perturbation summaries, shuffles and multiplicity adjustments. |
| [redraw.py](../../src/temporal_ai_birds/visualization/redraw.py) | Draw the 59 statistical panels. Edit the palette, typography and layout here. The routes dictionary maps analysis blocks to figure panels. |
| [assemble.py](../../src/temporal_ai_birds/visualization/assemble.py) | Combine the supplied illustration and vector plots into Figure 1. |
| [export_tables.py](../../src/temporal_ai_birds/visualization/export_tables.py) | Generate Supplementary Tables 1–13. |
| [verify.py](../../src/temporal_ai_birds/visualization/verify.py) | Check input availability, key numerical results, plot labels, dimensions and file contents. |

The driver checks required input files and validates the numerical results, table coverage and vector panel properties. [inputs.csv](../../data/panels/inputs.csv) and [aggregates.csv](../../data/panels/aggregates.csv) retain the authors’ v3 reference digests for provenance; [source/checksums.csv](../../data/panels/checksums.csv) identifies the public inputs used to regenerate the bundled summaries. The working copy is not rejected solely because its digests differ. For a new study release, review changes in group counts, axis ranges, labels, table definitions and numerical expectations. Source file names retain the original analysis identifiers. The five colours are `#455145`, `#8b3c24`, `#c08160`, `#93c497` and `#e9decd`.

## Where the plotted values come from

File stems in the third column refer to CSV files under source.

| Plate | Panel assignments | Source files |
| --- | --- | --- |
| Fig. 1 | a author illustration. b duration. c,d predictor errors and share of groups with lower MAE. e,f held-out errors. g,h folds and shuffles. | [F1_groups](../../data/panels/F1_groups.csv), [F1_shuffle](../../data/panels/F1_shuffle.csv), [derived/Fig1d.csv](../../src/temporal_ai_birds/visualization/redraw.py) |
| Fig. 2 | a,b gains and omissions. c,d sequentiality. e,f differences by count and cue probability. g,h fold differences. | [F2_features](../../data/panels/F2_features.csv), [F1_groups](../../data/panels/F1_groups.csv), [derived/Fig2ef.csv](../../src/temporal_ai_birds/visualization/redraw.py) |
| Fig. 3 | a–f architectures, performance overlap and task effects. g,h detection and sequentiality under time constant changes. | [F3_effects](../../data/panels/F3_effects.csv), [F3_behaviour](../../data/panels/F3_behaviour.csv), [F3_support](../../data/panels/F3_support.csv), [F3_cells](../../data/panels/F3_cells.csv), [F4_cells](../../data/panels/F4_cells.csv), [F4_summary](../../data/panels/F4_summary.csv) |
| Fig. 4 | a,b reproduction times. c,d elapsed time differences. e,f MEG endpoints. | [F5_times](../../data/panels/F5_times.csv), [F5_behaviour](../../data/panels/F5_behaviour.csv), [F5_MEG](../../data/panels/F5_MEG.csv) |
| Fig. 5 | a–d six-feature prediction in macaque and EEG. e,f four-feature prediction before and after calibration. | [F6_GP](../../data/panels/F6_GP.csv), [F6_calibration](../../data/panels/F6_calibration.csv) |
| Supplementary Fig. 1 | a,b training controls. c–f detection, count and influence. | [F1_groups](../../data/panels/F1_groups.csv), [S1_controls](../../data/panels/S1_controls.csv) |
| Supplementary Fig. 2 | a–d complete trials, timing errors and rotationality. e,f intervention effects in mice. | [F4_cells](../../data/panels/F4_cells.csv), [F4_summary](../../data/panels/F4_summary.csv), [F4_mouse](../../data/panels/F4_mouse.csv) |
| Supplementary Fig. 3 | a relative time difference. b longer reproduction counts. c–f MEG measures. | [F5_behaviour](../../data/panels/F5_behaviour.csv), [F5_times](../../data/panels/F5_times.csv), [F5_MEG](../../data/panels/F5_MEG.csv) |
| Supplementary Fig. 4 | a,b macaque timing and firing. c held-out neural activity correlated with the training template under three alignments. d–f mouse interventions. | [S3_rates](../../data/panels/S3_rates.csv), [S3_song](../../data/panels/S3_song.csv), [S3_cohorts](../../data/panels/S3_cohorts.csv), [F4_mouse](../../data/panels/F4_mouse.csv) |

The source filenames retain the historical analysis IDs. There are 35 quantitative main panels, one conceptual illustration and 24 quantitative supplementary panels. All previous quantitative displays are retained. Fig. 1d and Fig. 2e,f are additional descriptive summaries of stored errors. The derived directory reports their denominators and values. The 48 groupings in Fig. 2e,f come from one set of fitted predictions per family. They are descriptive strata and do not constitute independent tests.

## Supplementary Note 7

Supplementary Table 12 combines [F1_groups.csv](../../data/panels/F1_groups.csv) with [Table_threshold.csv](../../data/panels/Table_threshold.csv). The fraction of trials with any response is averaged over networks within effective groups. The last row for each family uses the lowest rate among contributing networks. Supplementary Table 13 uses [Table_production.csv](../../data/panels/Table_production.csv), a separate summary of homogeneous nominal tasks with 5.0–5.8 s between calibration and the last target at nominal tempo. The two checks are exploratory. The source summaries and the table script reproduce both tables.

## Numerical conventions

- D denotes actual full-trial duration with template adjustment. D_A adds cue terms, D_N adds count terms and D_NA includes both. These fields contain standardised absolute errors. D_seconds contains trial duration and S the observed sequentiality index. N is the number of targets. The interval column gives the nominal base interval in seconds. Fold numbers in the figure are the stored fold index plus one.
- Each effective condition contributes once within its architecture. At one target, several nominal templates can supply independent sets of seeds to the same effective group. The seeds column counts models. The silent_fraction column is the proportion of models without any detection, and empty_fraction is the mean fraction of empty trials. All, Some and Zero describe how many models in a group produced at least one detection.
- Percentage gain equals 100 × (1 − mean full error / mean baseline error). A positive value favours the full model. In Fig. 3 the delta column is full minus baseline, so the graph of MAE saved uses its negative. The five-seed recurrent comparison includes the recurrent observations in the first-seed comparison. These samples overlap.
- Perturbation rows give differences from the same model at its baseline time constant. Event and complete-trial fractions are multiplied by 100 for percentage points. Timing rows require responses in both settings. Missing entries represent inestimable values. The short vertical bars beside the means give ranges after deleting one condition at a time.
- In Fig. 5 the excess error is the model error minus the reference error. Lower is better. Frozen six-feature and calibrated four-feature scores use distinct mappings, populations and scales. Compare predictors within a panel and outcome. In Supplementary Fig. 3, each contrast gives three intervals minus one. In Supplementary Fig. 4, changes give continuation minus synchronisation or intervention minus control.
