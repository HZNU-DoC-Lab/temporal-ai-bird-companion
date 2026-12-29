[Original command paths / 原始命令路径](../runtime.md)

# Reproduce the statistical review

[English](../../README.md) · [中文](../../README.zh-CN.md) · [Methods](../methods.md) · [Figures and analyses](../results-map.md) · [Reproduction guide](../reproduction.md) · [Data sources](../data-availability.md) · [Downloads](../../DOWNLOADS.md)

[20 December review PDFs](../publication/REVIEW.md) · [Source decisions](../publication/EVIDENCE.md). The original commands below retain their dated scope.

Use a clean Python 3.12 environment. The snapshot was checked under Python 3.12.4. The historical numerical environment is recorded separately in [version.json](../../data/reference/verification/version.json).

```bash
python -m pip install -r requirements.txt
python reproducibility/verify.py
python analysis.py
python plots.py
python reproducibility/verify.py --outputs
```

Run from the repository root without Python optimisation flags. The scripts require CPU only and no network once dependencies are installed. They write regenerated files to the ignored [outputs/](../../scripts/reproduce.py) directory. The committed results and figure files remain unchanged. The file manifest covers every tracked file except itself. Fresh results are compared numerically rather than by platform-dependent image bytes.

| Operation | What runs | Reference |
| --- | --- | --- |
| Primary grid | Reaggregate the six-feature test errors by effective condition, feature and fold. | [main.csv](../../data/reference/main.csv) |
| Matched panels | Refit the original nested ridge models for P0 and P1, rebuild support and centred contrasts, compare 1,008 predictions. | [effects.csv](../../data/reference/effects.csv) · [model code](../../src/temporal_ai_birds/analysis/ability.py) |
| Controls | Check family counts and transfer gains. Count winners under the original score. | [mechanisms.csv](../../data/reference/mechanisms.csv) |
| GP assessment | Average the six feature errors and check DMFC shuffle quantiles and counts. EEG uses stored summary intervals. | [biological.csv](../../data/reference/biological.csv) |
| Tapping and interventions | Recompute interval differences, leave-out values and model hit-rate shifts. Cross-check the mouse cohort means. | [checks.json](../../data/reference/checks.json) · [perturbations.csv](../../data/reference/perturbations.csv) |
| Figures | Redraw all 12 panels as PNG and editable SVG. | [gallery](../paper_figures/README.md) |

The two reference layers are intentional. [data](../../data) holds the review inputs and original reference statistics. [results](../../data/reference) holds outputs regenerated for this repository. The model functions come from the sealed analysis with a local table reader. Numerical comparison uses relative tolerance 1e−8 and absolute tolerance 1e−10 for exported table precision. This does not change any training or checkpoint qualification rule.

[Source records](../../data/reference/verification/executions.csv) · [Package and code identity](../../data/reference/verification/version.json) · [Data roles](../DATA.md)

Training, checkpoint inference, raw recording preprocessing, re-estimation of the biological mapping, subject-level resampling and protected scoring require separate inputs and permissions. They are outside this offline check.

## Paper atlas · 19 December

After the four original commands above, run from the repository root with the same environment.

```bash
python publication/draw.py
python publication/verify.py --outputs
```

The default drawing destination is ignored [outputs/publication/](../../src/temporal_ai_birds/publication/draw.py). The independent reader checks the files listed in the publication inventory, the panel inventory, SVG values, PNG rendering, PDF pages, selected report numbers and reconstructed CSVs. Rendering depends on fonts and platform, so the reader compares the numerical content of the rebuilt tables. The [table guide](../publication/CONSISTENCY.md) identifies archival inputs, exploratory endpoints and limits. Raw neural signals, weights and protected trials are outside the companion.
