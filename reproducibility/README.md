# Reproduce the statistical review

[English](../README.md) · [Chinese](../README.zh-CN.md) · [Reproduction](../docs/reproduction.md) · [Results](../paper_figures/README.md) · [Data](../docs/data-availability.md)

[20 December review PDFs](../publication/REVIEW.md) · [Source decisions](../publication/EVIDENCE.md). The original commands below retain their dated scope.

Use a clean Python 3.12 environment. The snapshot was checked under Python 3.12.4. The historical numerical environment is recorded separately in [version.json](version.json).

```bash
python -m pip install -r requirements.txt
python reproducibility/verify.py
python analysis.py
python plots.py
python reproducibility/verify.py --outputs
```

Run from the repository root without Python optimization flags. The scripts require CPU only and no network once dependencies are installed. They write regenerated files to the ignored `outputs/` directory. The committed results and figure files remain unchanged. The file manifest covers every tracked file except itself. Fresh results are compared numerically rather than by platform-dependent image bytes.

| Operation | What runs | Reference |
| --- | --- | --- |
| Primary grid | Reaggregate the six-feature test errors by effective condition, feature and fold. | [main.csv](../results/main.csv) |
| Matched panels | Refit the original nested ridge models for P0 and P1, rebuild support and centered contrasts, compare 1,008 predictions. | [effects.csv](../results/effects.csv) · [model code](../research/ability.py) |
| Controls | Check family counts and transfer gains. Count winners under the original score. | [mechanisms.csv](../results/mechanisms.csv) |
| GP assessment | Average the six feature errors and check DMFC shuffle quantiles and counts. EEG uses stored summary intervals. | [biological.csv](../results/biological.csv) |
| Tapping and interventions | Recompute interval differences, leave-out values and model hit-rate shifts. Cross-check the mouse cohort means. | [checks.json](../results/checks.json) · [perturbations.csv](../results/perturbations.csv) |
| Figures | Redraw all 12 panels as PNG and editable SVG. | [gallery](../paper_figures/README.md) |

The two reference layers are intentional. [data](../data) holds the review inputs and original reference statistics. [results](../results) holds outputs regenerated for this repository. The model functions come from the sealed analysis with a local table reader. Numerical comparison uses relative tolerance 1e−8 and absolute tolerance 1e−10 for exported table precision. This does not change any training or checkpoint qualification rule.

[Source records](executions.csv) · [Package and code identity](version.json) · [Data roles](../docs/DATA.md)

Training, checkpoint inference, raw recording preprocessing, re-estimation of the biological mapping, subject-level resampling and protected scoring require separate inputs and permissions. They are outside this offline check.

## Paper atlas | December 19

After the four original commands above, run from the repository root with the same environment.

```bash
python publication/draw.py
python publication/verify.py --outputs
```

The default drawing destination is ignored `outputs/publication/`. The independent reader checks the files listed in the publication inventory, the panel inventory, SVG values, PNG rendering, PDF pages, selected report numbers and reconstructed CSVs. Rendering depends on fonts and platform, so the reader compares the numerical content of the rebuilt tables. The [table guide](../publication/CONSISTENCY.md) identifies archival inputs, exploratory endpoints and limits. Raw neural signals, weights and protected trials are outside the companion.
