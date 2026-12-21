# Reproduction guide

[English](../README.md) · [Chinese](../README.zh-CN.md) · [Results](../paper_figures/README.md) · [Data](../docs/data-availability.md)

The manuscript images and the [archival atlas](../reproducibility/PLOTTING.md) use different numbering. Figure 1a is not distributed.

## Verified CPU workflow

Create a clean Python 3.12 environment. From the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/reproduce.py --review-dir outputs/review
```

The first command checks file identity, the 140-table index and archival publication panel comparisons. The second recomputes held-out group errors and representative ridge fits, checks control and perturbation results, redraws overview figures, generates the review atlas and four review PDFs, and compares generated numerical results to the stored references. Use a new review directory for repeat runs. Generated files live under the git-ignored outputs directory.

| Route | Inputs | Outputs |
| --- | --- | --- |
| Primary grid | Model summaries and frozen held-out errors | Equal-group aggregate MAE, feature and fold summaries |
| Representative comparison | Model geometry and behavioural summaries | Refit grouped Ridge predictions, support ranges and adjusted comparisons |
| Controls and mechanisms | Fixed result tables | Control contrasts, mechanism counts and perturbation checks |
| Biological and human comparisons | Public aggregate results and paired summary tables | Recovered reference statistics and reviewed figures |
| Plot archive | Indexed tables and fixed plot generators | PNG, SVG, PDF, statistical table and report exports |

Original packages, numerical tolerances and individual commands are documented in [the detailed reproduction record](../reproducibility/README.md) and [method scope](REPRODUCIBILITY_SCOPE.md). The current paper figure compositions are provided as PNG with source mappings. The manuscript layout can be redrawn independently with [visualization/build.py](../visualization/build.py) and the [visualization instructions](../visualization/README.md); the archival atlas remains available through the original workflow. Original checkpoints, raw-data source bindings and GPU numerical qualification are required for raw-signal processing and full training.

## Plot in R

The CSV files are standard UTF-8 comma-separated files. From the repository root, R users can run:

```r
Rscript reproducibility/redraw.R
```

The Python workflow has been executed for the release. The R script is a separate reading and redraw example. See [plotting guide](../reproducibility/PLOTTING.md).

## File checks

The public checks use the inventory to locate required files. Archived digests describe the original snapshot. They are not compared with the working copy.
