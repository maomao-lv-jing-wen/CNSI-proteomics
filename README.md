# CNSI-proteomics

Reproducibility code for the plasma-proteomics diagnostic modelling workflow described in the accompanying CNSI manuscript.

## Scope

This repository provides a compact, executable reference implementation for:

- processed, sample-by-feature proteomic matrices;
- repeated nested cross-validation for binary CNSI classification;
- training-only preprocessing, missingness filtering, KNN imputation, and log2 transformation;
- CatBoost model fitting, TreeSHAP feature ranking, feature-stability summaries, and held-out cohort evaluation.

It is a research workflow, not a clinical decision-support system. Performance will depend on the final locked cohort definitions, preprocessing choices, and validation design described in the manuscript.

## Data protection

No individual-level clinical data, raw mass-spectrometry files, sample identifiers, or real proteomic matrices are included in this repository. The code accepts a de-identified, processed matrix prepared under the applicable ethics approval and institutional data-governance procedures. `scripts/make_demo_data.py` creates simulated data solely to test installation and workflow execution.

## Quick start

```bash
conda env create -f environment.yml
conda activate cnsi-proteomics

python scripts/make_demo_data.py --output data/example/simulated_matrix.csv
python scripts/run_binary_model.py \
  --input data/example/simulated_matrix.csv \
  --config config/reproducibility_config.yml \
  --output results/demo_run
```

The command writes validation metrics, repeated nested-CV summaries, selected-feature frequencies, the final feature set, and TreeSHAP importance tables to the output directory.

## Input format

The input is a CSV file with one row per de-identified sample. Required columns are:

| Column | Description |
| --- | --- |
| `sample_id` | Non-identifying analysis ID; it is not written to model-result tables. |
| `cohort` | `discovery` for model development or `validation` for the held-out cohort. |
| `label` | `CNSI` or `non-CNSI`. |
| protein columns | Numeric processed protein-abundance values; one column per protein. |

The example configuration deliberately contains no study data, final feature list, performance values, or private paths. Before an archival release, confirm that its parameters match the locked analysis version used for the manuscript.

## Repository layout

```text
config/                 reproducibility settings
data/                   documentation and simulated-data location only
scripts/                executable workflow and simulated-data generator
docs/                   data-boundary and output documentation
environment.yml         pinned conda environment
requirements.txt        pip-compatible dependency list
```

## Reproducibility boundary

The repository supports code review and rerunning the analysis on an appropriately governed processed matrix. It does not itself grant access to sensitive study data. The manuscript Data Availability statement should separately describe the approved route for any data that can be shared.

## Citation

Please cite the accompanying manuscript when it becomes available. The archived release tag and commit identifier should be reported in the revised Data Availability statement.
