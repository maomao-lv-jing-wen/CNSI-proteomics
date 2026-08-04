# CNSI-proteomics

Reproducibility code for the plasma-proteomics diagnostic modelling workflow described in the accompanying CNSI manuscript.

## Scope

This repository provides a compact, executable reference implementation for:

- processed, sample-by-feature proteomic matrices;
- the manuscript-specified 80:20 stratified development/hold-out split and independent external validation;
- proteomic filtering at a 50% valid-value threshold, KNN imputation, and log2 transformation;
- nested feature selection (XGBoost/SHAP/RFECV), repeated stability analysis across 200 random seeds, and cumulative five-fold CV ranking;
- CatBoost model fitting, held-out evaluation, and SHAP-based interpretation.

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

## Main-figure demonstration code

The `scripts/figure_*.py` files are mapped directly to the five main figures in the manuscript. Each begins with a `Figure X` header and creates a clearly labelled **synthetic demonstration** figure; these files reproduce the plotting and analysis structure, not manuscript values or participant-level data.

```bash
# The repository includes small, fully synthetic example CSV files.
python scripts/figure_1_cohort_workflow.py --input data/example/figure1_cohort_counts.csv --output figures/Figure1_demo.png
python scripts/figure_2_clinical_panels.py --input data/example/figure_demo_binary.csv --output figures/Figure2_demo.png
python scripts/figure_3_proteomic_panels.py --input data/example/figure_demo_binary.csv --enrichment data/example/figure_demo_enrichment.csv --output figures/Figure3_demo.png
python scripts/figure_4_pi_signatures.py --input data/example/figure_demo_binary.csv --enrichment data/example/figure_demo_enrichment.csv --output figures/Figure4_demo.png
python scripts/figure_5_multiclass.py --input data/example/figure_demo_multiclass.csv --output figures/Figure5_demo.png
```

See `docs/FIGURE_CODE_MAP.md` for the manuscript-panel mapping and the privacy boundary for the example files.

## Input format

The input is a CSV file with one row per de-identified sample. Required columns are:

| Column | Description |
| --- | --- |
| `sample_id` | Non-identifying analysis ID; it is not written to model-result tables. |
| `cohort` | `discovery` for model development or `validation` for the held-out cohort. |
| `label` | `CNSI` or `non-CNSI`. |
| protein columns | Numeric processed protein-abundance values; one column per protein. |

The example configuration deliberately contains no study data, final feature list, performance values, private paths, or trained model objects. The manuscript-aligned analytical design and package versions are recorded in `config/reproducibility_config.yml`; the `demo_runtime` subsection is solely an installation check and is not a claim about the locked study-specific tuning values.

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

The repository supports code review and rerunning the analysis on an appropriately governed processed matrix. It does not itself grant access to sensitive study data. The manuscript Data Availability statement should separately describe the approved route for any data that can be shared. A concise manuscript-to-repository crosswalk is provided in `docs/METHODS_ALIGNMENT.md`.

## Citation

Please cite the accompanying manuscript when it becomes available. The archived release tag and commit identifier should be reported in the revised Data Availability statement.
