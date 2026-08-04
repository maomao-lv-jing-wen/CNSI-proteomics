# Workflow outputs

`scripts/run_binary_model.py` writes only aggregate model outputs:

- `outer_cv_metrics.csv`: outer-fold AUROC and average precision for each random seed;
- `nested_cv_summary.csv`: per-seed mean and standard deviation of outer-fold metrics;
- `feature_selection_frequency.csv`: feature-selection frequency across outer folds and seeds;
- `final_selected_features.csv`: features retained by the prespecified stability threshold;
- `validation_metrics.csv`: held-out-cohort AUROC and average precision, when a validation cohort is supplied;
- `final_tree_shap_importance.csv`: mean absolute TreeSHAP ranking in the development cohort;
- `run_metadata.json`: input column names, configuration, package versions, and run timestamp.

No patient-level predictions, sample IDs, or input matrices are written by default. If a study requires sample-level output for internal quality control, create it only in a governed local workspace and do not commit it to this repository.

