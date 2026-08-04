# Methods-to-repository alignment

This public package is intentionally limited to the code, environment and analytical specification needed for methodological review. It does not contain protected study data, sample identifiers, trained model objects, final feature panels, or manuscript performance results.

| Manuscript Methods item | Public repository record |
| --- | --- |
| Python 3.9.23; NumPy 1.26.4; pandas 2.3.0; SciPy 1.13.1; scikit-learn 1.6.1; SHAP 0.44.1; XGBoost 2.1.4; LightGBM 4.6.0; CatBoost 1.2.8; Optuna 4.4.0; Matplotlib 3.9.4; joblib 1.5.1 | `environment.yml` and `requirements.txt` |
| Proteins retained when detected in more than 50% of samples, followed by KNN imputation | `config/reproducibility_config.yml` (`proteomics_preprocessing`) |
| Stratified 80:20 train/test partition; external validation not used for tuning | `data_partition` |
| XGBoost selection with Optuna (30 trials; three-fold CV), five-fold nested selection/RFECV, SHAP ranking, and 200-seed stability assessment (80% fold and seed thresholds) | `feature_selection` |
| CatBoost final model; tuning restricted to training data; frozen training-derived thresholds | `final_model` |

The executable binary runner and simulated-data generator are installation and workflow demonstrations. Their `demo_runtime` values are not presented as the study's final tuned hyperparameters. Exact results require the governed processed input matrix and the locked analysis artefacts described in the manuscript.
