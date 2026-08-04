"""Portable CNSI-versus-non-CNSI reference modelling workflow.

The implementation performs all feature filtering, imputation, transformation,
TreeSHAP ranking, and feature-count selection inside each outer-fold training
partition. It deliberately exports aggregate results only.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier, Pool
from sklearn.impute import KNNImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def read_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the portable binary CNSI modelling workflow.")
    parser.add_argument("--input", type=Path, required=True, help="De-identified processed CSV matrix.")
    parser.add_argument("--config", type=Path, required=True, help="YAML reproducibility configuration.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for aggregate outputs.")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def validate_input(frame: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    required = cfg["metadata_columns"]
    absent = [column for column in required if column not in frame.columns]
    if absent:
        raise ValueError(f"Missing required metadata columns: {absent}")
    features = [column for column in frame.columns if column not in required]
    if len(features) < 3:
        raise ValueError("At least three numeric protein columns are required.")
    frame = frame.copy()
    frame[features] = frame[features].apply(pd.to_numeric, errors="coerce")
    allowed = {cfg["positive_label"], "non-CNSI"}
    if not set(frame["label"].dropna()).issubset(allowed):
        raise ValueError(f"The label column must contain only {sorted(allowed)}")
    return frame, features


def make_model(cfg: dict, seed: int) -> CatBoostClassifier:
    params = cfg["demo_runtime"]["catboost"]
    return CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=int(params["iterations"]),
        learning_rate=float(params["learning_rate"]),
        depth=int(params["depth"]),
        l2_leaf_reg=float(params["l2_leaf_reg"]),
        random_strength=float(params["random_strength"]),
        auto_class_weights="Balanced",
        random_seed=seed,
        thread_count=int(params["thread_count"]),
        allow_writing_files=False,
        verbose=False,
    )


def fit_preprocess(train: pd.DataFrame, test: pd.DataFrame, features: list[str], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    max_missingness = 1.0 - float(cfg["proteomics_preprocessing"]["minimum_valid_fraction"])
    retained = train[features].isna().mean().loc[lambda x: x <= max_missingness].index.tolist()
    if len(retained) < 3:
        raise ValueError("Fewer than three protein features remain after training-only missingness filtering.")
    imputer = KNNImputer(n_neighbors=int(cfg["demo_runtime"]["knn_neighbors"]), weights="distance")
    x_train = pd.DataFrame(imputer.fit_transform(train[retained]), columns=retained, index=train.index)
    x_test = pd.DataFrame(imputer.transform(test[retained]), columns=retained, index=test.index)
    if cfg["proteomics_preprocessing"].get("log2_transform", True):
        minimum = x_train.where(x_train > 0).min().min()
        pseudocount = float(minimum / 2) if np.isfinite(minimum) and minimum > 0 else 1e-6
        x_train = np.log2(x_train.clip(lower=0) + pseudocount)
        x_test = np.log2(x_test.clip(lower=0) + pseudocount)
    return x_train, x_test, retained


def rank_by_inner_shap(train: pd.DataFrame, y: np.ndarray, features: list[str], cfg: dict, seed: int) -> list[str]:
    folds = StratifiedKFold(n_splits=int(cfg["demo_runtime"]["inner_folds"]), shuffle=True, random_state=seed)
    importance = pd.Series(0.0, index=features)
    for fold, (train_idx, valid_idx) in enumerate(folds.split(train, y), start=1):
        x_train, x_valid, retained = fit_preprocess(train.iloc[train_idx], train.iloc[valid_idx], features, cfg)
        model = make_model(cfg, seed * 100 + fold)
        model.fit(x_train, y[train_idx])
        shap_values = model.get_feature_importance(Pool(x_valid), type="ShapValues")[:, :-1]
        fold_importance = pd.Series(np.abs(shap_values).mean(axis=0), index=retained)
        importance.loc[retained] += fold_importance
    return importance.sort_values(ascending=False).index.tolist()


def choose_feature_count(train: pd.DataFrame, y: np.ndarray, features: list[str], ranked: list[str], cfg: dict, seed: int) -> int:
    folds = StratifiedKFold(n_splits=int(cfg["demo_runtime"]["inner_folds"]), shuffle=True, random_state=seed + 1000)
    candidates = [k for k in cfg["demo_runtime"]["feature_count_grid"] if k <= len(ranked)]
    if not candidates:
        candidates = [len(ranked)]
    scores: dict[int, list[float]] = {int(k): [] for k in candidates}
    for train_idx, valid_idx in folds.split(train, y):
        x_train, x_valid, retained = fit_preprocess(train.iloc[train_idx], train.iloc[valid_idx], features, cfg)
        local_ranked = [feature for feature in ranked if feature in retained]
        for k in candidates:
            chosen = local_ranked[: min(int(k), len(local_ranked))]
            if len(chosen) < 3:
                continue
            model = make_model(cfg, seed + int(k))
            model.fit(x_train[chosen], y[train_idx])
            scores[int(k)].append(roc_auc_score(y[valid_idx], model.predict_proba(x_valid[chosen])[:, 1]))
    mean_scores = {k: np.mean(values) for k, values in scores.items() if values}
    if not mean_scores:
        raise RuntimeError("Nested feature-count selection could not evaluate any feature set.")
    return min(k for k, value in mean_scores.items() if value == max(mean_scores.values()))


def run_nested_cv(development: pd.DataFrame, features: list[str], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = development["_target"].to_numpy()
    metrics, selections = [], []
    outer_folds = int(cfg["demo_runtime"]["outer_folds"])
    for seed in cfg["demo_runtime"]["repeated_seeds"]:
        outer = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=int(seed))
        for fold, (train_idx, test_idx) in enumerate(outer.split(development, y), start=1):
            train, test = development.iloc[train_idx], development.iloc[test_idx]
            ranked = rank_by_inner_shap(train, y[train_idx], features, cfg, int(seed) * 100 + fold)
            count = choose_feature_count(train, y[train_idx], features, ranked, cfg, int(seed) * 100 + fold)
            x_train, x_test, retained = fit_preprocess(train, test, features, cfg)
            chosen = [feature for feature in ranked if feature in retained][:count]
            model = make_model(cfg, int(seed) * 1000 + fold)
            model.fit(x_train[chosen], y[train_idx])
            probability = model.predict_proba(x_test[chosen])[:, 1]
            metrics.append({"seed": seed, "outer_fold": fold, "n_train": len(train), "n_test": len(test), "feature_count": len(chosen), "auroc": roc_auc_score(y[test_idx], probability), "average_precision": average_precision_score(y[test_idx], probability)})
            selections.extend({"seed": seed, "outer_fold": fold, "feature": feature} for feature in chosen)
    return pd.DataFrame(metrics), pd.DataFrame(selections)


def main() -> None:
    args = read_args()
    cfg = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    frame, features = validate_input(pd.read_csv(args.input), cfg)
    frame["_target"] = frame["label"].eq(cfg["positive_label"]).astype(int)
    development = frame.loc[frame["cohort"].eq(cfg["development_cohort"])].reset_index(drop=True)
    validation = frame.loc[frame["cohort"].eq(cfg["validation_cohort"])].reset_index(drop=True)
    if development["_target"].nunique() != 2:
        raise ValueError("The development cohort must contain both CNSI and non-CNSI samples.")

    metrics, selections = run_nested_cv(development, features, cfg)
    metrics.to_csv(args.output / "outer_cv_metrics.csv", index=False)
    metrics.groupby("seed", as_index=False)[["auroc", "average_precision"]].agg(["mean", "std"]).to_csv(args.output / "nested_cv_summary.csv")
    frequency = selections.value_counts("feature").rename("selection_count").reset_index()
    frequency["selection_frequency"] = frequency["selection_count"] / (len(cfg["demo_runtime"]["repeated_seeds"]) * int(cfg["demo_runtime"]["outer_folds"]))
    frequency = frequency.sort_values(["selection_frequency", "feature"], ascending=[False, True])
    frequency.to_csv(args.output / "feature_selection_frequency.csv", index=False)
    stable = frequency.loc[frequency["selection_frequency"] >= float(cfg["demo_runtime"]["stability_threshold"]), "feature"].tolist()
    if len(stable) < 3:
        stable = frequency.head(3)["feature"].tolist()
    pd.DataFrame({"feature": stable}).to_csv(args.output / "final_selected_features.csv", index=False)

    x_dev, x_val, retained = fit_preprocess(development, validation if not validation.empty else development, features, cfg)
    stable = [feature for feature in stable if feature in retained]
    final_model = make_model(cfg, 42)
    final_model.fit(x_dev[stable], development["_target"])
    shap_values = final_model.get_feature_importance(Pool(x_dev[stable]), type="ShapValues")[:, :-1]
    pd.DataFrame({"feature": stable, "mean_abs_tree_shap": np.abs(shap_values).mean(axis=0)}).sort_values("mean_abs_tree_shap", ascending=False).to_csv(args.output / "final_tree_shap_importance.csv", index=False)
    if not validation.empty and validation["_target"].nunique() == 2:
        probability = final_model.predict_proba(x_val[stable])[:, 1]
        pd.DataFrame([{"n": len(validation), "auroc": roc_auc_score(validation["_target"], probability), "average_precision": average_precision_score(validation["_target"], probability)}]).to_csv(args.output / "validation_metrics.csv", index=False)

    metadata = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version, "platform": platform.platform(), "config": cfg, "input_columns": list(frame.columns), "note": "No row-level data or predictions are emitted by this reference workflow."}
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Completed. Aggregate outputs written to {args.output}")


if __name__ == "__main__":
    main()
