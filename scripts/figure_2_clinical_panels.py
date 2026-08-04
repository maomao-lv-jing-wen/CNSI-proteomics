"""Figure 2. Clinical CNSI-versus-non-CNSI panels (synthetic demonstration)."""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from figure_utils import catboost_binary, draw_confusion, draw_pr, draw_roc, shap_importance, style_curve_axis


def split_data(frame: pd.DataFrame, split: str):
    subset = frame.query("split == @split and condition != 'PI'").copy()
    return subset, (subset["condition"] == "CNSI").astype(int).to_numpy()


def suite(seed: int = 42):
    return {
        "CatBoost": catboost_binary(seed),
        "Random forest": RandomForestClassifier(n_estimators=180, random_state=seed, n_jobs=1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=180, random_state=seed, n_jobs=1),
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic Figure 2 demonstration")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    clinical = [c for c in data if c.startswith("clin_")]
    blood = [c for c in clinical if "CSF" not in c]
    train, y_train = split_data(data, "train")
    test, y_test = split_data(data, "test")
    valid, y_valid = split_data(data, "validation")
    x_train, x_test, x_valid = train[clinical], test[clinical], valid[clinical]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    cat = catboost_binary().fit(x_train, y_train)
    importance = shap_importance(cat, x_train, clinical)
    order = np.argsort(importance)[::-1]
    ks, means, sds = [], [], []
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    for k in range(1, len(clinical) + 1):
        scores = []
        selected = [clinical[i] for i in order[:k]]
        for fold, (a, b) in enumerate(cv.split(x_train, y_train)):
            model = catboost_binary(100 + fold).fit(x_train.iloc[a][selected], y_train[a])
            scores.append(roc_auc_score(y_train[b], model.predict_proba(x_train.iloc[b][selected])[:, 1]))
        ks.append(k); means.append(np.mean(scores)); sds.append(np.std(scores))

    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    ax = axes[0, 0]
    ax.plot(ks, means, color="#d73027", marker="o")
    ax.fill_between(ks, np.array(means)-np.array(sds), np.array(means)+np.array(sds), color="#d73027", alpha=.18)
    ax.set(title="A. SHAP-ranked cumulative AUROC", xlabel="Top-ranked clinical features", ylabel="5-fold CV AUROC", ylim=(0.45, 1.02))

    fitted = {}
    for name, model in suite().items():
        fitted[name] = model.fit(x_train, y_train)
        draw_roc(axes[0, 1], y_train, fitted[name].predict_proba(x_train)[:, 1], name)
        draw_roc(axes[0, 2], y_test, fitted[name].predict_proba(x_test)[:, 1], name)
        draw_pr(axes[1, 0], y_test, fitted[name].predict_proba(x_test)[:, 1], name)
    style_curve_axis(axes[0, 1], "False-positive rate", "True-positive rate", "B. Training ROC curves")
    style_curve_axis(axes[0, 2], "False-positive rate", "True-positive rate", "C. Internal-test ROC curves")
    axes[1, 0].set(title="D. Internal-test PR curves", xlabel="Recall", ylabel="Precision", xlim=(-.02, 1.02), ylim=(-.02, 1.02)); axes[1, 0].legend(fontsize=7, frameon=False)

    blood_model = catboost_binary(8).fit(train[blood], y_train)
    draw_roc(axes[1, 1], y_test, fitted["CatBoost"].predict_proba(x_test)[:, 1], "CSF-inclusive")
    draw_roc(axes[1, 1], y_test, blood_model.predict_proba(test[blood])[:, 1], "Blood-only")
    style_curve_axis(axes[1, 1], "False-positive rate", "True-positive rate", "E. Clinical-panel comparison")

    train_auc = [roc_auc_score(y_train, x_train[c]) for c in clinical]
    test_auc = [roc_auc_score(y_test, x_test[c]) for c in clinical]
    axes[1, 2].scatter(train_auc, test_auc, color="#7570b3")
    axes[1, 2].plot([0, 1], [0, 1], "--", color="0.6")
    axes[1, 2].set(title="F. Single-feature AUROC", xlabel="Training AUROC", ylabel="Test AUROC", xlim=(0, 1), ylim=(0, 1))

    draw_roc(axes[2, 0], y_valid, fitted["CatBoost"].predict_proba(x_valid)[:, 1], "CSF-inclusive")
    draw_roc(axes[2, 0], y_valid, blood_model.predict_proba(valid[blood])[:, 1], "Blood-only")
    style_curve_axis(axes[2, 0], "False-positive rate", "True-positive rate", "G. External-validation ROC")
    test_pred = (fitted["CatBoost"].predict_proba(x_test)[:, 1] >= .5).astype(int)
    val_pred = (fitted["CatBoost"].predict_proba(x_valid)[:, 1] >= .5).astype(int)
    draw_confusion(axes[2, 1], y_test, test_pred, [0, 1], "H. Internal-test confusion matrix")
    draw_confusion(axes[2, 2], y_valid, val_pred, [0, 1], "I. External-validation confusion matrix")
    for ax in axes[2, 1:]: ax.set_xticklabels(["non-CNSI", "CNSI"], rotation=35, ha="right", fontsize=7); ax.set_yticklabels(["non-CNSI", "CNSI"], fontsize=7)
    fig.suptitle("Figure 2 demonstration — fully synthetic clinical input", weight="bold")
    fig.tight_layout()
    fig.savefig(args.output, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
