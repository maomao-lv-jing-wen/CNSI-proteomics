"""Shared utilities for the synthetic manuscript-figure demonstrations."""
from __future__ import annotations

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve


def catboost_binary(seed: int = 42) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=160, depth=4, learning_rate=0.05, loss_function="Logloss",
        eval_metric="AUC", random_seed=seed, verbose=False, allow_writing_files=False,
    )


def catboost_multiclass(seed: int = 42) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=180, depth=5, learning_rate=0.05, loss_function="MultiClassOneVsAll",
        random_seed=seed, verbose=False, allow_writing_files=False,
    )


def shap_importance(model: CatBoostClassifier, x, feature_names: list[str]) -> np.ndarray:
    values = model.get_feature_importance(Pool(x, feature_names=feature_names), type="ShapValues")
    values = np.asarray(values)
    if values.ndim == 2:
        return np.abs(values[:, :-1]).mean(axis=0)
    # CatBoost multiclass shape: samples x classes x (features + expected value).
    return np.abs(values[..., :-1]).mean(axis=(0, 1))


def draw_roc(ax, y_true, scores, label: str, color=None) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    value = roc_auc_score(y_true, scores)
    ax.plot(fpr, tpr, lw=1.8, label=f"{label} (AUC={value:.2f})", color=color)
    return value


def draw_pr(ax, y_true, scores, label: str, color=None) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    value = auc(recall, precision)
    ax.plot(recall, precision, lw=1.8, label=f"{label} (AP={value:.2f})", color=color)
    return value


def style_curve_axis(ax, xlab: str, ylab: str, title: str) -> None:
    ax.plot([0, 1], [0, 1], "--", color="0.7", lw=1)
    ax.set(xlabel=xlab, ylabel=ylab, title=title, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.legend(fontsize=7, frameon=False, loc="lower right")


def draw_confusion(ax, y_true, y_pred, labels: list[str], title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    image = ax.imshow(cm, cmap="Blues")
    ax.set(title=title, xlabel="Predicted", ylabel="Observed", xticks=range(len(labels)), yticks=range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    return image
