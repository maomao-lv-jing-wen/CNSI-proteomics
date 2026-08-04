"""Figure 5. Six-class etiological classification panels (synthetic demo)."""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from figure_utils import catboost_multiclass, draw_confusion, shap_importance


def ovr_roc(ax, y_true: np.ndarray, probabilities: np.ndarray, labels: list[str], title: str) -> None:
    for i, label in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_true == i, probabilities[:, i])
        ax.plot(fpr, tpr, lw=1.3, label=f"{label} ({auc(fpr, tpr):.2f})")
    fpr, tpr, _ = roc_curve(np.eye(len(labels))[y_true].ravel(), probabilities.ravel())
    ax.plot(fpr, tpr, color="black", lw=2, label=f"micro-average ({auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], "--", color="0.7", lw=1)
    ax.set(title=title, xlabel="False-positive rate", ylabel="True-positive rate", xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    ax.legend(fontsize=6, frameon=False, loc="lower right", ncol=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic Figure 5 demonstration")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    features = [c for c in data if c in {"ACAN", "CLSTN1", "TNXB", "TBK1", "PDE5A", "TARDBP"} or c.startswith("protein_")]
    train, test, valid = (data.query("split == @name").copy() for name in ("train", "test", "validation"))
    encoder = LabelEncoder().fit(data.subtype)
    labels = list(encoder.classes_)
    y_train, y_test, y_valid = (encoder.transform(part.subtype) for part in (train, test, valid))
    model = catboost_multiclass(42).fit(train[features], y_train)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(19, 9))

    group_mean = train.assign(subtype=train.subtype).groupby("subtype")[features].mean().T
    variance = group_mean.var(axis=1).sort_values(ascending=False).head(18).index
    heat = axes[0, 0].imshow(group_mean.loc[variance], cmap="coolwarm", aspect="auto")
    axes[0, 0].set(title="A. Subtype-associated feature heat map", xlabel="Disease subtype", ylabel="Synthetic proteins", xticks=range(len(labels)), yticks=range(len(variance)))
    axes[0, 0].set_xticklabels(labels, rotation=35, ha="right", fontsize=7); axes[0, 0].set_yticklabels(variance, fontsize=6)
    fig.colorbar(heat, ax=axes[0, 0], fraction=.046)

    values = np.asarray(model.get_feature_importance(Pool(train[features], feature_names=features), type="ShapValues"))
    overall = shap_importance(model, train[features], features)
    order = np.argsort(overall)[::-1]
    top = order[:12]
    if values.ndim == 3:
        class_values = np.abs(values[..., :-1]).mean(axis=0)[:, top]
    else:
        class_values = np.tile(overall[top] / len(labels), (len(labels), 1))
    bottom = np.zeros(len(top))
    for i, label in enumerate(labels):
        axes[0, 1].bar(range(len(top)), class_values[i], bottom=bottom, label=label)
        bottom += class_values[i]
    axes[0, 1].set(title="B. Class-resolved SHAP contribution", xlabel="Top features", ylabel="Mean |SHAP|")
    axes[0, 1].set_xticks(range(len(top))); axes[0, 1].set_xticklabels([features[i] for i in top], rotation=65, ha="right", fontsize=6); axes[0, 1].legend(fontsize=6, frameon=False, ncol=2)

    ks, scores = [], []
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    for k in range(3, min(25, len(features)) + 1, 2):
        fold = []
        selected = [features[i] for i in order[:k]]
        for seed, (a, b) in enumerate(cv.split(train, y_train)):
            m = catboost_multiclass(100 + seed).fit(train.iloc[a][selected], y_train[a]); p = m.predict_proba(train.iloc[b][selected])
            # Macro one-versus-rest AUC, calculated without exposing study results.
            vals = [auc(*roc_curve(y_train[b] == j, p[:, j])[:2]) for j in range(len(labels))]
            fold.append(np.mean(vals))
        ks.append(k); scores.append(np.mean(fold))
    axes[0, 2].plot(ks, scores, marker="o", color="#d73027")
    axes[0, 2].set(title="B. Cumulative macro-AUROC", xlabel="Top-ranked features", ylabel="5-fold CV macro-AUROC", ylim=(.25, 1.02))
    processes = ["Innate immunity", "Cell adhesion", "Proteolysis", "Neuronal signaling"]
    for i, process in enumerate(processes):
        axes[0, 3].scatter(range(len(labels)), np.full(len(labels), i), s=180 * (group_mean.var(axis=1).mean() + .4), alpha=.65, c=np.arange(len(labels)), cmap="tab10")
    axes[0, 3].set(title="A. Synthetic pathway dot plot", xlabel="Disease subtype", ylabel="Pathway", xticks=range(len(labels)), yticks=range(len(processes)))
    axes[0, 3].set_xticklabels(labels, rotation=35, ha="right", fontsize=7); axes[0, 3].set_yticklabels(processes, fontsize=7)

    p_test, p_valid = model.predict_proba(test[features]), model.predict_proba(valid[features])
    ovr_roc(axes[1, 0], y_test, p_test, labels, "C. Internal-test one-versus-rest ROC")
    draw_confusion(axes[1, 1], y_test, p_test.argmax(axis=1), list(range(len(labels))), "D. Internal-test confusion matrix")
    axes[1, 1].set_xticklabels(labels, rotation=35, ha="right", fontsize=6); axes[1, 1].set_yticklabels(labels, fontsize=6)
    ovr_roc(axes[1, 2], y_valid, p_valid, labels, "E. External-validation one-versus-rest ROC")
    draw_confusion(axes[1, 3], y_valid, p_valid.argmax(axis=1), list(range(len(labels))), "F. External-validation confusion matrix")
    axes[1, 3].set_xticklabels(labels, rotation=35, ha="right", fontsize=6); axes[1, 3].set_yticklabels(labels, fontsize=6)
    fig.suptitle("Figure 5 demonstration — fully synthetic six-class input", weight="bold")
    fig.tight_layout(); fig.savefig(args.output, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
