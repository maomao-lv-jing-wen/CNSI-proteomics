"""Figure 3. Plasma-proteomic CNSI-versus-non-CNSI panels (synthetic demo)."""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.metrics import roc_auc_score

from figure_utils import catboost_binary, draw_confusion, draw_pr, draw_roc, style_curve_axis


def binary_split(frame: pd.DataFrame, split: str):
    sub = frame.query("split == @split and condition != 'PI'").copy()
    return sub, (sub.condition == "CNSI").astype(int).to_numpy()


def volcano(ax, train: pd.DataFrame, proteins: list[str]) -> None:
    a, b = train.query("condition == 'CNSI'"), train.query("condition == 'non_CNSI'")
    log_fc = np.array([a[c].mean() - b[c].mean() for c in proteins])
    pvals = np.array([ttest_ind(a[c], b[c], equal_var=False).pvalue for c in proteins])
    sig = (np.abs(log_fc) > .5) & (pvals < .05)
    ax.scatter(log_fc[~sig], -np.log10(pvals[~sig]), color="0.7", s=22)
    ax.scatter(log_fc[sig], -np.log10(pvals[sig]), color="#d73027", s=28)
    for i in np.argsort(np.abs(log_fc))[-4:]: ax.text(log_fc[i], -np.log10(pvals[i]) + .06, proteins[i], fontsize=7)
    ax.axvline(-.5, ls="--", color="0.6", lw=1); ax.axvline(.5, ls="--", color="0.6", lw=1); ax.axhline(-np.log10(.05), ls="--", color="0.6", lw=1)
    ax.set(title="A. Differential proteins", xlabel="Synthetic abundance difference", ylabel="−log10 P")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic Figure 3 demonstration")
    parser.add_argument("--input", required=True)
    parser.add_argument("--enrichment", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data, enrichment = pd.read_csv(args.input), pd.read_csv(args.enrichment)
    proteins = [c for c in data if c in {"ACAN", "CLSTN1", "TNXB", "TBK1", "PDE5A", "TARDBP"} or c.startswith("protein_")]
    blood = [c for c in data if c in {"clin_Blood_NLR", "clin_Blood_GLU", "clin_Blood_CRP"}]
    clinical = [c for c in data if c.startswith("clin_")]
    train, y_train = binary_split(data, "train"); test, y_test = binary_split(data, "test"); valid, y_valid = binary_split(data, "validation")
    panels = {"Prot-Dx-CNSI": proteins, "ProtClin-Dx-CNSI-1": proteins + blood, "ProtClin-Dx-CNSI-2": proteins + clinical}
    fitted = {name: catboost_binary(10+i).fit(train[cols], y_train) for i, (name, cols) in enumerate(panels.items())}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    volcano(axes[0, 0], train, proteins)
    e = enrichment.sort_values("up_score")
    axes[0, 1].barh(e.pathway, e.up_score, color="#d95f02", label="Up")
    axes[0, 1].barh(e.pathway, -e.down_score, color="#1b9e77", label="Down")
    axes[0, 1].set(title="B. Pathway-enrichment summary", xlabel="Synthetic enrichment score"); axes[0, 1].legend(fontsize=7, frameon=False)
    for name, model in fitted.items(): draw_roc(axes[0, 2], y_train, model.predict_proba(train[panels[name]])[:, 1], name)
    style_curve_axis(axes[0, 2], "False-positive rate", "True-positive rate", "C. Training ROC")
    for name, model in fitted.items(): draw_roc(axes[1, 0], y_test, model.predict_proba(test[panels[name]])[:, 1], name)
    style_curve_axis(axes[1, 0], "False-positive rate", "True-positive rate", "D. Internal-test ROC")
    for name, model in fitted.items(): draw_pr(axes[1, 1], y_test, model.predict_proba(test[panels[name]])[:, 1], name)
    axes[1, 1].set(title="E. Internal-test PR", xlabel="Recall", ylabel="Precision", xlim=(-.02, 1.02), ylim=(-.02, 1.02)); axes[1, 1].legend(fontsize=7, frameon=False)
    for i, (name, model) in enumerate(fitted.items()):
        pred = (model.predict_proba(test[panels[name]])[:, 1] >= .5).astype(int)
        draw_confusion(axes[1, 2], y_test, pred, [0, 1], "F. Internal-test confusion matrices" if i == 0 else "")
        break
    axes[1, 2].set_xticklabels(["non-CNSI", "CNSI"], rotation=35, ha="right", fontsize=7); axes[1, 2].set_yticklabels(["non-CNSI", "CNSI"], fontsize=7)
    selected = proteins[:18]
    axes[2, 0].scatter([roc_auc_score(y_train, train[p]) for p in selected], [roc_auc_score(y_test, test[p]) for p in selected], color="#7570b3")
    axes[2, 0].plot([0, 1], [0, 1], "--", color="0.65")
    axes[2, 0].set(title="G. Protein-level AUROC", xlabel="Training AUROC", ylabel="Test AUROC", xlim=(0, 1), ylim=(0, 1))
    memberships = pd.DataFrame({name: panels[name][:16] for name in panels})
    axes[2, 1].axis("off")
    axes[2, 1].text(.03, .92, "H. Selected-feature overlap\n(synthetic demonstration)", weight="bold", transform=axes[2, 1].transAxes)
    for i, (name, values) in enumerate(memberships.items()): axes[2, 1].text(.05, .73-i*.24, f"{name}: {len(set(values))} features", transform=axes[2, 1].transAxes, fontsize=9)
    for name, model in fitted.items(): draw_roc(axes[2, 2], y_valid, model.predict_proba(valid[panels[name]])[:, 1], name)
    style_curve_axis(axes[2, 2], "False-positive rate", "True-positive rate", "I. External-validation ROC")
    fig.suptitle("Figure 3 demonstration — fully synthetic proteomic input", weight="bold")
    fig.tight_layout(); fig.savefig(args.output, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
