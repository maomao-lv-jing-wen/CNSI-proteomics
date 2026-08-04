"""Figure 4. CNSI-versus-peripheral-infection panels (synthetic demo)."""
from __future__ import annotations

import argparse
from pathlib import Path
import itertools
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from figure_utils import catboost_binary, draw_confusion, draw_roc, shap_importance, style_curve_axis


def differential(frame: pd.DataFrame, a: str, b: str, features: list[str]):
    left, right = frame.query("condition == @a"), frame.query("condition == @b")
    fc = np.array([left[c].mean() - right[c].mean() for c in features])
    p = np.array([ttest_ind(left[c], right[c], equal_var=False).pvalue for c in features])
    return fc, p


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic Figure 4 demonstration")
    parser.add_argument("--input", required=True)
    parser.add_argument("--enrichment", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data, enrichment = pd.read_csv(args.input), pd.read_csv(args.enrichment)
    proteins = [c for c in data if c in {"ACAN", "CLSTN1", "TNXB", "TBK1", "PDE5A", "TARDBP"} or c.startswith("protein_")]
    train = data.query("split == 'train'").copy()
    # PI examples are included in the test split in the synthetic set; combine
    # the non-training PI samples for a held-out PI comparison.
    pi_test = data.query("split == 'test' and condition in ['CNSI', 'PI']").copy()
    y_train = (train.query("condition in ['CNSI', 'PI']").condition == "CNSI").astype(int).to_numpy()
    train_pi = train.query("condition in ['CNSI', 'PI']").copy()
    # Add a deterministic synthetic PI reference to training only for the demo.
    if not (train_pi.condition == "PI").any(): train_pi = pd.concat([train_pi, data.query("split == 'test' and condition == 'PI'").head(20)], ignore_index=True); y_train = (train_pi.condition == "CNSI").astype(int).to_numpy()
    y_test = (pi_test.condition == "CNSI").astype(int).to_numpy()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    fc, p = differential(pd.concat([train_pi, pi_test]), "CNSI", "PI", proteins)
    sig = (np.abs(fc) > .5) & (p < .05)
    axes[0, 0].scatter(fc[~sig], -np.log10(p[~sig]), color="0.7", s=22); axes[0, 0].scatter(fc[sig], -np.log10(p[sig]), color="#d73027", s=28)
    axes[0, 0].set(title="A. CNSI versus PI volcano", xlabel="Synthetic abundance difference", ylabel="−log10 P")

    comparisons = [("CNSI-PI", "CNSI", "PI"), ("CNSI-non-CNSI", "CNSI", "non_CNSI"), ("PI-non-CNSI", "PI", "non_CNSI")]
    sets = {}
    all_data = pd.concat([train_pi, pi_test, data.query("condition == 'non_CNSI'")])
    for name, a, b in comparisons:
        d, pv = differential(all_data, a, b, proteins); sets[name] = set(np.array(proteins)[(d > .25) & (pv < .15)])
    combos, sizes = [], []
    for r in range(1, 4):
        for combo in itertools.combinations(sets, r): combos.append(" ∩ ".join(combo)); sizes.append(len(set.intersection(*(sets[key] for key in combo))))
    axes[0, 1].barh(combos, sizes, color="#7570b3"); axes[0, 1].set(title="B. Upregulated-set overlap", xlabel="Synthetic protein count")

    e = enrichment.sort_values("up_score")
    axes[0, 2].barh(e.pathway, e.up_score, color="#d95f02"); axes[0, 2].set(title="C–D. Pathway summary", xlabel="Synthetic enrichment score")

    full_model = catboost_binary(4).fit(train_pi[proteins], y_train)
    imp = shap_importance(full_model, train_pi[proteins], proteins); ordered = [proteins[i] for i in np.argsort(imp)[::-1]]
    cv = StratifiedKFold(5, shuffle=True, random_state=42); ks, scores = [], []
    for k in range(2, min(29, len(proteins)) + 1, 2):
        fold_scores = []
        for i, (a, b) in enumerate(cv.split(train_pi, y_train)):
            m = catboost_binary(30+i).fit(train_pi.iloc[a][ordered[:k]], y_train[a]); fold_scores.append(roc_auc_score(y_train[b], m.predict_proba(train_pi.iloc[b][ordered[:k]])[:, 1]))
        ks.append(k); scores.append(np.mean(fold_scores))
    axes[1, 0].plot(ks, scores, marker="o", color="#d73027"); axes[1, 0].set(title="E. SHAP-ranked cumulative AUROC", xlabel="Top proteins", ylabel="5-fold CV AUROC", ylim=(.4, 1.02))

    m16 = catboost_binary(16).fit(train_pi[ordered[:16]], y_train)
    m28 = catboost_binary(28).fit(train_pi[ordered[:28]], y_train)
    draw_roc(axes[1, 1], y_test, m16.predict_proba(pi_test[ordered[:16]])[:, 1], "16-feature model")
    draw_roc(axes[1, 1], y_test, m28.predict_proba(pi_test[ordered[:28]])[:, 1], "28-feature model")
    style_curve_axis(axes[1, 1], "False-positive rate", "True-positive rate", "F. Internal-test ROC")
    pred = (m28.predict_proba(pi_test[ordered[:28]])[:, 1] >= .5).astype(int)
    draw_confusion(axes[1, 2], y_test, pred, [0, 1], "F. 28-feature confusion matrix")
    axes[1, 2].set_xticklabels(["PI", "CNSI"], rotation=35, ha="right", fontsize=7); axes[1, 2].set_yticklabels(["PI", "CNSI"], fontsize=7)
    fig.suptitle("Figure 4 demonstration — fully synthetic CNSI-versus-PI input", weight="bold")
    fig.tight_layout(); fig.savefig(args.output, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
