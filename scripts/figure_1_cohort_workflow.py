"""Figure 1. Cohort design and machine-learning development framework.

Uses aggregate cohort counts only. Output is labelled as a demonstration, not
as the manuscript figure.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic Figure 1 demonstration")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.input)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.0, 1.35]})

    colors = {"CNSI": "#d95f02", "Non-CNSI": "#1b9e77", "PI": "#7570b3"}
    for cohort, block in table.groupby("cohort", sort=False):
        left.barh(cohort, block["n"].sum(), color="#f0f0f0", edgecolor="white")
        running = 0
        for _, row in block.iterrows():
            left.barh(cohort, row.n, left=running, color=colors[row.group], edgecolor="white", label=row.group)
            left.text(running + row.n / 2, cohort, str(row.n), ha="center", va="center", fontsize=8)
            running += row.n
    handles, labels = left.get_legend_handles_labels()
    left.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(), frameon=False, fontsize=8)
    left.set(title="A. Aggregate cohort composition", xlabel="Participants (aggregate count)")

    steps = ["Dataset partitioning", "Nested CV feature selection", "Model benchmarking", "Hyperparameter tuning", "Model selection", "Model refitting", "Internal test evaluation", "Independent external validation"]
    for i, step in enumerate(steps):
        x, y = (i % 4) * 0.245 + 0.02, 0.67 - (i // 4) * 0.38
        right.text(x + 0.105, y + 0.10, str(i + 1), ha="center", va="center", color="white", weight="bold", bbox={"boxstyle": "circle", "fc": "#386cb0", "ec": "none"})
        right.text(x + 0.105, y - 0.03, step, ha="center", va="center", fontsize=8, wrap=True)
        if i % 4 < 3:
            right.annotate("", xy=(x + 0.24, y + 0.10), xytext=(x + 0.19, y + 0.10), arrowprops={"arrowstyle": "->", "color": "0.45"})
    right.set(title="B. Manuscript workflow", xlim=(0, 1), ylim=(0, 1))
    right.axis("off")
    fig.suptitle("Figure 1 demonstration — aggregate counts and public workflow only", weight="bold")
    fig.tight_layout()
    fig.savefig(args.output, dpi=240, bbox_inches="tight")


if __name__ == "__main__":
    main()
