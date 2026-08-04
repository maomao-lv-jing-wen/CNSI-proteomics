"""Create deterministic synthetic inputs for the five public main-figure demos.

The generated values are simulated and are not derived from the CNSI study.
"""
from __future__ import annotations

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


PROTEINS = ["ACAN", "CLSTN1", "TNXB", "TBK1", "PDE5A", "TARDBP"] + [f"protein_{i:02d}" for i in range(1, 31)]
CLINICAL = ["clin_CSF_MTP", "clin_CSF_WBC", "clin_CSF_PMN_MN", "clin_Blood_NLR", "clin_Blood_GLU", "clin_Blood_CRP"]


def make_binary(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    plan = [("train", "CNSI", 80), ("train", "non_CNSI", 50), ("test", "CNSI", 35), ("test", "non_CNSI", 25), ("validation", "CNSI", 35), ("validation", "non_CNSI", 25), ("test", "PI", 35)]
    for split, condition, n in plan:
        direction = {"CNSI": 1.0, "non_CNSI": -0.45, "PI": 0.10}[condition]
        for _ in range(n):
            row = {"split": split, "condition": condition}
            for i, name in enumerate(CLINICAL):
                row[name] = rng.normal(direction * (1.25 if i < 3 else 0.45), 0.9)
            for i, name in enumerate(PROTEINS):
                effect = direction * (1.05 if i < 12 else 0.20)
                row[name] = rng.normal(effect, 1.0)
            rows.append(row)
    return pd.DataFrame(rows)


def make_multiclass(rng: np.random.Generator) -> pd.DataFrame:
    classes = ["BM", "VM", "FM", "TBM", "NS", "AE"]
    rows = []
    for split, n_each in [("train", 28), ("test", 12), ("validation", 12)]:
        for class_index, label in enumerate(classes):
            for _ in range(n_each):
                row = {"split": split, "subtype": label}
                for i, name in enumerate(PROTEINS):
                    signal = 1.20 if i % len(classes) == class_index else -0.15
                    row[name] = rng.normal(signal, 0.85)
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data/example")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260804)
    make_binary(rng).to_csv(out / "figure_demo_binary.csv", index=False)
    make_multiclass(rng).to_csv(out / "figure_demo_multiclass.csv", index=False)
    pd.DataFrame({
        "pathway": ["Innate immunity", "Complement/coagulation", "Cell adhesion", "Proteolysis", "Oxidative stress", "Neuronal signaling"],
        "up_score": [5.2, 4.8, 3.6, 3.2, 2.7, 2.1],
        "down_score": [1.4, 2.2, 4.1, 2.5, 3.3, 4.5],
    }).to_csv(out / "figure_demo_enrichment.csv", index=False)
    pd.DataFrame({
        "cohort": ["Discovery", "Discovery", "Validation", "Validation", "Peripheral infection"],
        "group": ["CNSI", "Non-CNSI", "CNSI", "Non-CNSI", "PI"],
        "n": [247, 101, 97, 42, 95],
    }).to_csv(out / "figure1_cohort_counts.csv", index=False)


if __name__ == "__main__":
    main()
