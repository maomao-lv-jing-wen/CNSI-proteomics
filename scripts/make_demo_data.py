"""Generate a non-study matrix for installation and workflow checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260804)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rows = []
    for cohort, n in [("discovery", 80), ("validation", 40)]:
        labels = np.array(["CNSI"] * (n // 2) + ["non-CNSI"] * (n - n // 2))
        rng.shuffle(labels)
        values = rng.normal(8.0, 0.8, size=(n, 20))
        signal = (labels == "CNSI").astype(float)
        values[:, :5] += signal[:, None] * 0.8
        frame = pd.DataFrame(values, columns=[f"protein_{i:02d}" for i in range(1, 21)])
        frame.insert(0, "label", labels)
        frame.insert(0, "cohort", cohort)
        frame.insert(0, "sample_id", [f"SIM-{cohort[:3].upper()}-{i:03d}" for i in range(1, n + 1)])
        # Mimic a modest amount of missingness without using any study values.
        mask = rng.random(frame.iloc[:, 3:].shape) < 0.03
        frame.iloc[:, 3:] = frame.iloc[:, 3:].mask(mask)
        rows.append(frame)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(args.output, index=False)
    print(f"Wrote simulated data to {args.output}")


if __name__ == "__main__":
    main()

