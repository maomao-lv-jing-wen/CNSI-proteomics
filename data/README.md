# Data boundary

This directory intentionally contains no participant-level study data.

- `example/` contains small, explicitly synthetic CSV files for installation checks and main-figure code demonstrations. The only non-simulated file is the manuscript-level aggregate cohort-count table for Figure 1; it contains no individual-level information.
- Do not commit raw spectra, patient-level clinical metadata, dates, free text, direct identifiers, or real sample identifiers.
- Keep any governed study matrix outside the repository (for example, in `data/private/`, which is ignored by Git).

The workflow expects a processed, de-identified CSV with the schema described in the repository README.
