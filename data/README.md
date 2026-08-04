# Data boundary

This directory intentionally contains no study data.

- `example/` is reserved for simulated, non-study data generated locally with `scripts/make_demo_data.py`.
- Do not commit raw spectra, patient-level clinical metadata, dates, free text, direct identifiers, or real sample identifiers.
- Keep any governed study matrix outside the repository (for example, in `data/private/`, which is ignored by Git).

The workflow expects a processed, de-identified CSV with the schema described in the repository README.

