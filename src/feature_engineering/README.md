# Module 4 — Feature Engineering & Leakage-Safe Split

- **Scripts:** `features.py` (34 temporal features + 5 deterministic static banking ratios) & `run.py` (`python -m src.feature_engineering.run`)
- **Walkthrough notebook:** `notebooks/02_feature_engineering_and_classification.ipynb`
- **What it does:** Creates the stratified 60/10/15/15 split (`train=6,000 / calibration=1,000 / validation=1,500 / test=1,500`), runs training-only mutual information + correlation screening (`|r| <= 0.92`), and freezes 4 feature sets (`static`: 10, `static_engineered`: 15, `augmented`: 44, `selected`: 22) in `artifacts/feature_sets.json` and `reports/week04/`.
