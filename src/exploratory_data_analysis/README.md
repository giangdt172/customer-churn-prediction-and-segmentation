# Module 2 — Exploratory Data Analysis (Training-Only)

- **Script:** `run.py` (`python -m src.exploratory_data_analysis.run`)
- **Walkthrough notebook:** `notebooks/01_data_generation_cleaning_eda.ipynb`
- **What it does:** Runs strictly on `split == 'train'` (`n = 6,000`) to prevent leakage. Produces distributions, correlations, RFM charts, **Value-at-Risk** (`value_at_risk.csv/.png`), **3 cohort interaction heatmaps** (`interaction_heatmaps.png`), and the **zero-balance / 3–4 product paradox** analysis (`paradox_analysis.csv`) in `reports/week02/`.
