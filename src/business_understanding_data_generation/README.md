# Module 1 — Business Understanding & Data Generation

- **Script:** `run.py` (`python -m src.business_understanding_data_generation.run`)
- **Walkthrough notebook:** `notebooks/01_data_generation_cleaning_eda.ipynb`
- **What it does:** Defines business KPIs (observed churn, Balance-at-Risk, illustrative CLV proxy), generates 12 relative months (`-11..0`, 14 behavioral columns) using a strict label-free allowlist (`customer_id`, `active_member`, `products_number`, `balance`, `estimated_salary`), and runs a 7/7 automated accounting & realism audit (`reports/week01/`).
