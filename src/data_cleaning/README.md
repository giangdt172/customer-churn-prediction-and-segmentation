# Module 3 — Data Cleaning

- **Script:** `run.py` (`python -m src.data_cleaning.run`)
- **Walkthrough notebook:** `notebooks/01_data_generation_cleaning_eda.ipynb`
- **What it does:** Validates schema ranges, quarantines invalid keys/labels, enforces accounting identities (`mobile + atm + branch == txn_count`, `failed_transactions <= txn_count`, `auto_debit_txns <= txn_count`, `unresolved_complaints <= complaints <= support_calls`, `failed_logins >= 0`), retains legitimate zero balances, and exports before/after audits (`reports/week03/`).
