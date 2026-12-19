# Data dictionary

## Source customer snapshot

| Field | Type | Unit | Valid domain / role |
|---|---|---|---|
| `customer_id` | integer | identifier | positive, unique; join only |
| `credit_score` | integer | score | 300–850 (project rule) |
| `age` | integer | years | 18–100 |
| `tenure` | integer | years | 0–10 |
| `balance` | float | source monetary unit | nonnegative |
| `products_number` | integer | products | 1–4 |
| `credit_card` | integer | flag | 0 or 1 |
| `active_member` | integer | flag | 0 or 1 |
| `estimated_salary` | float | source monetary unit | nonnegative |
| `country` | string | category | France, Germany, Spain |
| `gender` | string | category | Female, Male (source coding only) |
| `churn` | integer | label | 0 or 1; never generator input |

## Static domain-engineered features (`static_engineered`, row-wise, label-free)

| Field | Type | Computation / assumption |
|---|---|---|
| `balance_to_salary_ratio` | float | `balance / (max(estimated_salary, 0) + 1)` |
| `balance_per_product` | float | `balance / max(products_number, 1)` |
| `is_zero_balance_static` | flag | `1.0` if source `balance == 0` else `0.0` |
| `tenure_to_age_ratio` | float | `tenure / max(age, 18)` |
| `is_high_product_count` | flag | `1.0` if `products_number >= 3` else `0.0` |

## Synthetic customer-month panel (14 behavioral fields, label-free)

| Field | Type | Unit | Valid range | Generation / assumption |
|---|---|---|---|---|
| `customer_id` | int | identifier | eligible ID | Copied key; not numeric predictor |
| `month` | int | relative period | -11 to 0 | Twelve 30-day simulated periods before cutoff |
| `txn_count` | int | transactions/period | ≥ 0 | Negative binomial; engagement × finance × season |
| `txn_value` | float | simulated units/period | ≥ 0 | Count × salary-related lognormal ticket × monthly noise |
| `app_logins` | int | logins/period | ≥ 0 | Negative binomial; engagement × digital affinity |
| `failed_logins` | int | attempts/period | ≥ 0 | Binomial(`app_logins + 2`, `clip(0.02 + 0.18 × friction)`) |
| `complaints` | int | complaints/period | ≥ 0 | Poisson rate driven by friction and failed transactions |
| `unresolved_complaints` | int | complaints/period | `0..complaints` | Binomial(`complaints`, `clip(0.10 + 0.45 × friction)`) |
| `support_calls` | int | calls/period | `≥ complaints` | Complaints plus independent friction-dependent Poisson count |
| `failed_transactions` | int | attempts/period | `0..txn_count` | Binomial with friction-dependent rate |
| `auto_debit_txns` | int | transactions/period | `0..txn_count` | Binomial(`txn_count`, `clip(0.12 + 0.08 × products)`) |
| `mobile_txns` | int | transactions/period | `0..txn_count` | Binomial allocation using evolving channel preference |
| `atm_txns` | int | transactions/period | `0..remaining` | Conditional binomial after mobile allocation |
| `branch_txns` | int | transactions/period | `0..txn_count` | Residual; `mobile + atm + branch == txn_count` |
| `monthly_balance` | float | simulated units | ≥ 0 | Nonnegative mean-reverting balance around static anchor |
| `last_txn_day` | int | day in period | 0–30 | 0 if no transactions; max uniform simulated day otherwise |

## Derived behavioral features (Module 4 — 34 total)

Complete 12-month history required; otherwise all temporal features remain missing and training-fitted imputation handles them.

- **Engagement & balance dynamics (18 features):** `*_mean_3m`, `*_mean_6m`, `*_last`, `*_std_6m`, `*_slope_6m`, `*_change_3m` for `txn`, `login`, and `balance`.
- **Friction & service quality (8 features):** `complaints_6m`, `support_calls_6m`, `failed_transactions_6m`, `txn_failure_rate_6m`, `failed_logins_6m`, `login_failure_rate_6m`, `unresolved_complaints_6m`, `unresolved_complaint_ratio_6m`.
- **RFM & channel habits (8 features):** `rfm_frequency_3m`, `rfm_monetary_3m`, `rfm_recency` (0–361 censored), `mobile_share_3m`, `atm_share_3m`, `branch_share_3m`, `auto_debit_share_3m`, `zero_balance`.
- **Total derived temporal features:** `18 + 8 + 8 = 34`.

## CLV Proxy (scenario assumption, never uses churn)

`clv_proxy = clip(120 + 0.008 × balance + 45 × products_number + 0.02 × (4 × rfm_monetary_3m), 100, 2500)`

Parameters live in `config/project.json` under `clv_proxy`. This is an illustrative annual value proxy for demonstrating heterogeneous retention budgeting, not audited banking revenue.
