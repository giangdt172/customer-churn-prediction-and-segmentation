# Results — Upgraded Intro to Business Analytics Release

Original Kaggle `churn` label; primary stratified split seed **2027** (`6,000 train / 1,000 calibration / 1,500 validation / 1,500 test`); generator seed **42**. Source dataset has no timestamps, so next-quarter timing is a modeling assumption rather than an observed longitudinal horizon.

| Module | Verified result | Evidence |
|---|---|---|
| 1 | 10,000 profiles, 120,000 label-free monthly records (14 behavioral fields); churn **20.37%**; balance-at-risk **185.6M (24.3%)**; mean CLV proxy **990.4** units; all realism checks passed | `reports/week01/` |
| 2 | Training-only EDA (`n=6,000`); Germany has 25.2% of customers, **32.23%** churn, and **51.9%** of balance-at-risk; 3 cohort interaction heatmaps & product paradox quantified | `reports/week02/` |
| 3 | 0 duplicates, 0 quarantines; **3,617** legitimate zero balances retained; full accounting bounds verified on new columns | `reports/week03/` |
| 4 | 34 temporal/RFM/friction features + 5 deterministic static banking ratios; 12 temporal selected by training-only MI & correlation screening (`\|r\| <= 0.92`) | `reports/week04/` |
| 5A | 18 candidates evaluated; **`XGBoost_static`** selected by validation F1 (**0.6508**); held-out test F1 **0.6361**, ROC-AUC **0.8702**, AP **0.7179**, calibrated Brier **0.0992**, ECE **0.0120**, top-decile lift **4.18×** | `reports/selection.json`, `test_models.csv`, `decile_lift.csv`, `calibration_summary.json` |
| 5B | Behavioral RFM K-Means **k=2** (val silhouette **0.281**, ARI **0.992**); Actionable 2×2 **k=4** personas (min test share **17.8%**); Ward surrogate (val sil **0.075**); A/B/C/D ablation (`C` churn sep **0.0381** vs `D` **0.0112**); Risk × Persona matrix | `reports/segmentation.json`, `cluster_ablation.csv`, `segment_integration.csv`, `risk_persona_matrix.csv` |
| Policy | At budget **3,000**, `q=20%`: `clv_value_budget` achieves **40,866** net CLV (**1,362% ROI**, **3.87M** balance saved) vs `risk_budget` **37,718** (**1,257% ROI**, **3.42M** saved); uniform scenario net **16,300** | `reports/policy_results.csv`, `policy_heterogeneous.csv`, `budget_frontier.csv` |
| 6 | FastAPI v2.0 loopback HTTP checks passed (GET + `POST /predict` + 404/422); **all 6 Streamlit pages verified at runtime via `AppTest`** | `reports/http_smoke.json` |
| 7 | 3 normal replay batches: 0 alerts, score PSI 0.014–0.025, cluster TV 0.008–0.029; 2 stress shifts (`controlled_shift` score PSI **1.410**, `engagement_friction_shift` cluster TV **0.206**) both trigger review | `reports/monitoring_summary.csv`, `cluster_monitoring.csv` |
| 8 | Dynamic **13-page PDF** report and **13-slide PPTX** deck generated purely from `reports/` | `deliverables/` |

## Classification Highlights

- **Primary winner (`XGBoost_static`, validation threshold `0.2939`):** TP **201**, FP **125**, FN **105**, TN **1,069**; Precision **61.66%**, Recall **65.69%**, F1 **0.6361**, ROC-AUC **0.8702**, AP **0.7179**, Brier **0.0992**, ECE **0.0120**.
- **Value of static domain engineering (`static_engineered`):** Adding 5 label-free banking ratios jumped Logistic Regression test AUC **0.7709 → 0.8449** (+7.4 pts) and F1 **0.4965 → 0.5894** (+9.3 pts), and Random Forest F1 **0.6177 → 0.6387**.
- **Secondary split robustness (`seed 2029`):** Independently selects **`RandomForest_static`** (val F1 **0.6533**; test F1 **0.6176**, AUC **0.8500**). Static domain engineering reproduces cleanly (`LR` test AUC **0.7682 → 0.8311**; `RF` test F1 **0.6176 → 0.6340**).
- **Explainability (global TreeSHAP & permutation importance):** Top drivers are `age` (mean |SHAP| **0.850**), `products_number` (**0.754**), `active_member` (**0.432**), `country` (**0.251**), `gender` (**0.240**), and `balance` (**0.228**).
- **Fairness audit:** Flag rates track observed churn differences (`Germany` 39.6% vs `France` 15.4%; `Female` 27.8% vs `Male` 16.4%; ages 49–59 78.7%). Regulatory review is required before live automated use.

## Actionable Personas (Label-Free 2×2 Balance × Engagement Matrix)

| Persona | Test n | Share | Churn % | Lift | Balance-at-Risk |
|---|---:|---:|---:|---:|---:|
| Affluent Dormant Savers | 289 | 19.3% | **29.76%** | **1.46×** | 7.19M |
| Affluent Active Savers | 467 | 31.1% | **26.98%** | **1.32×** | 11.75M |
| Passive Multi-Product | 267 | 17.8% | **14.98%** | **0.73×** | 3.23M |
| Engaged Digital Core | 477 | 31.8% | **11.32%** | **0.55×** | 4.54M |

The two affluent segments comprise **50.4%** of test customers yet account for **69.3%** of churners and **70.9%** of deposit balance-at-risk.

## Verification & Remaining Gates

- `python run_all.py`: **PASS** (~28.5s)
- `python reproduce_secondary.py`: **PASS** (primary artifacts unchanged)
- `python make_deliverables.py`: **PASS** (13-page PDF, 13-slide PPTX)
- `python -m pytest -v`: **18 passed, 0 failed**
- `python smoke_http.py`: **PASS** (all GET/POST/404/422 routes)
- Streamlit `AppTest`: **All 6 pages PASS** with zero exceptions
- **Open external gates:** Public cloud deployment URL (Render / Streamlit Community Cloud), dataset license check, instructor confirmation of retrospective churn proxy, and live/recorded demo video.
