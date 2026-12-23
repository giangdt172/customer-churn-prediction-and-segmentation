# Customer Churn Prediction & Segmentation for a Digital Bank

End-to-end **Intro to Business Analytics** solution covering all 8 project modules (`Business_Analytics_Project_Announcement.pdf`): label-free behavioral simulation, training-only Value-at-Risk EDA, cleaning, feature engineering, 18-candidate churn classification with Platt calibration & TreeSHAP explainability, K-Means + Ward clustering with A/B/C/D ablation & 4 actionable personas, a CLV-weighted budget frontier, a FastAPI v2.1 + 6-page Streamlit workbench, four-pillar monitoring, 4 executed walkthrough notebooks, and dynamically generated PDF/PPTX deliverables.

## Repository Layout

```text
.
├── notebooks/                           # Executed analysis & presentation walkthroughs (open on GitHub!)
│   ├── 01_data_generation_cleaning_eda.ipynb
│   ├── 02_feature_engineering_and_classification.ipynb
│   ├── 03_segmentation_and_retention_policy.ipynb
│   └── 04_model_monitoring_and_governance.ipynb
├── src/                                 # Clean, modular production codebase (Modules 1–8)
│   ├── common.py                        # Shared paths, constants, CLV proxy, risk tiers, IO helpers
│   ├── business_understanding_data_generation/
│   ├── exploratory_data_analysis/
│   ├── data_cleaning/
│   ├── feature_engineering/
│   ├── model_development/               # modeling.py, segments.py, policy.py
│   ├── model_deployment/                # FastAPI service.py & 6-page Streamlit dashboard.py
│   ├── model_monitoring/                # 4-pillar monitoring.py & batch.py CLI
│   └── reporting_presentation/          # Dynamic PDF & PPTX generator
├── data/raw/                            # Original Kaggle snapshot (generated/processed stay gitignored)
├── artifacts/                           # Frozen model bundles, splits, feature sets, feature-only demo data
├── reports/                             # Verified CSV/JSON metrics, charts & secondary split (seed 2029)
├── deliverables/                        # Project_Report.pdf (13 pages) & Project_Presentation.pptx (13 slides)
├── docs/                                # DATA_DICTIONARY, PIPELINE, PLAN, RESULTS, DEPLOYMENT, STREAMLIT
├── tests/                               # 19 pytest regression, validity & API integration tests
├── config/project.json                  # Centralized parameters & scenario assumptions
├── run_all.py                           # Reproducible end-to-end pipeline (~28s)
├── launch_demo.py                       # Start FastAPI + Streamlit together locally
├── Dockerfile & Dockerfile.dashboard    # Python 3.12 deployment containers
└── render.yaml                          # Render multi-service blueprint
```

## Quick Start

```bash
# 1. Install dependencies (Python 3.12 recommended)
python -m pip install -r requirements.txt -r requirements-dashboard.txt
# Optional for executing notebooks:
python -m pip install -r requirements-notebooks.txt

# 2. Launch the interactive demo (FastAPI + 6-page Streamlit workbench)
python launch_demo.py
# -> Streamlit Workbench : http://127.0.0.1:8501
# -> FastAPI Swagger Docs: http://127.0.0.1:8000/docs

# 3. Reproduce pipeline, secondary check, deliverables, and tests
python run_all.py
python reproduce_secondary.py
python make_deliverables.py
python -m pytest -v
python smoke_http.py
```

## Key Verified Results (Primary Split, Seed 2027)

- **Business KPIs:** Churn **20.37%** (`10,000` profiles); **Balance-at-Risk = 185.6M (24.3%)**; **Germany** accounts for 25.2% of customers but **51.9% of Balance-at-Risk**.
- **Static domain engineering:** Adding 5 deterministic banking ratios (`static_engineered`) boosts Logistic Regression test ROC-AUC **0.7709 → 0.8449 (+7.4 pts)** and F1 **0.4965 → 0.5894 (+9.3 pts)**, and Random Forest F1 **0.6177 → 0.6387**.
- **Selected classifier:** `XGBoost_static` (val F1 **0.6508**; test F1 **0.6361**, ROC-AUC **0.8702**, AP **0.7179**, calibrated Brier **0.0992**, ECE **0.0120**, **top-decile lift 4.18×**).
- **Segmentation:** Behavioral RFM K-Means optimal **k = 2** (ARI **0.992**); Actionable 2×2 Balance × Engagement K-Means **k = 4** (`Affluent Dormant Savers`, `Affluent Active Savers`, `Passive Multi-Product`, `Engaged Digital Core`) + Ward surrogate + A/B/C/D ablation (`C` test churn separation **0.0381** vs `D` **0.0112**).
- **CLV-weighted retention policy (budget = 3,000, q = 20%):** `clv_value_budget` delivers **40,866** expected net CLV (**1,362% ROI**, **3.87M** balance saved) vs `risk_budget` **37,718** (**1,257% ROI**, **3.42M** saved).
- **Monitoring:** 3 normal replay batches trigger 0 alerts; both controlled stress shifts (`controlled_shift` score PSI **1.410**, `engagement_friction_shift` cluster TV **0.206**) trigger review alerts.

## Documentation & Caveats

- [`docs/PROJECT_GUIDE_VI.md`](docs/PROJECT_GUIDE_VI.md) *(cẩm nang giải thích chi tiết bằng tiếng Việt)* · [`docs/RESULTS.md`](docs/RESULTS.md) · [`docs/PIPELINE.md`](docs/PIPELINE.md) · [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) · [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) · [`docs/STREAMLIT.md`](docs/STREAMLIT.md) · [`docs/PLAN.md`](docs/PLAN.md)
- Original Kaggle churn labels lack event timestamps (retrospective proxy, not verified next-quarter outcomes). Behavioral histories are label-free simulations, and CLV/cost/response rates (`q`) are explicit scenario assumptions.
- Cloud live links (Render / Streamlit Community Cloud) require separate publication outside this local workspace; see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for the step-by-step guide and 5-minute demo script.
