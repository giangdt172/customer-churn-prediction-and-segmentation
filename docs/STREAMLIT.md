# Streamlit Workbench — Module 6

## Local Start

```bash
python launch_demo.py
```

- **Streamlit Workbench:** `http://127.0.0.1:8501`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Custom ports:** `python launch_demo.py --api-port 8002 --dashboard-port 8502`

The dashboard is a lightweight HTTP client (`requirements-dashboard.txt`: `streamlit`, `pandas`, `requests`) and never loads raw data, labels, or fitted pickle models directly.

## 6 Workbench Views & API Backing

| View | Backing Endpoints | What It Shows for the Project Rubric |
|---|---|---|
| **Executive Overview** | `/health`, `/overview`, `/explain`, `/eda` | Business KPIs (Churn 20.37%, Balance-at-Risk 24.3%), Value-at-Risk by Market (Germany = 51.9%), Top-Decile Lift (4.18×), Confusion Matrix, and full 18-model benchmark |
| **Bank-Staff Lookup & What-If** | `/customers/directory`, `/predict/{id}`, `POST /predict` | Filterable held-out customer directory (by Country / Risk Tier / Persona), Customer Profile Card, Risk Score & Tier, **Top-3 TreeSHAP Drivers**, Retention Playbook, and live What-If scoring for new profiles |
| **Explainability & Fairness** | `/explain`, `/fairness` | Global TreeSHAP vs Permutation Importance, raw vs Platt-calibrated reliability (Brier/ECE), and subgroup fairness audit across Country, Gender & Age Band |
| **Segmentation & Personas** | `/segments`, `/segments/comparison`, `/segments/matrix` | 4 actionable 2×2 Balance × Engagement personas, **Risk Tier × Persona Action Matrix**, A/B/C/D permutation ablation, Behavioral K-Means, and Ward hierarchical surrogate |
| **Campaign & Budget Frontier** | `/campaign?value_mode=clv\|uniform`, `/policy/frontier` | Toggle CLV-weighted vs uniform valuation, Budget Frontier ROI & Net Value curves, persona contact mix, target queue, and CSV export |
| **Monitoring & Governance** | `/monitoring` | Four-pillar replay table (3 normal batches + 2 controlled stress shifts), feature drift alerts, persona share shifts, and explicit Retraining Trigger & Governance Policy table |

## Runtime Verification Status
- **Verified locally:** All 6 pages executed cleanly via `streamlit.testing.v1.AppTest` against a live loopback FastAPI server (zero exceptions, zero deprecation warnings, zero PyArrow serialization errors).
- **Target security:** Observed `churn` labels are strictly excluded from `/customers/directory`, `/predict`, and `/campaign`.
