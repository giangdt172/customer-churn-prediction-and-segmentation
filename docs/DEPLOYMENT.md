# Deployment Guide & 5-Minute Live Demo Script

## 1. Local Deployment & Verification (Verified)

```bash
python launch_demo.py
```

- **Streamlit UI:** `http://127.0.0.1:8501`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Loopback HTTP Smoke:** `python smoke_http.py` (verifies all GET/POST/404/422 routes)
- **Batch Monitoring CLI:**
  ```bash
  python monitor_batch.py incoming_features.csv --labels delayed_labels.csv --output reports/incoming_YYYYMMDD
  ```

---

## 2. Cloud Free-Tier Deployment Guide

### Option A — Render Blueprint (Recommended: API + Dashboard)
1. Push this repository to GitHub (ensure `artifacts/` and `reports/` are committed; keep `.venv/`, `data/generated/`, `data/processed/` ignored).
2. In Render Dashboard → **New** → **Blueprint**, connect your GitHub repo. Render reads [`render.yaml`](../render.yaml) and provisions two Docker web services:
   - `bank-churn-api` (`./Dockerfile`, Python 3.12, health check `/health`, `CORS_ORIGINS=*`)
   - `bank-churn-dashboard` (`./Dockerfile.dashboard`, Python 3.12, Streamlit port `8501`)
3. Copy the public HTTPS URL of `bank-churn-api` (no trailing slash, e.g. `https://bank-churn-api.onrender.com`).
4. Set `API_URL` on `bank-churn-dashboard` to that URL and trigger a redeploy.
5. Verify externally: open `<API_URL>/health`, `<API_URL>/docs`, and `<DASHBOARD_URL>`.

### Option B — Render API + Streamlit Community Cloud
1. Deploy `bank-churn-api` on Render using `Dockerfile`.
2. In Streamlit Community Cloud → **New app**, select your repo, branch, and main file `dashboard.py`.
3. Under **Settings → Secrets**, add:
   ```toml
   API_URL = "https://bank-churn-api.onrender.com"
   ```
4. Launch and confirm all 6 pages load without errors.

---

## 3. Suggested 5-Minute Live Class Demo Script

Use this sequence during your final presentation to hit **every rubric item** in `Business_Analytics_Project_Announcement.pdf`:

1. **0:00–0:45 — Executive Overview (Business Problem & Results):**
   Show Observed Churn (`20.37%`), Balance-at-Risk (`185.6M / 24.3%`), **Germany = 51.9% of Balance-at-Risk**, `XGBoost_static` winner (`AUC 0.8702 / F1 0.6361`), Top-Decile Lift (`4.18×`), and point out the `static_engineered` boost on LR (`+7.4` AUC pts) in the 18-model table.
2. **0:45–1:45 — Bank-Staff Lookup & What-If (Branch A + B Integrated):**
   Filter the directory to `Germany` + `High` risk → inspect a customer's Profile Card, Risk Score, **Top-3 TreeSHAP Drivers**, Persona & Playbook. Switch to **Score New Customer / What-If** and simulate a new 50-year-old inactive German customer with 3 products to show live `POST /predict` scoring.
3. **1:45–2:30 — Explainability & Fairness:**
   Show global drivers (`age`, `products_number`, `active_member`, `country`), Platt calibration reliability (`ECE 0.012`), and the subgroup fairness audit across Country, Gender & Age Band.
4. **2:30–3:15 — Segmentation & Personas:**
   Walk through the 4 actionable 2×2 personas (*Affluent Dormant Savers* = `29.8%` churn vs *Engaged Digital Core* = `11.3%`), the **Risk Tier × Persona Action Matrix**, and the **A/B/C/D ablation** tab proving combined clustering beats permutation controls by `3.4×`.
5. **3:15–4:00 — Campaign & Budget Frontier:**
   Toggle between `CLV-Weighted Proxy` and `Uniform Value`, change the sidebar **budget** or **success rate `q`**, show how CLV targeting delivers **+8.3% net CLV (+449K balance saved)** at budget `3,000` despite fewer raw TPs, and click **Export full campaign CSV**.
6. **4:00–4:45 — Monitoring & Governance:**
   Show the 3 stable replay batches vs both controlled stress shifts (`controlled_shift` score PSI `1.410`, `engagement_friction_shift` cluster TV `0.206`) and review the Retraining Trigger & Governance Policy table.
7. **4:45–5:00 — OpenAPI Docs (`/docs`):**
   Briefly flash the Swagger UI to confirm production-ready API schema documentation and validation (`404` / `422`).
