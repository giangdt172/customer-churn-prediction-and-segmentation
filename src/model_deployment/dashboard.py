"""Streamlit 6-page Business Analytics workbench backed by the FastAPI service."""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Digital Bank | Retention Analytics",
    page_icon="📊",
    layout="wide",
)
def _resolve_api_url() -> str:
    env_url = os.environ.get("API_URL")
    if env_url:
        return env_url.rstrip("/")
    try:
        secret_url = st.secrets.get("API_URL")
        if secret_url:
            return str(secret_url).rstrip("/")
    except Exception:
        pass
    return "http://127.0.0.1:8000"


BASE = _resolve_api_url()


def api_get(path: str, **params) -> dict | list:
    response = requests.get(BASE + path, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict, **params) -> dict:
    response = requests.post(BASE + path, json=payload, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def pct(val: float) -> str:
    return f"{val:.2%}"


def render_profile_card(profile: dict) -> None:
    """Display the bank-staff customer snapshot cleanly above risk results."""
    st.markdown("**Customer Profile Snapshot**")
    c = st.columns(5)
    c[0].metric("Market / Gender", f"{profile.get('country', '—')} · {profile.get('gender', '—')}")
    c[1].metric("Age / Tenure", f"{profile.get('age', '—')} yrs · {profile.get('tenure', '—')}y")
    bal = profile.get("balance")
    c[2].metric("Deposit Balance", f"{bal:,.0f}" if bal is not None else "—")
    c[3].metric("Products / Active", f"{profile.get('products_number', '—')} · {'Yes' if profile.get('active_member') == 1 else 'No'}")
    rec = profile.get("rfm_recency")
    freq = profile.get("rfm_frequency_3m")
    c[4].metric(
        "Recency / 3m Txns",
        f"{rec:.0f}d · {freq:.0f}" if rec is not None and freq is not None else "Imputed",
    )


def render_prediction(pred: dict) -> None:
    if pred.get("profile"):
        render_profile_card(pred["profile"])
        st.divider()

    cols = st.columns(4)
    cols[0].metric("Churn Risk Score", pct(pred["risk_score"]), pred["risk_tier"])
    cols[1].metric("CLV Proxy (Annual)", f"{pred['clv_proxy']:,.0f}")
    cols[2].metric("Expected Net Value", f"{pred['expected_net_value']:,.2f}")
    cols[3].metric("F1 Decision Flag", "Churn" if pred["f1_flag"] else "Retained")

    st.progress(min(max(float(pred["risk_score"]), 0.0), 1.0))

    left, right = st.columns(2)
    with left:
        st.markdown("**Top-3 Risk Drivers (Exact Model Contributions)**")
        drivers_df = pd.DataFrame(pred["top_drivers"])
        if not drivers_df.empty:
            st.bar_chart(drivers_df.set_index("label")["contribution"])
            drivers_display = drivers_df[["label", "value", "contribution", "direction"]].copy()
            drivers_display["value"] = drivers_display["value"].astype(str)
            st.dataframe(drivers_display, width="stretch", hide_index=True)
    with right:
        st.markdown(f"**Actionable Persona:** `{pred['persona']}`")
        st.write(pred["strategy"])
        pb = pred["playbook"]
        st.write(f"- **Channel:** {pb['channel']}")
        st.write(f"- **Estimated offer cost:** {pb['offer_cost']:.0f} units")
        st.write(f"- **Recommended action:** {pb['recommended_action']}")
        if pred["eligible_for_contact"]:
            st.success("Positive expected value: eligible for campaign prioritization.")
        else:
            st.info("Non-positive expected value under current assumptions.")
    st.caption(pred["note"])


def main() -> None:
    st.title("Digital Bank | Retention Analytics")
    st.caption(
        "Value-at-Risk EDA · Calibrated churn prediction · TreeSHAP drivers · 4-persona segmentation · CLV budget frontier · 4-pillar monitoring"
    )

    st.sidebar.header("Retention assumptions")
    value = st.sidebar.number_input("Uniform value per saved customer", 0.0, 1e9, 500.0, 50.0)
    success = st.sidebar.slider("Incremental retention success (q)", 0.0, 1.0, 0.2, 0.05, format="%.2f")
    cost = st.sidebar.number_input("Cost per contact", 0.0, 1e9, 10.0, 1.0)
    budget = st.sidebar.number_input("Campaign budget", 0.0, 1e12, 3000.0, 100.0)
    assumptions = {"value": value, "success": success, "cost": cost}

    st.sidebar.divider()
    health = api_get("/health")
    st.sidebar.success(f"API v{health.get('version', '2.1')} · {health['model']}")
    st.sidebar.caption(f"[OpenAPI Swagger Docs]({BASE}/docs)")

    page = st.sidebar.radio(
        "Workspace",
        [
            "Executive Overview",
            "Bank-Staff Lookup & What-If",
            "Explainability & Fairness",
            "Segmentation & Personas",
            "Campaign & Budget Frontier",
            "Monitoring & Governance",
        ],
    )

    if page == "Executive Overview":
        data = api_get("/overview")
        exp = api_get("/explain")
        eda = api_get("/eda")
        m = data["test"]
        w1 = eda["week01_summary"]
        cal = exp["calibration_summary"]
        lift_df = pd.DataFrame(exp["decile_lift"])
        win_lift = lift_df[lift_df["model"] == data["selected"]]
        top_decile_lift = float(win_lift.iloc[0]["lift"])

        st.subheader("Business KPIs & Held-Out Model Performance")
        k = st.columns(6)
        k[0].metric("Observed Churn", pct(w1["observed_churn_rate"]), f"{w1['customers']:,} profiles")
        k[1].metric("Balance-at-Risk", f"{w1['churned_balance_at_risk']/1e6:.1f}M", pct(w1["balance_at_risk_share"]))
        k[2].metric("ROC-AUC", f"{m['roc_auc']:.4f}")
        k[3].metric("F1 Score", f"{m['f1']:.4f}", f"P {pct(m['precision'])} / R {pct(m['recall'])}")
        k[4].metric("Top-Decile Lift", f"{top_decile_lift:.2f}×")
        k[5].metric("Brier / ECE", f"{cal['calibrated_brier']:.4f}", f"ECE {cal['calibrated_ece']:.3f}")

        st.caption(f"Selected before test evaluation: `{data['selected']}` ({data['selection_criterion']})")

        left, right = st.columns(2)
        with left:
            st.markdown("**Value-at-Risk by Market (Training Split, n=6,000)**")
            var_df = pd.DataFrame(eda["value_at_risk"])
            country_var = var_df[var_df["variable"] == "country"].set_index("group")
            st.bar_chart(country_var[["churn_rate", "balance_at_risk_share"]])
            st.caption("Germany has 25.2% of customers but 51.9% of deposit Balance-at-Risk.")
        with right:
            st.markdown("**Top-Decile Lift — Selected Model (Test, n=1,500)**")
            st.bar_chart(win_lift.set_index("decile")[["lift"]])
            st.caption("Decile 1 = highest-risk 10% of held-out customers.")

        c_left, c_right = st.columns([1, 2])
        with c_left:
            st.markdown("**Confusion Matrix (Test, n=1,500)**")
            cm = pd.DataFrame(
                [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                index=["Actual retained", "Actual churn"],
                columns=["Predicted retained", "Predicted churn"],
            )
            st.dataframe(cm, width="stretch")
        with c_right:
            st.markdown("**All 18 Evaluated Candidates (Test; Descriptive Only)**")
            comp = pd.DataFrame(data["comparison"]).set_index("model")
            st.dataframe(
                comp[["precision", "recall", "f1", "roc_auc", "ap", "brier"]].style.format("{:.4f}"),
                width="stretch",
            )
        st.info(data["note"])

    elif page == "Bank-Staff Lookup & What-If":
        tab_lookup, tab_new = st.tabs(["Customer Directory & Lookup", "Score New Customer / What-If"])
        with tab_lookup:
            f1, f2, f3 = st.columns(3)
            country_filter = f1.selectbox("Filter Country", ["All", "France", "Germany", "Spain"])
            tier_filter = f2.selectbox("Filter Risk Tier", ["All", "High", "Medium", "Low"])
            persona_filter = f3.selectbox(
                "Filter Persona",
                [
                    "All",
                    "Affluent Dormant Savers",
                    "Affluent Active Savers",
                    "Passive Multi-Product",
                    "Engaged Digital Core",
                ],
            )
            params: dict = {"limit": 200}
            if country_filter != "All":
                params["country"] = country_filter
            if tier_filter != "All":
                params["risk_tier"] = tier_filter
            if persona_filter != "All":
                params["persona"] = persona_filter

            directory = api_get("/customers/directory", **params)
            st.caption(f"Showing {directory['returned']} of {directory['total_matched']} matching held-out profiles (sorted by risk).")
            dir_df = pd.DataFrame(directory["customers"])
            if dir_df.empty:
                st.info("No customers match the selected filters.")
            else:
                st.dataframe(dir_df.head(15), width="stretch", hide_index=True)
                cid = st.selectbox("Select customer ID to inspect", dir_df["customer_id"].tolist())
                pred = api_get(f"/predict/{cid}", **assumptions)
                render_prediction(pred)

        with tab_new:
            st.caption("Simulate any new or hypothetical customer profile via `POST /predict`.")
            with st.form("new_customer_form"):
                c1, c2, c3 = st.columns(3)
                country = c1.selectbox("Country", ["France", "Germany", "Spain"], index=1)
                gender = c2.selectbox("Gender", ["Female", "Male"], index=0)
                age = c3.slider("Age", 18, 95, 50)

                c4, c5, c6 = st.columns(3)
                balance = c4.number_input("Balance", 0.0, 500000.0, 125000.0, 5000.0)
                products_number = c5.selectbox("Products number", [1, 2, 3, 4], index=2)
                active_member = c6.selectbox("Active member", [0, 1], index=0)

                c7, c8, c9 = st.columns(3)
                credit_score = c7.slider("Credit score", 300, 850, 620)
                tenure = c8.slider("Tenure (years)", 0, 10, 4)
                estimated_salary = c9.number_input("Estimated salary", 0.0, 300000.0, 90000.0, 5000.0)

                credit_card = st.checkbox("Has credit card", value=True)
                submitted = st.form_submit_button("Predict Churn Risk")

            if submitted:
                payload = {
                    "credit_score": int(credit_score),
                    "age": int(age),
                    "tenure": int(tenure),
                    "balance": float(balance),
                    "products_number": int(products_number),
                    "credit_card": int(credit_card),
                    "active_member": int(active_member),
                    "estimated_salary": float(estimated_salary),
                    "country": country,
                    "gender": gender,
                }
                render_prediction(api_post("/predict", payload, **assumptions))

    elif page == "Explainability & Fairness":
        exp = api_get("/explain")
        fair = api_get("/fairness")

        st.subheader("Global Feature Importance (Held-Out Test)")
        imp_df = pd.DataFrame(exp["feature_importance"]).head(12)
        st.bar_chart(imp_df.set_index("label")[["mean_abs_contrib", "perm_auc_mean"]])
        st.dataframe(imp_df, width="stretch", hide_index=True)

        st.subheader("Calibration Reliability (Raw vs Platt-Scaled)")
        cal_sum = exp["calibration_summary"]
        c = st.columns(4)
        c[0].metric("Raw Brier", f"{cal_sum['raw_brier']:.4f}")
        c[1].metric("Calibrated Brier", f"{cal_sum['calibrated_brier']:.4f}")
        c[2].metric("Raw ECE", f"{cal_sum['raw_ece']:.4f}")
        c[3].metric("Calibrated ECE", f"{cal_sum['calibrated_ece']:.4f}")
        st.dataframe(pd.DataFrame(exp["calibration_curve"]), width="stretch", hide_index=True)

        st.subheader("Subgroup Fairness Audit")
        fair_df = pd.DataFrame(fair["audit"])
        st.dataframe(
            fair_df.style.format(
                {
                    "churn_rate": "{:.2%}",
                    "flag_rate": "{:.2%}",
                    "mean_risk": "{:.2%}",
                    "precision": "{:.2%}",
                    "recall": "{:.2%}",
                    "fpr": "{:.2%}",
                    "roc_auc": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(fair["note"])

    elif page == "Segmentation & Personas":
        seg_df = pd.DataFrame(api_get("/segments")).set_index("persona")
        comp = api_get("/segments/comparison")
        matrix_df = pd.DataFrame(api_get("/segments/matrix")["matrix"])

        st.subheader("Actionable Customer Personas (k=4, 2×2 Balance × Engagement)")
        st.bar_chart(seg_df[["churn_rate", "mean_risk"]])
        st.dataframe(
            seg_df.style.format(
                {
                    "customer_share": "{:.1%}",
                    "churn_rate": "{:.2%}",
                    "churn_lift": "{:.2f}×",
                    "churn_share": "{:.1%}",
                    "balance_share": "{:.1%}",
                    "mean_risk": "{:.2%}",
                    "total_balance": "{:,.0f}",
                    "balance_at_risk": "{:,.0f}",
                }
            ),
            width="stretch",
        )

        st.subheader("Risk Tier × Persona Action Matrix")
        st.dataframe(matrix_df, width="stretch", hide_index=True)

        st.subheader("A/B/C/D Feature-Space Ablation & Algorithm Comparison")
        t1, t2, t3 = st.tabs(["A/B/C/D Ablation", "Behavioral K-Means", "Ward Hierarchical"])
        with t1:
            st.dataframe(pd.DataFrame(comp["ablation_abcd"]), width="stretch", hide_index=True)
        with t2:
            st.dataframe(pd.DataFrame(comp["kmeans_selection"]), width="stretch", hide_index=True)
        with t3:
            st.dataframe(pd.DataFrame(comp["hierarchical_selection"]), width="stretch", hide_index=True)

    elif page == "Campaign & Budget Frontier":
        value_mode = st.radio(
            "Valuation mode",
            ["clv", "uniform"],
            horizontal=True,
            format_func=lambda x: "CLV-Weighted Proxy (Heterogeneous)" if x == "clv" else "Uniform Value (Scenario)",
        )
        data = api_get("/campaign", **assumptions, budget=budget, value_mode=value_mode)
        frontier = api_get("/policy/frontier")

        cols = st.columns(4)
        cols[0].metric("Eligible Customers", f"{data['eligible']:,}")
        cols[1].metric("Selected Contacts", f"{data['contacts']:,}")
        cols[2].metric("Campaign Cost", f"{data['campaign_cost']:,.0f}")
        cols[3].metric("Predicted Net Value", f"{data['predicted_expected_net']:,.0f}")

        f_df = pd.DataFrame(frontier["frontier"])
        piv_net = f_df.pivot(index="budget", columns="policy", values="expected_net_clv")
        st.subheader("Budget Frontier: Expected Net CLV Value")
        st.line_chart(piv_net)

        st.subheader("Heterogeneous Policy Comparison (Default Budget)")
        st.dataframe(pd.DataFrame(frontier["heterogeneous_comparison"]), width="stretch", hide_index=True)

        rows = pd.DataFrame(data["selected"])
        if not rows.empty:
            st.subheader("Selected Customer Queue")
            st.bar_chart(rows.groupby("persona").size().rename("contacts"))
            st.dataframe(rows.head(100), width="stretch", hide_index=True)
            st.download_button(
                "Export full campaign CSV",
                rows.to_csv(index=False).encode("utf-8"),
                f"campaign_{value_mode}.csv",
                "text/csv",
            )
        st.info(data["note"])

    else:
        mon = api_get("/monitoring")
        sum_df = pd.DataFrame(mon["summary"])
        drift_df = pd.DataFrame(mon["drift"])
        cl_df = pd.DataFrame(mon["cluster_monitoring"])

        st.subheader("Four-Pillar Monitoring & Review Triggers")
        st.caption(mon["note"])
        triggered = sum_df[sum_df["review_trigger"] == True]  # noqa: E712
        if not triggered.empty:
            st.warning(f"{len(triggered)} batch(es) triggered review alerts.")

        st.dataframe(
            sum_df[
                [
                    "batch",
                    "rows",
                    "drift_alerts",
                    "score_psi",
                    "cluster_tv",
                    "cluster_p95_ratio",
                    "performance_status",
                    "f1",
                    "review_trigger",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

        st.markdown("**Feature Drift Alerts**")
        alerts = drift_df[drift_df["alert"] == True]  # noqa: E712
        st.dataframe(alerts if not alerts.empty else drift_df.head(10), width="stretch", hide_index=True)

        if not cl_df.empty:
            st.markdown("**Persona Share Drift by Batch**")
            st.dataframe(cl_df, width="stretch", hide_index=True)

        st.markdown("**Retraining Triggers & Governance Policy**")
        policy_rows = [
            {"Pillar": "1. Input Feature Drift", "Metric": "Numeric PSI / Categorical TV", "Trigger Threshold": "PSI >= 0.25 or TV >= 0.15 (n >= 200)", "Action": "Investigate data source / pipeline"},
            {"Pillar": "2. Prediction Score Drift", "Metric": "Score PSI vs training ref", "Trigger Threshold": "PSI >= 0.20 (n >= 200)", "Action": "Audit predicted risk shift"},
            {"Pillar": "3. Clustering Stability", "Metric": "Cluster share TV & p95 distance ratio", "Trigger Threshold": "TV >= 0.15 or p95 ratio >= 1.25", "Action": "Review persona relevance"},
            {"Pillar": "4. Delayed-Label Quality", "Metric": "F1 drop vs validation", "Trigger Threshold": "F1 drop > 0.10 (>= 200 labels, >= 30/class)", "Action": "Human-reviewed candidate retraining"},
        ]
        st.dataframe(pd.DataFrame(policy_rows), width="stretch", hide_index=True)


try:
    main()
except (requests.RequestException, KeyError, ValueError) as exc:
    st.error(f"API unavailable or invalid response: {exc}")
    st.info("Start the API with `python launch_demo.py` or `uvicorn api:app --port 8000`, or set `API_URL`.")
