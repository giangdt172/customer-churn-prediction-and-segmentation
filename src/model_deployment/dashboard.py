"""Interactive Digital Bank Retention & Churn Demo backed by FastAPI."""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Digital Bank | Retention & Churn Demo",
    page_icon="🏦",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
.section-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
}
.card-title {
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #475569;
    margin-bottom: 0.35rem;
}
.big-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.2;
}
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.badge-high { background: #fee2e2; color: #991b1b; }
.badge-medium { background: #fef3c7; color: #92400e; }
.badge-low { background: #dcfce7; color: #166534; }
.badge-neutral { background: #e2e8f0; color: #334155; }
.badge-info { background: #dbeafe; color: #1e40af; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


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
    return f"{val:.1%}"


def _tier_badge(tier: str) -> str:
    cls = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(tier, "badge-neutral")
    return f'<span class="badge {cls}">{tier} Risk</span>'


def _outcome_label(outcome: str | None) -> tuple[str, str]:
    mapping = {
        "TP": ("True Positive — Correctly Flagged", "badge-low"),
        "TN": ("True Negative — Correctly Retained", "badge-low"),
        "FP": ("False Positive — False Alarm", "badge-medium"),
        "FN": ("False Negative — Missed Churn", "badge-high"),
    }
    return mapping.get(outcome or "", ("—", "badge-neutral"))


def render_profile_strip(profile: dict) -> None:
    """Compact snapshot of customer demographics and key activity."""
    c = st.columns(5)
    c[0].metric("Market / Gender", f"{profile.get('country', '—')} · {profile.get('gender', '—')}")
    c[1].metric("Age / Tenure", f"{profile.get('age', '—')} yrs · {profile.get('tenure', '—')}y")
    bal = profile.get("balance")
    c[2].metric("Deposit Balance", f"{bal:,.0f}" if bal is not None else "—")
    c[3].metric(
        "Products / Active",
        f"{profile.get('products_number', '—')} · {'Active' if profile.get('active_member') == 1 else 'Inactive'}",
    )
    rec = profile.get("rfm_recency")
    freq = profile.get("rfm_frequency_3m")
    c[4].metric(
        "Recency / 3m Txns",
        f"{rec:.0f}d · {freq:.0f}" if rec is not None and freq is not None else "Imputed",
    )


def render_customer_decision(pred: dict, show_actual: bool = False) -> None:
    """Render clear 3-part output: Churn Prediction (+Actual), Segmentation, and Retention Suggestion."""
    if pred.get("profile"):
        render_profile_strip(pred["profile"])

    st.write("")
    col1, col2, col3 = st.columns(3)

    # 1. Churn Prediction (and Actual if test customer)
    with col1:
        pred_label = "Churn (Flagged)" if pred["f1_flag"] else "Retained"
        actual_html = ""
        if show_actual and "actual_churn" in pred:
            actual_text = "Churned (1)" if pred["actual_churn"] == 1 else "Retained (0)"
            out_text, out_cls = _outcome_label(pred.get("outcome"))
            actual_html = (
                f"<div style='margin-top:0.6rem;padding-top:0.5rem;border-top:1px solid #e2e8f0;'>"
                f"<div><strong>Actual Outcome:</strong> {actual_text}</div>"
                f"<div style='margin-top:0.35rem;'><span class='badge {out_cls}'>{out_text}</span></div>"
                f"</div>"
            )
        st.markdown(
            f"""
            <div class="section-card">
                <div class="card-title">1. Churn Prediction</div>
                <div class="big-value">{pred['risk_score']:.1%}</div>
                <div style="margin:0.4rem 0;">{_tier_badge(pred['risk_tier'])} &nbsp; <strong>Model Flag:</strong> {pred_label}</div>
                {actual_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(float(pred["risk_score"]), 0.0), 1.0))

    # 2. Segmentation & Persona
    with col2:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="card-title">2. Customer Segmentation</div>
                <div style="font-size:1.2rem;font-weight:700;color:#0f172a;margin-bottom:0.35rem;">
                    {pred['persona']}
                </div>
                <div style="margin-bottom:0.5rem;">
                    <span class="badge badge-info">Behavioral Cluster #{pred['behavioral_cluster']}</span>
                    <span class="badge badge-neutral">Ward #{pred['hierarchical_cluster']}</span>
                </div>
                <div style="font-size:0.9rem;color:#334155;">{pred['strategy']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 3. Retention Suggestion & Economics
    with col3:
        pb = pred["playbook"]
        elig_badge = (
            '<span class="badge badge-low">Eligible (Positive EV)</span>'
            if pred["eligible_for_contact"]
            else '<span class="badge badge-neutral">Do Not Contact (EV <= 0)</span>'
        )
        st.markdown(
            f"""
            <div class="section-card">
                <div class="card-title">3. Retention Suggestion</div>
                <div style="font-size:0.95rem;font-weight:600;color:#0f172a;margin-bottom:0.4rem;">
                    {pb['recommended_action']}
                </div>
                <div style="font-size:0.88rem;color:#334155;line-height:1.5;">
                    <strong>Channel:</strong> {pb['channel']}<br/>
                    <strong>Offer Cost:</strong> {pb['offer_cost']:.0f} units &nbsp;|&nbsp;
                    <strong>CLV Proxy:</strong> {pred['clv_proxy']:,.0f}<br/>
                    <strong>Expected Net Value:</strong> {pred['expected_net_value']:,.2f} units
                </div>
                <div style="margin-top:0.5rem;">{elig_badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Risk Drivers
    with st.expander("Why this risk score? (Top-3 Model Drivers)", expanded=True):
        drivers_df = pd.DataFrame(pred["top_drivers"])
        if not drivers_df.empty:
            d_left, d_right = st.columns([1.1, 1])
            with d_left:
                st.bar_chart(drivers_df.set_index("label")["contribution"], height=200)
            with d_right:
                drivers_display = drivers_df[["label", "value", "contribution", "direction"]].copy()
                drivers_display["value"] = drivers_display["value"].astype(str)
                st.dataframe(drivers_display, width="stretch", hide_index=True)

    st.caption(pred["note"])


def page_test_explorer(assumptions: dict) -> None:
    st.subheader("Test Set Customer Explorer (n = 1,500)")
    st.caption(
        "Review held-out test customers: compare predicted churn probability vs. actual outcome, inspect customer segment, and view recommended retention action."
    )

    f1, f2, f3, f4, f5, f6 = st.columns([1.1, 1, 1.4, 1, 1, 1.1])
    country = f1.selectbox("Country", ["All", "France", "Germany", "Spain"])
    tier = f2.selectbox("Risk Tier", ["All", "High", "Medium", "Low"])
    persona = f3.selectbox(
        "Segment / Persona",
        [
            "All",
            "Affluent Dormant Savers",
            "Affluent Active Savers",
            "Passive Multi-Product",
            "Engaged Digital Core",
        ],
    )
    actual_opt = f4.selectbox("Actual Churn", ["All", "Churned (1)", "Retained (0)"])
    outcome_opt = f5.selectbox("Prediction Match", ["All", "TP", "FP", "FN", "TN"])
    search_id = f6.text_input("Search Customer ID", placeholder="e.g. 15619304")

    params: dict = {"limit": 300}
    if country != "All":
        params["country"] = country
    if tier != "All":
        params["risk_tier"] = tier
    if persona != "All":
        params["persona"] = persona
    if actual_opt == "Churned (1)":
        params["actual_churn"] = 1
    elif actual_opt == "Retained (0)":
        params["actual_churn"] = 0
    if outcome_opt != "All":
        params["outcome"] = outcome_opt
    if search_id.strip():
        params["search_id"] = search_id.strip()

    res = api_get("/test-review", **params)
    s = res["summary"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matched Customers", f"{res['total_matched']:,}")
    k2.metric("Actual Churn Rate", pct(s["actual_churn_rate"]))
    k3.metric("Avg Predicted Risk", pct(s["avg_predicted_risk"]))
    k4.metric("Match Accuracy (TP+TN)", pct(s["match_accuracy"]))

    df = pd.DataFrame(res["customers"])
    if df.empty:
        st.info("No test customers match the selected filters.")
        return

    display_df = df[
        [
            "customer_id",
            "country",
            "age",
            "balance",
            "risk_score",
            "risk_tier",
            "predicted_churn",
            "actual_churn",
            "outcome",
            "persona",
            "recommended_action",
        ]
    ].copy()
    display_df["risk_score"] = (display_df["risk_score"] * 100).round(1)
    display_df = display_df.rename(
        columns={
            "customer_id": "Customer ID",
            "country": "Country",
            "age": "Age",
            "balance": "Balance",
            "risk_score": "Predicted Churn (%)",
            "risk_tier": "Risk Tier",
            "predicted_churn": "Pred Flag",
            "actual_churn": "Actual Churn",
            "outcome": "Match",
            "persona": "Segment / Persona",
            "recommended_action": "Suggested Action",
        }
    )

    st.dataframe(display_df.head(50), width="stretch", hide_index=True)

    st.divider()
    st.markdown("### Inspect Selected Customer")
    selected_id = st.selectbox(
        "Choose a Customer ID from the filtered list above",
        df["customer_id"].tolist(),
        format_func=lambda x: f"Customer #{x}",
    )
    detail = api_get(f"/test-review/{selected_id}", **assumptions)
    render_customer_decision(detail, show_actual=True)


def page_predict_new(assumptions: dict) -> None:
    st.subheader("Predict New Customer")
    st.caption(
        "Enter a new customer profile (and optional recent behavioral metrics) to predict churn risk, assign a behavioral segment, and get a retention suggestion."
    )

    preset = st.radio(
        "Quick Preset (optional)",
        ["High-Risk Dormant Affluent", "Loyal Digital Core", "Custom Blank"],
        horizontal=True,
    )

    if preset == "High-Risk Dormant Affluent":
        defaults = dict(
            country="Germany", gender="Female", age=52, tenure=3, credit_score=610,
            balance=135000.0, products_number=3, estimated_salary=95000.0,
            active_member=0, credit_card=True,
            recency=24.0, freq=8.0, monetary=450.0, logins=3.0, txn_change=-0.35, mobile=0.30, complaints=2.0,
        )
    elif preset == "Loyal Digital Core":
        defaults = dict(
            country="France", gender="Male", age=34, tenure=6, credit_score=740,
            balance=42000.0, products_number=2, estimated_salary=78000.0,
            active_member=1, credit_card=True,
            recency=2.0, freq=58.0, monetary=3100.0, logins=18.0, txn_change=0.15, mobile=0.72, complaints=0.0,
        )
    else:
        defaults = dict(
            country="France", gender="Female", age=40, tenure=5, credit_score=650,
            balance=75000.0, products_number=1, estimated_salary=80000.0,
            active_member=1, credit_card=True,
            recency=5.0, freq=25.0, monetary=1200.0, logins=10.0, txn_change=0.0, mobile=0.50, complaints=0.0,
        )

    with st.form("new_customer_form"):
        st.markdown("**A. Account & Demographic Profile**")
        c1, c2, c3, c4 = st.columns(4)
        country = c1.selectbox("Country", ["France", "Germany", "Spain"], index=["France", "Germany", "Spain"].index(defaults["country"]))
        gender = c2.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(defaults["gender"]))
        age = c3.number_input("Age", min_value=18, max_value=100, value=defaults["age"])
        tenure = c4.number_input("Tenure (years)", min_value=0, max_value=10, value=defaults["tenure"])

        c5, c6, c7, c8 = st.columns(4)
        credit_score = c5.number_input("Credit Score", min_value=300, max_value=850, value=defaults["credit_score"])
        balance = c6.number_input("Deposit Balance", min_value=0.0, max_value=10000000.0, value=defaults["balance"], step=5000.0)
        products_number = c7.selectbox("Products Number", [1, 2, 3, 4], index=defaults["products_number"] - 1)
        estimated_salary = c8.number_input("Estimated Salary", min_value=0.0, max_value=10000000.0, value=defaults["estimated_salary"], step=5000.0)

        c9, c10, _ = st.columns([1, 1, 2])
        active_member = c9.selectbox("Active Member", [1, 0], index=0 if defaults["active_member"] == 1 else 1, format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
        credit_card = c10.checkbox("Has Credit Card", value=defaults["credit_card"])

        with st.expander("B. Behavioral & RFM Activity (Optional — drives Customer Segmentation)", expanded=True):
            use_behavior = st.checkbox("Include behavioral metrics (uncheck to impute from training median)", value=True)
            b1, b2, b3, b4 = st.columns(4)
            rfm_recency = b1.number_input("Days Since Last Txn (Recency)", min_value=0.0, max_value=365.0, value=defaults["recency"])
            rfm_frequency_3m = b2.number_input("3-Month Txn Count", min_value=0.0, max_value=1000.0, value=defaults["freq"])
            rfm_monetary_3m = b3.number_input("3-Month Txn Value", min_value=0.0, max_value=1000000.0, value=defaults["monetary"], step=100.0)
            login_mean_3m = b4.number_input("Avg Monthly App Logins", min_value=0.0, max_value=500.0, value=defaults["logins"])

            b5, b6, b7, _ = st.columns(4)
            txn_change_3m = b5.number_input("3-Month Txn Change Ratio", min_value=-1.0, max_value=10.0, value=defaults["txn_change"], step=0.05)
            mobile_share_3m = b6.slider("Mobile Txn Share", 0.0, 1.0, defaults["mobile"], 0.05)
            complaints_6m = b7.number_input("6-Month Complaints", min_value=0.0, max_value=50.0, value=defaults["complaints"])

        submitted = st.form_submit_button("Predict Churn, Segment & Retention Action", type="primary")

    if submitted:
        payload: dict = {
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
        if use_behavior:
            payload.update(
                {
                    "rfm_recency": float(rfm_recency),
                    "rfm_frequency_3m": float(rfm_frequency_3m),
                    "rfm_monetary_3m": float(rfm_monetary_3m),
                    "login_mean_3m": float(login_mean_3m),
                    "txn_change_3m": float(txn_change_3m),
                    "mobile_share_3m": float(mobile_share_3m),
                    "complaints_6m": float(complaints_6m),
                }
            )
        result = api_post("/predict", payload, **assumptions)
        st.divider()
        st.markdown("### Prediction Result")
        render_customer_decision(result, show_actual=False)


def page_campaign(assumptions: dict, budget: float) -> None:
    st.subheader("Retention Campaign Planner")
    st.caption("Prioritize customers by positive Expected Net Value within your campaign budget.")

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

    rows = pd.DataFrame(data["selected"])
    if not rows.empty:
        left, right = st.columns([1, 2])
        with left:
            st.markdown("**Contacts by Persona**")
            st.bar_chart(rows.groupby("persona").size().rename("contacts"))
        with right:
            st.markdown("**Budget Frontier (Expected Net CLV Value)**")
            f_df = pd.DataFrame(frontier["frontier"])
            piv_net = f_df.pivot(index="budget", columns="policy", values="expected_net_clv")
            st.line_chart(piv_net)

        st.markdown("**Prioritized Contact Queue (Top 100)**")
        st.dataframe(rows.head(100), width="stretch", hide_index=True)
        st.download_button(
            "Export full campaign CSV",
            rows.to_csv(index=False).encode("utf-8"),
            f"campaign_{value_mode}.csv",
            "text/csv",
        )
    st.info(data["note"])


def page_summary() -> None:
    st.subheader("Model Performance, Segmentation & Monitoring Summary")
    t_perf, t_exp, t_seg, t_mon = st.tabs(
        ["Model Performance", "Explainability & Fairness", "Segmentation Overview", "Monitoring & Drift"]
    )

    with t_perf:
        data = api_get("/overview")
        exp = api_get("/explain")
        eda = api_get("/eda")
        m = data["test"]
        w1 = eda["week01_summary"]
        cal = exp["calibration_summary"]

        k = st.columns(5)
        k[0].metric("Observed Churn", pct(w1["observed_churn_rate"]), f"{w1['customers']:,} profiles")
        k[1].metric("ROC-AUC", f"{m['roc_auc']:.4f}")
        k[2].metric("F1 Score", f"{m['f1']:.4f}", f"P {pct(m['precision'])} / R {pct(m['recall'])}")
        k[3].metric("Brier Score", f"{cal['calibrated_brier']:.4f}", f"ECE {cal['calibrated_ece']:.3f}")
        k[4].metric("Selected Model", data["selected"])

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("**Confusion Matrix (Test, n=1,500)**")
            cm = pd.DataFrame(
                [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                index=["Actual retained", "Actual churn"],
                columns=["Predicted retained", "Predicted churn"],
            )
            st.dataframe(cm, width="stretch")
        with c2:
            st.markdown("**Evaluated Candidates (Test)**")
            comp = pd.DataFrame(data["comparison"]).set_index("model")
            st.dataframe(
                comp[["precision", "recall", "f1", "roc_auc", "ap", "brier"]].style.format("{:.4f}"),
                width="stretch",
            )

    with t_exp:
        exp = api_get("/explain")
        fair = api_get("/fairness")
        st.markdown("**Global Feature Importance (Held-Out Test)**")
        imp_df = pd.DataFrame(exp["feature_importance"]).head(12)
        st.bar_chart(imp_df.set_index("label")[["mean_abs_contrib", "perm_auc_mean"]])
        st.markdown("**Subgroup Fairness Audit**")
        st.dataframe(pd.DataFrame(fair["audit"]), width="stretch", hide_index=True)

    with t_seg:
        seg_df = pd.DataFrame(api_get("/segments")).set_index("persona")
        matrix_df = pd.DataFrame(api_get("/segments/matrix")["matrix"])
        st.markdown("**Customer Personas (k=4, 2×2 Balance × Engagement)**")
        st.bar_chart(seg_df[["churn_rate", "mean_risk"]])
        st.dataframe(seg_df, width="stretch")
        st.markdown("**Risk Tier × Persona Action Matrix**")
        st.dataframe(matrix_df, width="stretch", hide_index=True)

    with t_mon:
        mon = api_get("/monitoring")
        sum_df = pd.DataFrame(mon["summary"])
        drift_df = pd.DataFrame(mon["drift"])
        st.dataframe(
            sum_df[["batch", "rows", "drift_alerts", "score_psi", "cluster_tv", "performance_status", "f1", "review_trigger"]],
            width="stretch",
            hide_index=True,
        )
        alerts = drift_df[drift_df["alert"] == True]  # noqa: E712
        st.markdown("**Feature Drift Alerts**")
        st.dataframe(alerts if not alerts.empty else drift_df.head(10), width="stretch", hide_index=True)


def main() -> None:
    st.title("Digital Bank | Churn Prediction & Retention Demo")
    st.caption("Interactive product workbench: inspect test customers, score new profiles, plan campaigns, and monitor drift.")

    health = api_get("/health")
    st.sidebar.header("Workspace")
    page = st.sidebar.radio(
        "Select Feature",
        [
            "Test Customer Explorer",
            "Predict New Customer",
            "Campaign & Budget Planner",
            "Model & Monitoring Summary",
        ],
    )

    st.sidebar.divider()
    st.sidebar.header("Retention Economics")
    value = st.sidebar.number_input("Value per saved customer", 0.0, 1e9, 500.0, 50.0)
    success = st.sidebar.slider("Retention success rate (q)", 0.0, 1.0, 0.2, 0.05, format="%.2f")
    cost = st.sidebar.number_input("Contact cost", 0.0, 1e9, 10.0, 1.0)
    budget = st.sidebar.number_input("Campaign budget", 0.0, 1e12, 3000.0, 100.0)
    assumptions = {"value": value, "success": success, "cost": cost}

    st.sidebar.divider()
    st.sidebar.success(f"API v{health.get('version', '2.1')} · {health['model']}")
    st.sidebar.caption(f"[OpenAPI Swagger Docs]({BASE}/docs)")

    if page == "Test Customer Explorer":
        page_test_explorer(assumptions)
    elif page == "Predict New Customer":
        page_predict_new(assumptions)
    elif page == "Campaign & Budget Planner":
        page_campaign(assumptions, budget)
    else:
        page_summary()


try:
    main()
except (requests.RequestException, KeyError, ValueError) as exc:
    st.error(f"API unavailable or invalid response: {exc}")
    st.info("Start the API with `.venv/bin/python launch_demo.py` or `.venv/bin/python -m uvicorn api:app --port 8000`.")
