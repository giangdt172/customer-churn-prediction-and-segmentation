"""FastAPI demonstration service for churn risk, explainability, personas, and campaigns."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.common import ART, ID, REP, clv_proxy, read_json, risk_tier
from src.feature_engineering.features import add_static_domain_features
from src.model_development.modeling import explain_row, score
from src.model_development.policy import (
    capped,
    capped_heterogeneous,
    expected,
    expected_heterogeneous,
)
from src.model_development.segments import PLAYBOOK, assign_all

app = FastAPI(title="Digital Bank Retention Analytics API", version="2.1")

_cors_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class CustomerPredictRequest(BaseModel):
    """Payload for scoring a new or hypothetical customer profile."""

    credit_score: int = Field(650, ge=300, le=850)
    age: int = Field(40, ge=18, le=100)
    tenure: int = Field(5, ge=0, le=10)
    balance: float = Field(75000.0, ge=0.0, le=1e8)
    products_number: int = Field(1, ge=1, le=4)
    credit_card: int = Field(1, ge=0, le=1)
    active_member: int = Field(1, ge=0, le=1)
    estimated_salary: float = Field(80000.0, ge=0.0, le=1e8)
    country: Literal["France", "Germany", "Spain"] = "France"
    gender: Literal["Female", "Male"] = "Female"

    # Optional behavioral summaries (imputed from training reference when omitted)
    rfm_recency: Optional[float] = Field(None, ge=0.0, le=365.0)
    rfm_frequency_3m: Optional[float] = Field(None, ge=0.0)
    rfm_monetary_3m: Optional[float] = Field(None, ge=0.0)
    login_mean_3m: Optional[float] = Field(None, ge=0.0)
    txn_change_3m: Optional[float] = Field(None, ge=-1.0, le=20.0)
    mobile_share_3m: Optional[float] = Field(None, ge=0.0, le=1.0)
    complaints_6m: Optional[float] = Field(None, ge=0.0)
    failed_logins_6m: Optional[float] = Field(None, ge=0.0)
    auto_debit_share_3m: Optional[float] = Field(None, ge=0.0, le=1.0)


@lru_cache(maxsize=1)
def assets() -> tuple[dict, dict, pd.DataFrame]:
    """Load frozen classifier, segmentation bundle, and feature-only demo customers."""
    clf = joblib.load(ART / "classifier.joblib")
    seg = joblib.load(ART / "segmentation.joblib")
    demo = pd.read_csv(ART / "demo_customers.csv").set_index(ID, drop=False)
    return clf, seg, demo


@lru_cache(maxsize=1)
def directory_table() -> pd.DataFrame:
    """Precompute feature-only held-out customer directory (never contains churn)."""
    clf, seg, demo = assets()
    probs = score(clf, demo)
    assigned = assign_all(seg, demo)
    return pd.DataFrame(
        {
            "customer_id": demo[ID].astype(int).to_numpy(),
            "country": demo["country"].astype(str).to_numpy(),
            "gender": demo["gender"].astype(str).to_numpy(),
            "age": demo["age"].astype(int).to_numpy(),
            "balance": np.round(demo["balance"].astype(float).to_numpy(), 2),
            "products_number": demo["products_number"].astype(int).to_numpy(),
            "active_member": demo["active_member"].astype(int).to_numpy(),
            "risk_score": np.round(probs, 4),
            "risk_tier": [risk_tier(float(p)) for p in probs],
            "persona": assigned["persona"].astype(str).to_numpy(),
            "clv_proxy": np.round(clv_proxy(demo), 2),
        }
    ).sort_values(["risk_score", "customer_id"], ascending=[False, True]).reset_index(drop=True)


def _safe_scalar(row: pd.Series, col: str):
    if col not in row.index or pd.isna(row[col]):
        return None
    val = row[col]
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return round(float(val), 2)
    return str(val)


def _build_profile_dict(row: pd.Series) -> dict:
    keys = [
        "country",
        "gender",
        "age",
        "tenure",
        "balance",
        "products_number",
        "credit_score",
        "active_member",
        "credit_card",
        "estimated_salary",
        "rfm_recency",
        "rfm_frequency_3m",
        "login_mean_3m",
        "complaints_6m",
    ]
    return {k: _safe_scalar(row, k) for k in keys}


def _build_prediction_response(
    customer_id: int | None,
    row_df: pd.DataFrame,
    clf: dict,
    seg: dict,
    value: float,
    success: float,
    cost: float,
) -> dict:
    prob = float(score(clf, row_df)[0])
    tier = risk_tier(prob)
    assigned = assign_all(seg, row_df).iloc[0]
    persona = str(assigned["persona"])
    pb = PLAYBOOK.get(persona, PLAYBOOK["Passive Multi-Product"])
    drivers = explain_row(clf, row_df, top_k=3)
    clv_val = float(clv_proxy(row_df)[0])
    ev_uniform = float(expected([prob], value, success, cost)[0])
    ev_clv = float(expected_heterogeneous([prob], [clv_val], success, pb["offer_cost"])[0])

    return {
        "customer_id": customer_id,
        "profile": _build_profile_dict(row_df.iloc[0]),
        "risk_score": prob,
        "risk_tier": tier,
        "f1_flag": bool(prob >= clf["threshold"]),
        "persona": persona,
        "behavioral_cluster": int(assigned["behavioral_cluster"]),
        "hierarchical_cluster": int(assigned["hierarchical_cluster"]),
        "top_drivers": drivers,
        "clv_proxy": round(clv_val, 2),
        "expected_net_value": round(ev_uniform, 2),
        "expected_net_value_clv": round(ev_clv, 2),
        "eligible_for_contact": bool(ev_uniform > 0),
        "strategy": pb["strategy"],
        "playbook": {
            "channel": pb["channel"],
            "offer_cost": pb["offer_cost"],
            "recommended_action": pb["recommended_action"],
        },
        "assumptions": {"value": value, "success": success, "cost": cost},
        "note": "Scenario only; illustrative CLV proxy and uniform economics are not measured profit or causal uplift.",
    }


def _clean_records(df: pd.DataFrame) -> list[dict]:
    return df.replace({np.nan: None}).to_dict(orient="records")


@app.get("/health")
def health() -> dict:
    clf, seg, demo = assets()
    return {
        "status": "ok",
        "version": app.version,
        "model": clf["key"],
        "demo_customers": int(len(demo)),
        "personas": int(seg["actionable"]["k"]),
        "target": "original Kaggle churn; horizon unverified",
    }


@app.get("/eda")
def eda_summary() -> dict:
    return {
        "week01_summary": read_json(REP / "week01/summary.json"),
        "realism_checks": read_json(REP / "week01/realism_checks.json"),
        "value_at_risk": _clean_records(pd.read_csv(REP / "week02/value_at_risk.csv")),
        "paradox_analysis": _clean_records(pd.read_csv(REP / "week02/paradox_analysis.csv")),
        "note": "Training-only EDA (n=6,000) and label-free synthetic audit summaries.",
    }


@app.get("/customers")
def customers() -> dict:
    return {"ids": assets()[2].index.astype(int).tolist()}


@app.get("/customers/directory")
def customers_directory(
    country: Optional[str] = Query(None),
    risk_tier_filter: Optional[Literal["High", "Medium", "Low"]] = Query(None, alias="risk_tier"),
    persona: Optional[str] = Query(None),
    limit: int = Query(200, ge=1, le=1500),
) -> dict:
    df = directory_table()
    if country and country != "All":
        df = df[df["country"] == country]
    if risk_tier_filter:
        df = df[df["risk_tier"] == risk_tier_filter]
    if persona and persona != "All":
        df = df[df["persona"] == persona]
    return {
        "total_matched": int(len(df)),
        "returned": int(min(len(df), limit)),
        "customers": _clean_records(df.head(limit)),
        "note": "Feature-only held-out profiles sorted by churn risk; observed churn labels excluded.",
    }


@lru_cache(maxsize=1)
def test_review_table() -> pd.DataFrame:
    """Held-out test review table joining predicted risk, persona, playbook, and actual churn."""
    clf, _, _ = assets()
    base = directory_table().copy()
    preds = pd.read_csv(REP / "test_predictions.csv")[[ID, "churn", "flag"]].rename(
        columns={"churn": "actual_churn", "flag": "predicted_churn"}
    )
    df = base.merge(preds, left_on="customer_id", right_on=ID, how="inner", validate="one_to_one")
    if ID in df.columns and ID != "customer_id":
        df = df.drop(columns=[ID])
    df["actual_churn"] = df["actual_churn"].astype(int)
    df["predicted_churn"] = df["predicted_churn"].astype(bool)

    def _outcome(r: pd.Series) -> str:
        if r["predicted_churn"] and r["actual_churn"] == 1:
            return "TP"
        if not r["predicted_churn"] and r["actual_churn"] == 0:
            return "TN"
        if r["predicted_churn"] and r["actual_churn"] == 0:
            return "FP"
        return "FN"

    df["outcome"] = df.apply(_outcome, axis=1)
    df["recommended_action"] = df["persona"].map(
        lambda p: PLAYBOOK.get(p, PLAYBOOK["Passive Multi-Product"])["recommended_action"]
    )
    df["channel"] = df["persona"].map(
        lambda p: PLAYBOOK.get(p, PLAYBOOK["Passive Multi-Product"])["channel"]
    )
    df["offer_cost"] = df["persona"].map(
        lambda p: PLAYBOOK.get(p, PLAYBOOK["Passive Multi-Product"])["offer_cost"]
    )
    df["threshold"] = float(clf["threshold"])
    return df


@app.get("/test-review")
def test_review(
    country: Optional[str] = Query(None),
    risk_tier_filter: Optional[Literal["High", "Medium", "Low"]] = Query(None, alias="risk_tier"),
    persona: Optional[str] = Query(None),
    actual_churn: Optional[int] = Query(None, ge=0, le=1),
    outcome: Optional[Literal["TP", "FP", "FN", "TN"]] = Query(None),
    search_id: Optional[str] = Query(None),
    limit: int = Query(200, ge=1, le=1500),
) -> dict:
    df = test_review_table()
    if country and country != "All":
        df = df[df["country"] == country]
    if risk_tier_filter:
        df = df[df["risk_tier"] == risk_tier_filter]
    if persona and persona != "All":
        df = df[df["persona"] == persona]
    if actual_churn is not None:
        df = df[df["actual_churn"] == actual_churn]
    if outcome:
        df = df[df["outcome"] == outcome]
    if search_id and search_id.strip():
        q = search_id.strip()
        df = df[df["customer_id"].astype(str).str.contains(q, na=False)]

    total = int(len(df))
    actual_rate = float(df["actual_churn"].mean()) if total else 0.0
    avg_risk = float(df["risk_score"].mean()) if total else 0.0
    accuracy = float((df["outcome"].isin(["TP", "TN"])).mean()) if total else 0.0
    return {
        "total_matched": total,
        "returned": int(min(total, limit)),
        "summary": {
            "actual_churn_rate": actual_rate,
            "avg_predicted_risk": avg_risk,
            "match_accuracy": accuracy,
        },
        "customers": _clean_records(df.head(limit)),
        "note": "Held-out test evaluation review combining calibrated predictions, personas, retention playbooks, and observed Kaggle churn.",
    }


@app.get("/test-review/{customer_id}")
def test_review_detail(
    customer_id: int,
    value: float = Query(500.0, ge=0.0, le=1e9),
    success: float = Query(0.2, ge=0.0, le=1.0),
    cost: float = Query(10.0, ge=0.0, le=1e9),
) -> dict:
    clf, seg, demo = assets()
    if customer_id not in demo.index:
        raise HTTPException(status_code=404, detail="Test customer not found")
    row_df = demo.loc[[customer_id]]
    resp = _build_prediction_response(customer_id, row_df, clf, seg, value, success, cost)
    rev = test_review_table()
    match = rev.loc[rev["customer_id"] == customer_id].iloc[0]
    resp["actual_churn"] = int(match["actual_churn"])
    resp["outcome"] = str(match["outcome"])
    return resp


@app.get("/predict/{customer_id}")
def predict_by_id(
    customer_id: int,
    value: float = Query(500.0, ge=0.0, le=1e9),
    success: float = Query(0.2, ge=0.0, le=1.0),
    cost: float = Query(10.0, ge=0.0, le=1e9),
) -> dict:
    clf, seg, demo = assets()
    if customer_id not in demo.index:
        raise HTTPException(status_code=404, detail="Demo customer not found")
    row_df = demo.loc[[customer_id]]
    return _build_prediction_response(customer_id, row_df, clf, seg, value, success, cost)


@app.post("/predict")
def predict_new_customer(
    payload: CustomerPredictRequest,
    value: float = Query(500.0, ge=0.0, le=1e9),
    success: float = Query(0.2, ge=0.0, le=1.0),
    cost: float = Query(10.0, ge=0.0, le=1e9),
) -> dict:
    clf, seg, demo = assets()
    row_data = payload.model_dump()
    for col in demo.columns:
        if col != ID and col not in row_data:
            row_data[col] = np.nan
    row_df = add_static_domain_features(pd.DataFrame([row_data]))
    return _build_prediction_response(None, row_df, clf, seg, value, success, cost)


@app.get("/overview")
def overview() -> dict:
    clf, _, _ = assets()
    selected = read_json(REP / "selection.json")
    test_df = pd.read_csv(REP / "test_models.csv")
    return {
        "selected": clf["key"],
        "selection_criterion": selected["criterion"],
        "validation": selected["validation"],
        "test": test_df.loc[test_df["model"] == clf["key"]].iloc[0].to_dict(),
        "comparison": _clean_records(test_df),
        "note": "Held-out original Kaggle labels; horizon unverified; previously studied dataset.",
    }


@app.get("/explain")
def explain_global() -> dict:
    return {
        "feature_importance": _clean_records(pd.read_csv(REP / "feature_importance.csv")),
        "decile_lift": _clean_records(pd.read_csv(REP / "decile_lift.csv")),
        "calibration_summary": read_json(REP / "calibration_summary.json"),
        "calibration_curve": _clean_records(pd.read_csv(REP / "calibration_curve.csv")),
    }


@app.get("/fairness")
def fairness() -> dict:
    return {
        "audit": _clean_records(pd.read_csv(REP / "fairness_audit.csv")),
        "note": "Subgroup parity diagnostics on held-out test set. Review disparities before live banking use.",
    }


@app.get("/segments")
def segments() -> list[dict]:
    return _clean_records(pd.read_csv(REP / "segment_integration.csv"))


@app.get("/segments/comparison")
def segments_comparison() -> dict:
    return {
        "summary": read_json(REP / "segmentation.json"),
        "kmeans_selection": _clean_records(pd.read_csv(REP / "cluster_selection.csv")),
        "hierarchical_selection": _clean_records(pd.read_csv(REP / "hierarchical_selection.csv")),
        "ablation_abcd": _clean_records(pd.read_csv(REP / "cluster_ablation.csv")),
        "training_personas": _clean_records(pd.read_csv(REP / "training_personas.csv")),
    }


@app.get("/segments/matrix")
def segments_matrix() -> dict:
    return {
        "matrix": _clean_records(pd.read_csv(REP / "risk_persona_matrix.csv")),
        "note": "Actionable Risk Tier × Persona decision matrix on held-out test profiles.",
    }


@app.get("/campaign")
def campaign(
    value: float = Query(500.0, ge=0.0, le=1e9),
    success: float = Query(0.2, ge=0.0, le=1.0),
    cost: float = Query(10.0, ge=0.0, le=1e9),
    budget: float = Query(3000.0, ge=0.0, le=1e12),
    value_mode: Literal["uniform", "clv"] = Query("uniform"),
) -> dict:
    clf, seg, demo = assets()
    probs = score(clf, demo)
    personas = assign_all(seg, demo)["persona"].to_numpy()
    clv_vals = clv_proxy(demo)

    if value_mode == "clv":
        ev = expected_heterogeneous(probs, clv_vals, success, cost)
        chosen = capped_heterogeneous(probs, demo[ID].to_numpy(), clv_vals, success, cost, budget)
    else:
        ev = expected(probs, value, success, cost)
        chosen = capped(probs, demo[ID].to_numpy(), value, success, cost, budget)

    table = pd.DataFrame(
        {
            "customer_id": demo[ID].to_numpy(),
            "risk": probs,
            "risk_tier": [risk_tier(p) for p in probs],
            "persona": personas,
            "clv_proxy": clv_vals,
            "expected_net_value": ev,
        }
    )
    selected = table.loc[chosen].sort_values(
        ["expected_net_value", "customer_id"], ascending=[False, True]
    )
    return {
        "value_mode": value_mode,
        "population": int(len(demo)),
        "eligible": int((ev > 0).sum()),
        "contacts": int(chosen.sum()),
        "campaign_cost": float(chosen.sum() * cost),
        "predicted_expected_net": float(ev[chosen].sum()),
        "expected_churners_contacted": float(probs[chosen].sum()),
        "budget": float(budget),
        "selected": selected.to_dict(orient="records"),
        "note": "Prospective scenario using calibrated model scores, not observed outcomes or causal uplift.",
    }


@app.get("/policy/frontier")
def policy_frontier() -> dict:
    return {
        "frontier": _clean_records(pd.read_csv(REP / "budget_frontier.csv")),
        "heterogeneous_comparison": _clean_records(pd.read_csv(REP / "policy_heterogeneous.csv")),
        "uniform_sensitivity": _clean_records(pd.read_csv(REP / "policy_results.csv")),
    }


@app.get("/monitoring")
def monitoring() -> dict:
    cluster_path = REP / "cluster_monitoring.csv"
    cluster_data = _clean_records(pd.read_csv(cluster_path)) if cluster_path.exists() else []
    return {
        "summary": _clean_records(pd.read_csv(REP / "monitoring_summary.csv")),
        "drift": _clean_records(pd.read_csv(REP / "drift_details.csv")),
        "cluster_monitoring": cluster_data,
        "note": "Offline replay and controlled stress shifts, not real elapsed production time.",
    }


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    first_id = int(assets()[2].index[0])
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Digital Bank | Retention Analytics</title>
  <style>
    body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 980px; margin: 32px auto; padding: 0 20px; color: #183b4b; }}
    input, button {{ padding: 7px 10px; margin: 4px; border: 1px solid #b9ccd1; border-radius: 4px; }}
    button {{ background: #197b80; color: white; border: none; cursor: pointer; }}
    pre {{ background: #f1f6f7; padding: 14px; border-radius: 6px; white-space: pre-wrap; font-size: 13px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; margin-top: 10px; }}
    td, th {{ padding: 7px 9px; border: 1px solid #d6e0e4; text-align: left; }}
    th {{ background: #dce9ec; }}
    a {{ color: #197b80; }}
  </style>
</head>
<body>
  <h1>Digital Bank | Retention Analytics API</h1>
  <p>Calibrated churn prediction, TreeSHAP risk drivers, 4-persona segmentation, CLV-weighted targeting &amp; 4-pillar monitoring.</p>
  <form id="f">
    <label>Customer ID <input id="cid" type="number" required value="{first_id}"></label>
    <label>Value <input id="v" type="number" min="0" value="500"></label>
    <label>Success <input id="q" type="number" min="0" max="1" step="0.05" value="0.2"></label>
    <label>Cost <input id="c" type="number" min="0" value="10"></label>
    <button type="submit">Lookup</button>
  </form>
  <pre id="out">Loading...</pre>
  <h2>Monitoring Replay</h2>
  <div id="mon"></div>
  <p>
    <a href="/docs">OpenAPI Docs</a> &middot;
    <a href="/eda">EDA &amp; Value-at-Risk</a> &middot;
    <a href="/customers/directory?limit=25">Customer Directory</a> &middot;
    <a href="/overview">Overview</a> &middot;
    <a href="/explain">Explainability</a> &middot;
    <a href="/fairness">Fairness</a> &middot;
    <a href="/segments/matrix">Risk &times; Persona</a> &middot;
    <a href="/policy/frontier">Budget Frontier</a>
  </p>
  <script>
    async function lookup(e) {{
      if (e) e.preventDefault();
      const r = await fetch(`/predict/${{cid.value}}?value=${{v.value}}&success=${{q.value}}&cost=${{c.value}}`);
      out.textContent = JSON.stringify(await r.json(), null, 2);
    }}
    f.onsubmit = lookup;
    lookup();
    fetch('/monitoring').then(r => r.json()).then(d => {{
      const keys = ['batch', 'rows', 'drift_alerts', 'score_psi', 'cluster_tv', 'performance_status', 'review_trigger'];
      const t = document.createElement('table');
      const h = t.insertRow();
      keys.forEach(k => {{ const th = document.createElement('th'); th.textContent = k; h.appendChild(th); }});
      d.summary.forEach(r => {{
        const tr = t.insertRow();
        keys.forEach(k => {{
          const v = r[k];
          tr.insertCell().textContent = (typeof v === 'number' && !Number.isInteger(v)) ? v.toFixed(3) : (v ?? '—');
        }});
      }});
      mon.append(t);
    }});
  </script>
</body>
</html>"""
