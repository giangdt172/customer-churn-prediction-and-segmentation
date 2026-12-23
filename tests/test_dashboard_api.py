"""Integration tests for FastAPI v2.1 endpoints."""
from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from api import app
from src.common import REP

client = TestClient(app)


def test_health_and_overview() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["demo_customers"] == 1500
    assert health.json()["personas"] == 4

    data = client.get("/overview").json()
    assert data["test"]["n"] == 1500
    assert data["test"]["tp"] + data["test"]["fn"] == 306
    assert data["selected"] == data["test"]["model"]


def test_eda_and_customer_directory() -> None:
    eda = client.get("/eda")
    assert eda.status_code == 200
    eda_body = eda.json()
    assert eda_body["realism_checks"]["all_passed"]
    assert len(eda_body["value_at_risk"]) > 0

    all_dir = client.get("/customers/directory?limit=50")
    assert all_dir.status_code == 200
    rows = all_dir.json()["customers"]
    assert len(rows) == 50
    assert "churn" not in rows[0]
    assert all(rows[i]["risk_score"] >= rows[i + 1]["risk_score"] for i in range(len(rows) - 1))

    filtered = client.get("/customers/directory?country=Germany&risk_tier=High&limit=200").json()
    assert filtered["total_matched"] > 0
    assert all(r["country"] == "Germany" and r["risk_tier"] == "High" for r in filtered["customers"])


def test_predict_existing_and_validation() -> None:
    cid = client.get("/customers").json()["ids"][0]
    r = client.get(f"/predict/{cid}")
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["risk_tier"] in {"Low", "Medium", "High"}
    assert "profile" in body and body["profile"]["country"] in {"France", "Germany", "Spain"}
    assert len(body["top_drivers"]) == 3
    assert "playbook" in body
    assert abs(body["expected_net_value"] - (100.0 * body["risk_score"] - 10.0)) < 0.05

    assert client.get("/predict/0").status_code == 404
    assert client.get(f"/predict/{cid}?success=2").status_code == 422


def test_predict_new_customer_post() -> None:
    payload = {
        "credit_score": 600,
        "age": 50,
        "tenure": 3,
        "balance": 140000.0,
        "products_number": 3,
        "credit_card": 1,
        "active_member": 0,
        "estimated_salary": 90000.0,
        "country": "Germany",
        "gender": "Female",
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["customer_id"] is None
    assert body["profile"]["country"] == "Germany"
    assert 0.0 <= body["risk_score"] <= 1.0
    assert len(body["top_drivers"]) == 3
    assert body["clv_proxy"] >= 100.0

    assert client.post("/predict", json={"age": 12}).status_code == 422


def test_explain_fairness_segments_frontier_monitoring() -> None:
    assert client.get("/explain").status_code == 200
    assert len(client.get("/explain").json()["decile_lift"]) >= 10

    assert client.get("/fairness").status_code == 200
    assert len(client.get("/fairness").json()["audit"]) > 0

    seg_comp = client.get("/segments/comparison")
    assert seg_comp.status_code == 200
    assert len(seg_comp.json()["ablation_abcd"]) > 0

    matrix = client.get("/segments/matrix")
    assert matrix.status_code == 200
    assert sum(r["customers"] for r in matrix.json()["matrix"]) == 1500

    frontier = client.get("/policy/frontier")
    assert frontier.status_code == 200
    assert len(frontier.json()["frontier"]) > 0

    mon = client.get("/monitoring")
    assert mon.status_code == 200
    assert len(mon.json()["cluster_monitoring"]) > 0

    html = client.get("/")
    assert html.status_code == 200 and "Lookup" in html.text


def test_campaign_uniform_and_clv() -> None:
    r = client.get("/campaign")
    assert r.status_code == 200
    data = r.json()
    assert data["value_mode"] == "uniform"
    assert data["contacts"] == 300 and data["campaign_cost"] == 3000
    assert all(x["expected_net_value"] > 0 for x in data["selected"])
    assert abs(sum(x["expected_net_value"] for x in data["selected"]) - data["predicted_expected_net"]) < 1e-7
    assert "churn" not in data["selected"][0]

    actual = pd.read_csv(REP / "test_predictions.csv")
    assert {x["customer_id"] for x in data["selected"]} == set(actual.loc[actual["value_budget"], "customer_id"])

    r_clv = client.get("/campaign?value_mode=clv")
    assert r_clv.status_code == 200
    assert r_clv.json()["value_mode"] == "clv"
    assert r_clv.json()["contacts"] <= 300

    assert client.get("/campaign?budget=17").json()["contacts"] == 1
    assert client.get("/campaign?success=0").json()["contacts"] == 0
    assert client.get("/campaign?budget=0").json()["contacts"] == 0
    assert client.get("/campaign?budget=0&cost=0").json()["contacts"] == 1500
    assert client.get("/campaign?budget=-1").status_code == 422
    assert client.get("/campaign?success=2").status_code == 422


def test_test_review_endpoints() -> None:
    res = client.get("/test-review?limit=50")
    assert res.status_code == 200
    body = res.json()
    assert body["total_matched"] == 1500
    first = body["customers"][0]
    assert {"customer_id", "risk_score", "actual_churn", "outcome", "persona", "recommended_action"} <= set(first)

    cid = first["customer_id"]
    detail = client.get(f"/test-review/{cid}")
    assert detail.status_code == 200
    d_body = detail.json()
    assert d_body["customer_id"] == cid
    assert d_body["actual_churn"] in {0, 1}
    assert d_body["outcome"] in {"TP", "FP", "FN", "TN"}
    assert "playbook" in d_body
    assert client.get("/test-review/0").status_code == 404
