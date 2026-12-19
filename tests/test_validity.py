"""Regression and validity tests covering Modules 1 through 7."""
from __future__ import annotations

import hashlib
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.model_deployment.service import app, assets
from src.business_understanding_data_generation.run import build_realism_audit, generate
from src.common import ART, CFG, GEN, ID, PROC, RAW, REP, STATIC, Y, clv_proxy, raw, read_json
from src.data_cleaning.run import clean_behavior, clean_customers
from src.feature_engineering.features import aggregate
from src.feature_engineering.run import preprocessor, select_temporal
from src.model_development.modeling import explain_row, metrics, score
from src.model_development.policy import capped, capped_heterogeneous, expected
from src.model_development.segments import assign_all
from src.model_monitoring.monitoring import evaluate_batch


def test_label_flip() -> None:
    sample = raw().head(100)
    first = generate(sample)
    flipped = sample.copy()
    flipped[Y] = 1 - flipped[Y]
    second = generate(flipped)
    pd.testing.assert_frame_equal(first, second)


def test_realism_audit() -> None:
    customers = raw()
    behavior = pd.read_csv(GEN / "monthly_behavior.csv")
    checks, audit_df = build_realism_audit(customers, behavior)
    assert checks["all_passed"]
    assert checks["unresolved_le_complaints_le_support_ok"]
    assert checks["auto_debit_le_txn_ok"]
    assert {"failed_logins", "unresolved_complaints", "auto_debit_txns"} <= set(audit_df["metric"])


def test_cleaning_and_new_bounds() -> None:
    customers = raw()
    cleaned, quarantine, _ = clean_customers(customers)
    assert len(cleaned) == 10000 and len(quarantine) == 0

    bad_c = customers.head(2).copy()
    bad_c.loc[bad_c.index[0], "age"] = 5
    bad_c.loc[bad_c.index[1], "balance"] = -1
    cleaned_bad, _, _ = clean_customers(bad_c)
    assert cleaned_bad["age"].isna().sum() == 1
    assert cleaned_bad["balance"].isna().sum() == 1

    beh = pd.read_csv(GEN / "monthly_behavior.csv")
    beh_clean, beh_q = clean_behavior(beh, customers[ID])
    assert len(beh_clean) == 120000 and len(beh_q) == 0
    assert beh_clean.groupby(ID)["month"].nunique().eq(12).all()

    bad_b = beh.head(3).copy()
    bad_b.loc[bad_b.index[0], "unresolved_complaints"] = bad_b.loc[bad_b.index[0], "complaints"] + 2
    bad_b.loc[bad_b.index[1], "auto_debit_txns"] = bad_b.loc[bad_b.index[1], "txn_count"] + 5
    bad_b.loc[bad_b.index[2], "failed_logins"] = -1
    _, bad_q = clean_behavior(bad_b, customers[ID])
    assert len(bad_q) == 3


def test_future_invariance() -> None:
    beh = pd.read_csv(PROC / "behavior_clean.csv").head(240)
    future = beh.head(1).assign(month=1, txn_count=1000000)
    pd.testing.assert_frame_equal(aggregate(beh), aggregate(pd.concat([beh, future])))


def test_split_and_labels() -> None:
    customers = raw()
    splits = pd.read_csv(ART / "splits.csv")
    table = pd.read_csv(PROC / "model_table.csv")
    assert splits[ID].is_unique and set(splits[ID]) == set(customers[ID])
    assert splits.groupby("split").size().to_dict() == {
        "train": 6000,
        "calibration": 1000,
        "validation": 1500,
        "test": 1500,
    }
    pd.testing.assert_series_equal(
        customers.set_index(ID)[Y].sort_index(),
        table.set_index(ID)[Y].sort_index(),
    )
    assert Y not in pd.read_csv(ART / "demo_customers.csv").columns


def test_frozen_hashes() -> None:
    manifest = read_json(REP / "frozen_manifest.json")
    assert hashlib.sha256(RAW.read_bytes()).hexdigest() == manifest["raw_sha256"]
    assert all(
        hashlib.sha256((ART / name).read_bytes()).hexdigest() == digest
        for name, digest in manifest["artifacts"].items()
    )


def test_training_only_preprocessing() -> None:
    clf, _, _ = assets()
    table = pd.read_csv(PROC / "model_table.csv").merge(pd.read_csv(ART / "splits.csv"), on=ID)
    train_df = table.query("split == 'train'")
    pipe = preprocessor(clf["features"]).fit(train_df[clf["features"]])
    np.testing.assert_allclose(
        pipe.transform(train_df[clf["features"]]),
        clf["prep"].transform(train_df[clf["features"]]),
    )
    assert ID not in clf["features"] and Y not in clf["features"]

    feature_sets = read_json(ART / "feature_sets.json")
    selected_temp, _ = select_temporal(train_df, feature_sets["augmented"][len(STATIC) :])
    assert STATIC + selected_temp == feature_sets["selected"]


def test_score_and_policy_reconciliation() -> None:
    clf, seg, demo = assets()
    preds = pd.read_csv(REP / "test_predictions.csv").set_index(ID)
    aligned = demo.loc[preds.index]
    np.testing.assert_allclose(score(clf, aligned), preds["score"])
    assert (assign_all(seg, aligned)["persona"].to_numpy() == preds["persona"].to_numpy()).all()

    m = metrics(preds[Y], preds["score"].to_numpy(), clf["threshold"])
    row = pd.read_csv(REP / "test_models.csv").set_index("model").loc[clf["key"]]
    for k in ["tp", "fp", "fn", "tn"]:
        assert m[k] == row[k]

    chosen = capped(preds["score"], preds.index)
    assert chosen.sum() <= 300
    assert (expected(preds["score"])[chosen] > 0).all()
    assert (chosen == preds["value_budget"].to_numpy()).all()

    seg_int = pd.read_csv(REP / "segment_integration.csv")
    assert seg_int["customers"].sum() == 1500
    assert seg_int["churners"].sum() == 306


def test_explainability_calibration_and_lift() -> None:
    clf, _, demo = assets()
    drivers = explain_row(clf, demo.iloc[[0]], top_k=3)
    assert len(drivers) == 3
    assert all({"feature", "label", "value", "contribution", "direction"} <= set(d.keys()) for d in drivers)

    lift_df = pd.read_csv(REP / "decile_lift.csv")
    win_lift = lift_df[lift_df["model"] == clf["key"]]
    assert len(win_lift) == 10
    assert win_lift.iloc[0]["lift"] > 1.5

    cal_sum = read_json(REP / "calibration_summary.json")
    assert cal_sum["calibrated_brier"] <= 0.12

    imp_df = pd.read_csv(REP / "feature_importance.csv")
    assert not imp_df.empty and "perm_auc_mean" in imp_df.columns

    fair_df = pd.read_csv(REP / "fairness_audit.csv")
    assert {"country", "gender", "age_band"} == set(fair_df["attribute"])


def test_segmentation_ablation_and_matrix() -> None:
    seg_meta = read_json(REP / "segmentation.json")
    assert seg_meta["actionable_k"] == 4
    assert len(set(seg_meta["personas"])) == 4
    assert seg_meta["actionable_min_test_share"] >= 0.03

    ablation_df = pd.read_csv(REP / "cluster_ablation.csv")
    assert {
        "A_original_only",
        "B_behavioral_only",
        "C_combined_balanced",
        "D_permutation_control",
    } == set(ablation_df["experiment"])

    hier_df = pd.read_csv(REP / "hierarchical_selection.csv")
    assert (hier_df["assignment_method"] == "ward_nearest_centroid_surrogate").all()

    matrix_df = pd.read_csv(REP / "risk_persona_matrix.csv")
    assert matrix_df["customers"].sum() == 1500


def test_heterogeneous_clv_policy_and_frontier() -> None:
    _, _, demo = assets()
    preds = pd.read_csv(REP / "test_predictions.csv").set_index(ID)
    aligned = demo.loc[preds.index]
    clv_vals = clv_proxy(aligned)
    assert np.all(clv_vals >= CFG["clv_proxy"]["min_value"])
    assert np.all(clv_vals <= CFG["clv_proxy"]["max_value"])

    chosen = capped_heterogeneous(preds["score"], preds.index, clv_vals, 0.2, 10.0, 3000.0)
    assert chosen.sum() <= 300

    het_df = pd.read_csv(REP / "policy_heterogeneous.csv").set_index("policy")
    assert het_df.loc["clv_value_budget", "expected_net_clv"] > het_df.loc["risk_budget", "expected_net_clv"]

    frontier = pd.read_csv(REP / "budget_frontier.csv")
    clv_f = frontier[frontier["policy"] == "clv_value_budget"].sort_values("budget")
    assert (np.diff(clv_f["campaign_cost"]) >= -1e-6).all()


def test_monitor_four_pillars() -> None:
    clf, seg, demo = assets()
    clf = dict(clf, validation_f1=read_json(REP / "selection.json")["validation"]["f1"])
    ref_df = pd.read_csv(ART / "monitor_reference.csv")
    ref_scores = score(clf, ref_df)

    shifted = demo.head(500).copy()
    shifted["age"] = np.minimum(100, shifted["age"] + 15)
    shifted["active_member"] = 0
    drift_df, res = evaluate_batch(
        ref_df,
        shifted,
        clf,
        seg_bundle=seg,
        ref_scores=ref_scores,
        ref_cluster_stats=seg["ref_stats"],
    )
    assert res["review_trigger"]
    assert res["performance_status"] == "labels unavailable"
    assert res["score_psi"] is not None
    assert res["cluster_tv"] is not None
    assert drift_df.loc[drift_df["feature"] == "age", "alert"].iloc[0]


def test_streamlit_compiles() -> None:
    path = Path("src/model_deployment/dashboard.py")
    py_compile.compile(str(path), doraise=True)
    import streamlit  # noqa: F401
