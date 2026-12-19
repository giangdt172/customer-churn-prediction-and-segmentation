"""Module 7: Four-pillar model monitoring (features, scores, clustering, delayed labels)."""
from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import (
    ART,
    BIN,
    CAT,
    CFG,
    CORAL,
    ID,
    NAVY,
    REP,
    SLATE,
    TEAL,
    Y,
    fig_save,
    read_json,
    save,
)
from src.model_development.modeling import metrics, score
from src.model_development.segments import assign_all


def _psi_from_arrays(ref_vals: np.ndarray, new_vals: np.ndarray) -> float:
    """Compute Population Stability Index using reference decile bins + missing bin."""
    ref_s = pd.Series(ref_vals, dtype=float)
    new_s = pd.Series(new_vals, dtype=float)
    clean_ref = ref_s.dropna().to_numpy()
    if len(clean_ref):
        edges = np.r_[-np.inf, np.unique(np.quantile(clean_ref, np.arange(0.1, 1.0, 0.1))), np.inf]
    else:
        edges = np.array([-np.inf, np.inf])

    hist_ref = np.r_[np.histogram(clean_ref, bins=edges)[0], ref_s.isna().sum()] + 0.5
    hist_new = np.r_[np.histogram(new_s.dropna().to_numpy(), bins=edges)[0], new_s.isna().sum()] + 0.5
    p = hist_ref / hist_ref.sum()
    q = hist_new / hist_new.sum()
    return float(((q - p) * np.log(q / p)).sum())


def _total_variation(ref_series: pd.Series, new_series: pd.Series) -> float:
    """Compute Total Variation distance between two categorical distributions."""
    p = ref_series.fillna("MISSING").astype(str).value_counts(normalize=True)
    q = new_series.fillna("MISSING").astype(str).value_counts(normalize=True)
    p, q = p.align(q, fill_value=0.0)
    return float((p - q).abs().sum() / 2.0)


def drift(ref: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Compute per-feature drift (PSI for numeric, Total Variation for categorical/binary)."""
    mon_cfg = CFG["monitoring"]
    rows = []
    for col in ref.columns:
        if col not in new.columns:
            continue
        if col in CAT or col in BIN or col == "products_number":
            val = _total_variation(ref[col], new[col])
            kind = "total_variation"
            limit = float(mon_cfg["categorical_tv_threshold"])
        else:
            val = _psi_from_arrays(ref[col].to_numpy(), new[col].to_numpy())
            kind = "PSI"
            limit = float(mon_cfg["numeric_psi_threshold"])
        rows.append(
            {
                "feature": col,
                "metric": kind,
                "value": val,
                "threshold": limit,
                "alert": bool(val >= limit and len(new) >= mon_cfg["min_batch_rows"]),
            }
        )
    return pd.DataFrame(rows)


def evaluate_batch(
    ref: pd.DataFrame,
    new: pd.DataFrame,
    bundle: dict,
    labels: pd.Series | np.ndarray | None = None,
    seg_bundle: dict | None = None,
    ref_scores: np.ndarray | None = None,
    ref_cluster_stats: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate feature drift, score drift, clustering drift, and delayed-label quality."""
    mon_cfg = CFG["monitoring"]
    min_rows = int(mon_cfg["min_batch_rows"])
    min_cls = int(mon_cfg["min_class_count"])

    drift_df = drift(ref, new)
    result: dict = {
        "rows": int(len(new)),
        "drift_alerts": int(drift_df["alert"].sum()),
        "score_psi": None,
        "score_drift_alert": False,
        "cluster_tv": None,
        "cluster_p95_distance": None,
        "cluster_p95_ratio": None,
        "cluster_drift_alert": False,
        "performance_status": "labels unavailable",
        "review_trigger": bool(drift_df["alert"].any()),
        "f1": None,
        "roc_auc": None,
        "ap": None,
    }

    # Pillar 2: Prediction score drift
    new_scores = score(bundle, new)
    if ref_scores is not None and len(ref_scores) > 0:
        score_psi = _psi_from_arrays(np.asarray(ref_scores, dtype=float), new_scores)
        score_alert = bool(score_psi >= mon_cfg["score_psi_threshold"] and len(new) >= min_rows)
        result["score_psi"] = float(score_psi)
        result["score_drift_alert"] = score_alert
        result["review_trigger"] = bool(result["review_trigger"] or score_alert)

    # Pillar 3: Clustering stability / drift
    cluster_rows = []
    if seg_bundle is not None and "actionable" in seg_bundle:
        assigned = assign_all(seg_bundle, new)
        ref_stats = ref_cluster_stats or seg_bundle.get("ref_stats", {})
        ref_shares = ref_stats.get("shares", {})
        cur_shares = assigned["persona"].value_counts(normalize=True).to_dict()
        all_personas = sorted(set(ref_shares.keys()) | set(cur_shares.keys()))
        tv = float(sum(abs(cur_shares.get(p, 0.0) - ref_shares.get(p, 0.0)) for p in all_personas) / 2.0)
        p95_dist = float(np.quantile(assigned["actionable_distance"], 0.95))
        ref_p95 = max(float(ref_stats.get("p95_distance", p95_dist)), 1e-6)
        p95_ratio = float(p95_dist / ref_p95)
        cl_alert = bool(
            (
                tv >= mon_cfg["cluster_tv_threshold"]
                or p95_ratio >= mon_cfg["cluster_p95_ratio_threshold"]
            )
            and len(new) >= min_rows
        )
        result["cluster_tv"] = tv
        result["cluster_p95_distance"] = p95_dist
        result["cluster_p95_ratio"] = p95_ratio
        result["cluster_drift_alert"] = cl_alert
        result["review_trigger"] = bool(result["review_trigger"] or cl_alert)
        for p in all_personas:
            cluster_rows.append(
                {
                    "persona": p,
                    "ref_share": float(ref_shares.get(p, 0.0)),
                    "current_share": float(cur_shares.get(p, 0.0)),
                    "share_delta": float(cur_shares.get(p, 0.0) - ref_shares.get(p, 0.0)),
                }
            )
    result["_cluster_rows"] = cluster_rows

    # Pillar 4: Delayed-label performance monitoring
    if labels is not None:
        y_arr = np.asarray(labels, dtype=int)
        if (
            len(y_arr) == len(new)
            and len(y_arr) >= min_rows
            and y_arr.sum() >= min_cls
            and (len(y_arr) - y_arr.sum()) >= min_cls
        ):
            m = metrics(y_arr, new_scores, bundle["threshold"])
            result.update(m)
            result["performance_status"] = "evaluated"
            val_f1 = float(bundle.get("validation_f1", m["f1"]))
            perf_alert = bool(m["f1"] < val_f1 - mon_cfg["f1_drop_threshold"])
            result["review_trigger"] = bool(result["review_trigger"] or perf_alert)

    return drift_df, result


def run() -> None:
    """Replay 3 normal batches + 2 controlled stress shifts and export monitoring reports."""
    classifier = joblib.load(ART / "classifier.joblib")
    classifier["validation_f1"] = read_json(REP / "selection.json")["validation"]["f1"]
    seg_bundle = joblib.load(ART / "segmentation.joblib")

    ref_df = pd.read_csv(ART / "monitor_reference.csv")
    ref_scores = score(classifier, ref_df)
    ref_cluster_stats = seg_bundle.get("ref_stats", {})

    test_df = (
        pd.read_csv(ART / "demo_customers.csv")
        .merge(pd.read_csv(REP / "test_predictions.csv")[[ID, Y]], on=ID, validate="one_to_one")
        .sample(frac=1, random_state=42)
    )

    all_drift = []
    all_cluster = []
    summary_rows = []

    for i, idx in enumerate(np.array_split(np.arange(len(test_df)), 3)):
        batch_name = f"replay_{i + 1}"
        batch = test_df.iloc[idx]
        d_df, res = evaluate_batch(
            ref_df,
            batch,
            classifier,
            labels=batch[Y],
            seg_bundle=seg_bundle,
            ref_scores=ref_scores,
            ref_cluster_stats=ref_cluster_stats,
        )
        c_rows = res.pop("_cluster_rows")
        d_df["batch"] = batch_name
        all_drift.append(d_df)
        for cr in c_rows:
            all_cluster.append({"batch": batch_name, **cr})
        summary_rows.append({"batch": batch_name, **res})

    # Controlled Shift 1: Demographic & activity shock
    shift_demo = test_df.iloc[:500].copy()
    shift_demo["age"] = np.minimum(100, shift_demo["age"] + 15)
    shift_demo["active_member"] = 0
    d_df, res = evaluate_batch(
        ref_df, shift_demo, classifier, seg_bundle=seg_bundle, ref_scores=ref_scores, ref_cluster_stats=ref_cluster_stats
    )
    c_rows = res.pop("_cluster_rows")
    d_df["batch"] = "controlled_shift"
    all_drift.append(d_df)
    for cr in c_rows:
        all_cluster.append({"batch": "controlled_shift", **cr})
    summary_rows.append({"batch": "controlled_shift", **res})

    # Controlled Shift 2: Behavioral engagement drop & service friction spike
    shift_beh = test_df.iloc[:500].copy()
    for col in ["rfm_frequency_3m", "rfm_monetary_3m", "login_mean_3m"]:
        if col in shift_beh.columns:
            shift_beh[col] = shift_beh[col] * 0.30
    if "complaints_6m" in shift_beh.columns:
        shift_beh["complaints_6m"] = shift_beh["complaints_6m"] + 3.0
    if "failed_logins_6m" in shift_beh.columns:
        shift_beh["failed_logins_6m"] = shift_beh["failed_logins_6m"] + 4.0
    d_df, res = evaluate_batch(
        ref_df, shift_beh, classifier, seg_bundle=seg_bundle, ref_scores=ref_scores, ref_cluster_stats=ref_cluster_stats
    )
    c_rows = res.pop("_cluster_rows")
    d_df["batch"] = "engagement_friction_shift"
    all_drift.append(d_df)
    for cr in c_rows:
        all_cluster.append({"batch": "engagement_friction_shift", **cr})
    summary_rows.append({"batch": "engagement_friction_shift", **res})

    summary_df = pd.DataFrame(summary_rows)
    save(pd.concat(all_drift, ignore_index=True), REP / "drift_details.csv")
    save(pd.DataFrame(all_cluster), REP / "cluster_monitoring.csv")
    save(summary_df, REP / "monitoring_summary.csv")

    assert summary_df.loc[summary_df["batch"] == "controlled_shift", "review_trigger"].iloc[0]
    assert summary_df.loc[summary_df["batch"] == "engagement_friction_shift", "review_trigger"].iloc[0]

    # Monitoring overview chart
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    labels_x = summary_df["batch"].tolist()
    axes[0].bar(labels_x, summary_df["drift_alerts"], color=[TEAL, TEAL, TEAL, CORAL, CORAL])
    axes[0].set(title="Feature Drift Alerts", ylabel="Features >= threshold")
    axes[0].tick_params(axis="x", rotation=25, labelsize=7.5)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(labels_x, summary_df["score_psi"].fillna(0.0), color=NAVY)
    axes[1].axhline(CFG["monitoring"]["score_psi_threshold"], linestyle="--", color=CORAL, label="Threshold")
    axes[1].set(title="Prediction Score Drift (PSI)", ylabel="Score PSI")
    axes[1].tick_params(axis="x", rotation=25, labelsize=7.5)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=7.5)

    axes[2].bar(labels_x, summary_df["cluster_tv"].fillna(0.0), color=SLATE)
    axes[2].axhline(CFG["monitoring"]["cluster_tv_threshold"], linestyle="--", color=CORAL, label="Threshold")
    axes[2].set(title="Cluster Share Drift (TV)", ylabel="Total Variation")
    axes[2].tick_params(axis="x", rotation=25, labelsize=7.5)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=7.5)
    fig_save(fig, REP / "monitoring_overview.png")

    print(
        summary_df[
            ["batch", "rows", "drift_alerts", "score_psi", "cluster_tv", "performance_status", "review_trigger"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
