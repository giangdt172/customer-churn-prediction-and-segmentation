"""Module 5A: Churn classification, Platt calibration, explainability, lift, and fairness."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.common import (
    ART,
    CFG,
    CORAL,
    GOLD,
    NAVY,
    REP,
    SLATE,
    TEAL,
    Y,
    fig_save,
    read_json,
    save,
    write_json,
)
from src.feature_engineering.run import preprocessor

FEATURE_LABELS = {
    "credit_score": "Credit Score",
    "age": "Customer Age",
    "tenure": "Tenure (Years)",
    "balance": "Account Balance",
    "products_number": "Number of Products",
    "estimated_salary": "Estimated Salary",
    "credit_card": "Has Credit Card",
    "active_member": "Active Member Status",
    "country": "Country / Market",
    "gender": "Gender",
    "balance_to_salary_ratio": "Balance-to-Salary Ratio",
    "balance_per_product": "Balance per Product",
    "is_zero_balance_static": "Zero Balance Flag",
    "tenure_to_age_ratio": "Tenure-to-Age Ratio",
    "is_high_product_count": "3+ Products Flag",
}


def logit(probs: np.ndarray) -> np.ndarray:
    """Safely transform probabilities into column-vector log-odds."""
    clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def raw_score(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    """Predict uncalibrated positive-class probabilities."""
    X_trans = bundle["prep"].transform(df[bundle["features"]])
    return bundle["model"].predict_proba(X_trans)[:, 1]


def score(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    """Predict Platt-calibrated churn probabilities."""
    return bundle["calibrator"].predict_proba(logit(raw_score(bundle, df)))[:, 1]


def metrics(y_true: np.ndarray, probs: np.ndarray, thresh: float) -> dict:
    """Compute binary classification and ranking metrics at a given threshold."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    preds = p_arr >= thresh
    tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_arr)),
        "positives": int(y_arr.sum()),
        "threshold": float(thresh),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(precision_score(y_arr, preds, zero_division=0)),
        "recall": float(recall_score(y_arr, preds, zero_division=0)),
        "f1": float(f1_score(y_arr, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_arr, p_arr)),
        "ap": float(average_precision_score(y_arr, p_arr)),
        "brier": float(brier_score_loss(y_arr, p_arr)),
    }


def threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    mode: str = "f1",
    benefit: float = 100.0,
    cost: float = 10.0,
) -> float:
    """Choose an operating threshold on validation predictions."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    pr, re, th = precision_recall_curve(y_arr, p_arr)
    pr, re = pr[:-1], re[:-1]
    f1_vals = 2.0 * pr * re / np.maximum(pr + re, 1e-12)

    if mode == "f1":
        idx = max(range(len(th)), key=lambda i: (f1_vals[i], pr[i], th[i]))
        return float(th[idx])
    if mode == "recall":
        target = float(CFG["target_validation_recall"])
        eligible = np.flatnonzero(re >= target)
        if len(eligible) == 0:
            return float(th[0])
        idx = max(eligible, key=lambda i: (pr[i], re[i], th[i]))
        return float(th[idx])

    order = np.argsort(p_arr)
    sorted_p = p_arr[order]
    sorted_y = y_arr[order]
    candidates = np.r_[np.unique(sorted_p), np.nextafter(1.0, 2.0)]
    positions = np.searchsorted(sorted_p, candidates)
    cum_tp = np.r_[np.cumsum(sorted_y[::-1])[::-1], 0][positions]
    net_values = cum_tp * benefit - (len(sorted_p) - positions) * cost
    best_idx = max(range(len(candidates)), key=lambda j: (net_values[j], candidates[j]))
    return float(candidates[best_idx])


def estimator(name: str, weighted: bool, y_train: pd.Series):
    """Instantiate a transparent, fixed-configuration classifier."""
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1)) if weighted else 1.0
    if name == "LogisticRegression":
        return LogisticRegression(
            max_iter=1500,
            class_weight="balanced" if weighted else None,
            random_state=42,
        )
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=9,
            min_samples_leaf=5,
            class_weight="balanced" if weighted else None,
            n_jobs=2,
            random_state=42,
        )
    if name == "XGBoost":
        return xgb.XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=pos_weight,
            n_jobs=2,
            random_state=42,
            eval_metric="logloss",
        )
    raise ValueError(f"Unknown estimator: {name}")


def fit_models(data: pd.DataFrame) -> tuple[dict, str]:
    """Fit all 18 candidates, calibrate on calibration split, select on validation."""
    import joblib

    train_df = data.query("split == 'train'")
    cal_df = data.query("split == 'calibration'")
    val_df = data.query("split == 'validation'")
    specs = read_json(ART / "feature_sets.json")

    rows: list[dict] = []
    bundles: dict[str, dict] = {}
    for model_name in ["LogisticRegression", "RandomForest", "XGBoost"]:
        configs = [(fs, False) for fs in specs] + [
            ("static", True),
            ("static_engineered", True),
        ]
        for fs_name, weighted in configs:
            key = f"{model_name}_{fs_name}" + ("_weighted" if weighted else "")
            cols = specs[fs_name]
            prep = preprocessor(cols).fit(train_df[cols])
            X_train = prep.transform(train_df[cols])
            clf = estimator(model_name, weighted, train_df[Y]).fit(X_train, train_df[Y])

            cal_raw = clf.predict_proba(prep.transform(cal_df[cols]))[:, 1]
            calibrator = LogisticRegression(C=1e4).fit(logit(cal_raw), cal_df[Y])

            bundle = {
                "prep": prep,
                "model": clf,
                "model_family": model_name,
                "calibrator": calibrator,
                "features": cols,
                "feature_set": fs_name,
                "key": key,
            }
            val_probs = score(bundle, val_df)
            bundle["threshold"] = threshold(val_df[Y], val_probs, mode="f1")
            bundle["recall_threshold"] = threshold(val_df[Y], val_probs, mode="recall")
            bundle["value_thresholds"] = {
                str(q): threshold(
                    val_df[Y],
                    val_probs,
                    mode="value",
                    benefit=CFG["customer_value"] * q,
                    cost=CFG["contact_cost"],
                )
                for q in [0.05, 0.2, 0.6]
            }
            val_metrics = metrics(val_df[Y], val_probs, bundle["threshold"])
            bundle["validation_f1"] = val_metrics["f1"]
            rows.append({"model": key, **val_metrics})
            bundles[key] = bundle
            print(f"  {key}: val_f1={val_metrics['f1']:.4f} val_auc={val_metrics['roc_auc']:.4f}", flush=True)

    winner = max(rows, key=lambda r: (r["f1"], r["ap"], r["model"]))["model"]
    save(pd.DataFrame(rows).sort_values("f1", ascending=False), REP / "validation_models.csv")
    joblib.dump(bundles[winner], ART / "classifier.joblib")
    write_json(
        {
            "selected": winner,
            "criterion": "validation F1, then AP",
            "candidates_evaluated": len(rows),
            "validation": next(r for r in rows if r["model"] == winner),
            "threshold": bundles[winner]["threshold"],
            "value_thresholds": bundles[winner]["value_thresholds"],
        },
        REP / "selection.json",
    )
    return bundles, winner


def _base_feature_name(transformed_name: str, base_features: list[str]) -> str:
    """Map one-hot encoded column names back to their original base feature."""
    if transformed_name in base_features:
        return transformed_name
    for base in sorted(base_features, key=len, reverse=True):
        if transformed_name.startswith(base + "_"):
            return base
    return transformed_name


def _feature_contributions(bundle: dict, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Compute per-row log-odds/score contributions aggregated to base features."""
    cols = bundle["features"]
    X_trans = bundle["prep"].transform(df[cols])
    trans_names = list(bundle["prep"].get_feature_names_out())
    clf = bundle["model"]

    if isinstance(clf, xgb.XGBClassifier):
        dmatrix = xgb.DMatrix(X_trans)
        contribs = clf.get_booster().predict(dmatrix, pred_contribs=True)[:, :-1]
    elif isinstance(clf, LogisticRegression):
        contribs = X_trans * clf.coef_[0]
    else:
        importances = getattr(clf, "feature_importances_", np.ones(X_trans.shape[1]))
        centered = X_trans - np.nanmean(X_trans, axis=0, keepdims=True)
        contribs = centered * importances

    # Aggregate one-hot dummies back to base feature names
    base_map: dict[str, list[int]] = {}
    for idx, tname in enumerate(trans_names):
        bname = _base_feature_name(tname, cols)
        base_map.setdefault(bname, []).append(idx)

    base_names = list(base_map.keys())
    aggregated = np.column_stack([contribs[:, base_map[b]].sum(axis=1) for b in base_names])
    return aggregated, base_names


def explain_row(bundle: dict, row_df: pd.DataFrame, top_k: int = 3) -> list[dict]:
    """Return the top-k risk-driving features for a single customer row."""
    contribs, base_names = _feature_contributions(bundle, row_df.iloc[[0]])
    vec = contribs[0]
    order = np.argsort(np.abs(vec))[::-1][:top_k]
    drivers: list[dict] = []
    for idx in order:
        feat = base_names[idx]
        raw_val = row_df.iloc[0][feat] if feat in row_df.columns else None
        if isinstance(raw_val, (np.floating, float)):
            val = None if pd.isna(raw_val) else round(float(raw_val), 3)
        elif isinstance(raw_val, (np.integer, int)):
            val = int(raw_val)
        else:
            val = None if pd.isna(raw_val) else str(raw_val)
        c_val = float(vec[idx])
        drivers.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat.replace("_", " ").title()),
                "value": val,
                "contribution": round(c_val, 4),
                "direction": "increases_risk" if c_val >= 0 else "decreases_risk",
            }
        )
    return drivers


def compute_global_importance(bundle: dict, test_df: pd.DataFrame) -> pd.DataFrame:
    """Compute held-out permutation importance (AUC/AP) and mean |SHAP| contribution."""
    cols = bundle["features"]
    X_trans = bundle["prep"].transform(test_df[cols])
    trans_names = list(bundle["prep"].get_feature_names_out())
    y_test = test_df[Y].to_numpy(dtype=int)

    perm_auc = permutation_importance(
        bundle["model"], X_trans, y_test, scoring="roc_auc", n_repeats=10, random_state=42
    )
    perm_ap = permutation_importance(
        bundle["model"], X_trans, y_test, scoring="average_precision", n_repeats=10, random_state=42
    )

    # Map transformed column permutation importances back to base feature names
    base_map: dict[str, list[int]] = {}
    for idx, tname in enumerate(trans_names):
        base_map.setdefault(_base_feature_name(tname, cols), []).append(idx)

    contribs, base_names = _feature_contributions(bundle, test_df)
    mean_abs_contrib = np.abs(contribs).mean(axis=0)
    contrib_lookup = dict(zip(base_names, mean_abs_contrib))

    rows = []
    for base, idxs in base_map.items():
        rows.append(
            {
                "feature": base,
                "label": FEATURE_LABELS.get(base, base.replace("_", " ").title()),
                "perm_auc_mean": float(perm_auc.importances_mean[idxs].sum()),
                "perm_auc_std": float(np.sqrt((perm_auc.importances_std[idxs] ** 2).sum())),
                "perm_ap_mean": float(perm_ap.importances_mean[idxs].sum()),
                "mean_abs_contrib": float(contrib_lookup.get(base, 0.0)),
            }
        )
    imp_df = pd.DataFrame(rows).sort_values("mean_abs_contrib", ascending=False).reset_index(drop=True)
    save(imp_df, REP / "feature_importance.csv")

    top = imp_df.head(12).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].barh(top["label"], top["mean_abs_contrib"], color=NAVY)
    axes[0].set(title="Mean |SHAP / Contribution| (Test)", xlabel="Mean absolute impact")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(top["label"], top["perm_auc_mean"], xerr=top["perm_auc_std"], color=TEAL, ecolor=SLATE)
    axes[1].set(title="Permutation Importance on ROC-AUC (Test)", xlabel="AUC drop when permuted")
    axes[1].grid(axis="x", alpha=0.25)
    fig_save(fig, REP / "feature_importance.png")
    return imp_df


def compute_decile_lift(
    df: pd.DataFrame, score_col: str, model_label: str = "selected"
) -> pd.DataFrame:
    """Compute 10-decile lift, cumulative churn capture, and balance-at-risk capture."""
    work = df[[Y, "balance", score_col]].copy().sort_values(score_col, ascending=False).reset_index(drop=True)
    work["decile"] = pd.qcut(np.arange(len(work)), 10, labels=False) + 1
    total_churners = max(float(work[Y].sum()), 1.0)
    overall_rate = float(work[Y].mean())
    total_churned_bal = max(float(work.loc[work[Y] == 1, "balance"].sum()), 1.0)

    rows = []
    cum_churners = 0.0
    cum_bal = 0.0
    for decile, grp in work.groupby("decile"):
        n_rows = len(grp)
        churners = float(grp[Y].sum())
        churn_rate = churners / n_rows
        bal_risk = float(grp.loc[grp[Y] == 1, "balance"].sum())
        cum_churners += churners
        cum_bal += bal_risk
        rows.append(
            {
                "model": model_label,
                "decile": int(decile),
                "customers": int(n_rows),
                "churners": int(churners),
                "churn_rate": float(churn_rate),
                "lift": float(churn_rate / overall_rate) if overall_rate > 0 else 0.0,
                "cum_churners": int(cum_churners),
                "cum_capture_rate": float(cum_churners / total_churners),
                "decile_balance_at_risk": bal_risk,
                "cum_balance_at_risk_capture": float(cum_bal / total_churned_bal),
            }
        )
    return pd.DataFrame(rows)


def compute_calibration_report(
    y_true: np.ndarray, raw_probs: np.ndarray, cal_probs: np.ndarray, n_bins: int = 10
) -> tuple[pd.DataFrame, dict]:
    """Compute reliability bins, Brier scores, and Expected Calibration Error (ECE)."""
    y_arr = np.asarray(y_true, dtype=int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    def _bins(probs: np.ndarray, label: str) -> tuple[list[dict], float]:
        bin_rows = []
        ece = 0.0
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
            if mask.sum() == 0:
                continue
            mean_pred = float(probs[mask].mean())
            obs_rate = float(y_arr[mask].mean())
            ece += (mask.sum() / len(y_arr)) * abs(obs_rate - mean_pred)
            bin_rows.append(
                {
                    "series": label,
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": int(mask.sum()),
                    "mean_predicted": mean_pred,
                    "observed_rate": obs_rate,
                }
            )
        return bin_rows, float(ece)

    raw_rows, raw_ece = _bins(raw_probs, "raw")
    cal_rows, cal_ece = _bins(cal_probs, "platt_calibrated")
    curve_df = pd.DataFrame(raw_rows + cal_rows)
    save(curve_df, REP / "calibration_curve.csv")

    summary = {
        "raw_brier": float(brier_score_loss(y_arr, raw_probs)),
        "calibrated_brier": float(brier_score_loss(y_arr, cal_probs)),
        "raw_ece": raw_ece,
        "calibrated_ece": cal_ece,
    }
    write_json(summary, REP / "calibration_summary.json")

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.plot([0, 1], [0, 1], "--", color=SLATE, label="Perfect calibration")
    for series, color, label in [
        ("raw", CORAL, f"Raw (ECE={raw_ece:.3f}, Brier={summary['raw_brier']:.4f})"),
        ("platt_calibrated", TEAL, f"Platt Calibrated (ECE={cal_ece:.3f}, Brier={summary['calibrated_brier']:.4f})"),
    ]:
        sub = curve_df[curve_df["series"] == series]
        ax.plot(sub["mean_predicted"], sub["observed_rate"], marker="o", color=color, label=label)
    ax.set(
        title="Calibration Reliability Curve (Held-Out Test)",
        xlabel="Mean predicted probability",
        ylabel="Observed churn rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig_save(fig, REP / "calibration_curve.png")
    return curve_df, summary


def compute_fairness_audit(
    test_df: pd.DataFrame, probs: np.ndarray, thresh: float
) -> pd.DataFrame:
    """Evaluate held-out prediction parity across country, gender, and age_band."""
    work = test_df.copy()
    work["score"] = np.asarray(probs, dtype=float)
    work["flag"] = work["score"] >= thresh
    work["age_band"] = pd.cut(work["age"], [17, 29, 39, 49, 59, 69, 100]).astype(str)

    rows = []
    for dim in ["country", "gender", "age_band"]:
        for grp_name, grp in work.groupby(dim, observed=True):
            y_g = grp[Y].to_numpy(dtype=int)
            p_g = grp["score"].to_numpy(dtype=float)
            f_g = grp["flag"].to_numpy(dtype=bool)
            tn, fp, fn, tp = confusion_matrix(y_g, f_g, labels=[0, 1]).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            auc = float(roc_auc_score(y_g, p_g)) if len(np.unique(y_g)) == 2 else np.nan
            rows.append(
                {
                    "attribute": dim,
                    "group": str(grp_name),
                    "n": int(len(grp)),
                    "churn_rate": float(y_g.mean()),
                    "flag_rate": float(f_g.mean()),
                    "mean_risk": float(p_g.mean()),
                    "precision": float(precision_score(y_g, f_g, zero_division=0)),
                    "recall": float(recall_score(y_g, f_g, zero_division=0)),
                    "fpr": fpr,
                    "roc_auc": auc,
                }
            )
    audit_df = pd.DataFrame(rows)
    save(audit_df, REP / "fairness_audit.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, attr in zip(axes, ["country", "gender", "age_band"]):
        sub = audit_df[audit_df["attribute"] == attr]
        x = np.arange(len(sub))
        w = 0.27
        ax.bar(x - w, sub["churn_rate"] * 100, w, color=NAVY, label="Actual Churn %")
        ax.bar(x, sub["flag_rate"] * 100, w, color=TEAL, label="Flag Rate %")
        ax.bar(x + w, sub["recall"] * 100, w, color=CORAL, label="Recall %")
        ax.set_xticks(x, sub["group"], rotation=20, ha="right", fontsize=8)
        ax.set(title=f"Fairness Audit: {attr}", ylabel="Percent (%)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7)
    fig_save(fig, REP / "fairness_audit.png")
    return audit_df


def evaluate_models(bundles: dict, data: pd.DataFrame, winner: str) -> dict:
    """Evaluate all frozen models on held-out test and export diagnostic reports."""
    test_df = data.query("split == 'test'").copy()
    rows = []
    lift_frames = []

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for key, bundle in bundles.items():
        cal_p = score(bundle, test_df)
        rows.append({"model": key, **metrics(test_df[Y], cal_p, bundle["threshold"])})
        if key == winner or key.endswith("_static"):
            pr, re, _ = precision_recall_curve(test_df[Y], cal_p)
            lw = 2.4 if key == winner else 1.4
            ax.plot(re, pr, label=key, linewidth=lw)
            temp_df = test_df[[Y, "balance"]].assign(_score=cal_p)
            lift_frames.append(compute_decile_lift(temp_df, "_score", model_label=key))

    ax.set(xlabel="Recall", ylabel="Precision", title="Held-Out Precision–Recall Curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)
    fig_save(fig, REP / "test_pr.png")
    save(pd.DataFrame(rows), REP / "test_models.csv")

    # Lift & Cumulative Gains
    lift_df = pd.concat(lift_frames, ignore_index=True)
    save(lift_df, REP / "decile_lift.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for label, grp in lift_df.groupby("model"):
        color = TEAL if label == winner else (GOLD if "Forest" in label else (CORAL if "Logistic" in label else NAVY))
        lw = 2.4 if label == winner else 1.4
        axes[0].plot(
            np.r_[0, grp["decile"] * 10],
            np.r_[0.0, grp["cum_capture_rate"] * 100],
            marker="o",
            markersize=3.5,
            linewidth=lw,
            color=color,
            label=label,
        )
    axes[0].plot([0, 100], [0, 100], "--", color=SLATE, label="Random targeting")
    axes[0].set(
        title="Cumulative Gains Curve (Held-Out Test)",
        xlabel="% of Customers Contacted",
        ylabel="% of Churners Captured",
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5)

    win_lift = lift_df[lift_df["model"] == winner]
    bars = axes[1].bar(win_lift["decile"], win_lift["lift"], color=NAVY)
    axes[1].axhline(1.0, linestyle="--", color=CORAL, label="Random baseline (1.0×)")
    axes[1].set(
        title=f"Decile Lift — {winner}",
        xlabel="Risk Decile (1 = Highest Risk)",
        ylabel="Lift vs Random",
        xticks=range(1, 11),
    )
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    for bar in bars:
        val = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}×", ha="center", fontsize=7.5)
    fig_save(fig, REP / "lift_gains.png")

    # Winner explainability, calibration reliability, and subgroup fairness
    win_bundle = bundles[winner]
    win_raw = raw_score(win_bundle, test_df)
    win_cal = score(win_bundle, test_df)
    compute_calibration_report(test_df[Y].to_numpy(), win_raw, win_cal)
    compute_global_importance(win_bundle, test_df)
    compute_fairness_audit(test_df, win_cal, win_bundle["threshold"])

    return win_bundle
