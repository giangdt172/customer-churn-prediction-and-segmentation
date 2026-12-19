"""Behavioral temporal aggregations and deterministic static banking ratios."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import CFG, ID

STATIC_DOMAIN = [
    "balance_to_salary_ratio",
    "balance_per_product",
    "is_zero_balance_static",
    "tenure_to_age_ratio",
    "is_high_product_count",
]


def add_static_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add pure row-wise banking ratios from original Kaggle fields.

    These transforms never read churn or population statistics, so they can
    be computed identically for training, test, and live POST /predict requests.
    """
    out = df.copy()
    balance = pd.to_numeric(out["balance"], errors="coerce")
    salary = pd.to_numeric(out["estimated_salary"], errors="coerce")
    products = pd.to_numeric(out["products_number"], errors="coerce")
    tenure = pd.to_numeric(out["tenure"], errors="coerce")
    age = pd.to_numeric(out["age"], errors="coerce")

    out["balance_to_salary_ratio"] = balance / (salary.clip(lower=0.0) + 1.0)
    out["balance_per_product"] = balance / np.maximum(products, 1.0)
    out["is_zero_balance_static"] = (balance == 0).astype(float).where(balance.notna())
    out["tenure_to_age_ratio"] = tenure / np.maximum(age, 18.0)
    out["is_high_product_count"] = (products >= 3).astype(float).where(products.notna())
    return out


def aggregate(behavior: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pre-cutoff months (-11..0) into 34 behavioral/RFM features.

    Missing histories remain missing (never silently replaced with zero).
    Any rows outside [-months+1, 0] are excluded to enforce future-invariance.
    """
    months = int(CFG["months"])
    panel = (
        behavior[behavior["month"].between(1 - months, 0)]
        .sort_values([ID, "month"])
        .copy()
    )
    if panel.duplicated([ID, "month"]).any():
        raise ValueError("Duplicate customer-month rows detected")

    ids = panel[ID].unique()
    out = pd.DataFrame(index=pd.Index(ids, name=ID))

    recent_3m = panel[panel["month"] >= -2]
    prior_3m = panel[panel["month"].between(-5, -3)]
    last_6m = panel[panel["month"] >= -5]
    final_month = panel[panel["month"].eq(0)].set_index(ID)

    for col, prefix in [
        ("txn_count", "txn"),
        ("app_logins", "login"),
        ("monthly_balance", "balance"),
    ]:
        out[f"{prefix}_mean_3m"] = recent_3m.groupby(ID)[col].mean()
        out[f"{prefix}_mean_6m"] = last_6m.groupby(ID)[col].mean()
        out[f"{prefix}_last"] = final_month[col]
        out[f"{prefix}_std_6m"] = last_6m.groupby(ID)[col].std(ddof=0)

        tmp = last_6m[[ID, "month", col]].dropna().copy()
        tmp["xy"] = tmp["month"] * tmp[col]
        tmp["xx"] = tmp["month"] ** 2
        grouped = tmp.groupby(ID).agg(
            n=("month", "size"),
            x=("month", "sum"),
            y=(col, "sum"),
            xy=("xy", "sum"),
            xx=("xx", "sum"),
        )
        denom = grouped["n"] * grouped["xx"] - grouped["x"] ** 2
        slope = (grouped["n"] * grouped["xy"] - grouped["x"] * grouped["y"]) / denom.where(denom > 0)
        out[f"{prefix}_slope_6m"] = slope.where(grouped["n"] >= 3)

        prev_mean = prior_3m.groupby(ID)[col].mean()
        out[f"{prefix}_change_3m"] = (out[f"{prefix}_mean_3m"] - prev_mean) / (prev_mean + 1.0)

    # Friction & service totals (6m window)
    for col in ["complaints", "support_calls", "failed_transactions"]:
        out[f"{col}_6m"] = last_6m.groupby(ID)[col].sum(min_count=1)

    # Enriched digital friction & recurring-habit features
    if "failed_logins" in panel.columns:
        out["failed_logins_6m"] = last_6m.groupby(ID)["failed_logins"].sum(min_count=1)
        logins_6m = last_6m.groupby(ID)["app_logins"].sum(min_count=1)
        login_attempts = logins_6m + out["failed_logins_6m"]
        out["login_failure_rate_6m"] = out["failed_logins_6m"] / login_attempts.where(login_attempts > 0)
    else:
        out["failed_logins_6m"] = np.nan
        out["login_failure_rate_6m"] = np.nan

    if "unresolved_complaints" in panel.columns:
        out["unresolved_complaints_6m"] = last_6m.groupby(ID)["unresolved_complaints"].sum(min_count=1)
        complaints_6m = out["complaints_6m"]
        ratio = out["unresolved_complaints_6m"] / complaints_6m.where(complaints_6m > 0)
        out["unresolved_complaint_ratio_6m"] = ratio.where(complaints_6m > 0, 0.0).where(complaints_6m.notna())
    else:
        out["unresolved_complaints_6m"] = np.nan
        out["unresolved_complaint_ratio_6m"] = np.nan

    txn_6m = last_6m.groupby(ID)["txn_count"].sum(min_count=1)
    txn_fail_rate = out["failed_transactions_6m"] / txn_6m.where(txn_6m > 0)
    out["txn_failure_rate_6m"] = txn_fail_rate.where(txn_6m > 0, 0.0).where(txn_6m.notna())

    # RFM features (recent 3m for F/M; full 12m censored recency)
    out["rfm_frequency_3m"] = recent_3m.groupby(ID)["txn_count"].sum(min_count=1)
    out["rfm_monetary_3m"] = recent_3m.groupby(ID)["txn_value"].sum(min_count=1)

    active_txns = panel[(panel["txn_count"] > 0) & (panel["last_txn_day"] > 0)].copy()
    active_txns["day"] = active_txns["month"] * 30 + active_txns["last_txn_day"]
    last_day = active_txns.groupby(ID)["day"].max()
    out["rfm_recency"] = 30 - last_day

    complete = panel.groupby(ID)["month"].nunique().eq(months)
    out["rfm_recency"] = out["rfm_recency"].where(
        out["rfm_recency"].notna(),
        np.where(complete.reindex(out.index, fill_value=False), months * 30 + 1, np.nan),
    )

    totals_3m = recent_3m.groupby(ID)["txn_count"].sum(min_count=1)
    for channel in ["mobile", "atm", "branch"]:
        out[f"{channel}_share_3m"] = (
            recent_3m.groupby(ID)[f"{channel}_txns"].sum(min_count=1)
            / totals_3m.where(totals_3m > 0)
        )

    if "auto_debit_txns" in panel.columns:
        out["auto_debit_share_3m"] = (
            recent_3m.groupby(ID)["auto_debit_txns"].sum(min_count=1)
            / totals_3m.where(totals_3m > 0)
        )
    else:
        out["auto_debit_share_3m"] = np.nan

    out["zero_balance"] = (
        out["balance_last"].eq(0).astype(float).where(out["balance_last"].notna())
    )

    # Do not interpret incomplete histories as zero activity.
    out.loc[~complete.reindex(out.index, fill_value=False), :] = np.nan
    return out.reset_index()
