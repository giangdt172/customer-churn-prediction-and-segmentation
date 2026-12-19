"""Module 3: Data quality checks, quarantine rules, and before/after audit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import (
    BIN,
    CAT,
    CATEGORIES,
    CFG,
    GEN,
    ID,
    INT_MONTHLY,
    MONTHLY,
    NUM,
    PROC,
    RANGES,
    REP,
    Y,
    raw,
    save,
    stats,
    write_json,
)


def clean_customers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate customer snapshot, quarantine bad keys/labels, flag invalid predictors."""
    cleaned = df.copy()
    audit: list[dict] = []

    def _record(step: str, before: int, after: int, changed: int = 0) -> None:
        audit.append(
            {
                "step": step,
                "before_rows": int(before),
                "after_rows": int(after),
                "cells_flagged_or_changed": int(changed),
            }
        )

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    _record("exact duplicates", before, len(cleaned))

    for col in [ID] + NUM + BIN + [Y]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    for col in CAT:
        cleaned[col] = cleaned[col].astype("string").str.strip().str.title()

    bad_key_or_target = (
        cleaned[ID].isna()
        | cleaned[ID].le(0)
        | cleaned[ID].mod(1).ne(0)
        | ~cleaned[Y].isin([0, 1])
        | cleaned[ID].duplicated(keep=False)
    )
    quarantine = cleaned[bad_key_or_target].copy()
    before = len(cleaned)
    cleaned = cleaned[~bad_key_or_target].copy()
    _record("quarantine invalid ID/target or conflicting duplicates", before, len(cleaned))

    for col in NUM + BIN + CAT:
        if col in RANGES:
            low, high = RANGES[col]
            invalid = cleaned[col].notna() & ~cleaned[col].between(low, high)
            if col in {"credit_score", "age", "tenure", "products_number"}:
                invalid |= cleaned[col].notna() & cleaned[col].mod(1).ne(0)
        elif col in BIN:
            invalid = cleaned[col].notna() & ~cleaned[col].isin([0, 1])
        else:
            invalid = cleaned[col].notna() & ~cleaned[col].isin(CATEGORIES[col])

        cleaned.loc[invalid, col] = np.nan
        _record(f"invalid {col}", len(cleaned), len(cleaned), int(invalid.sum()))

    cleaned[ID] = cleaned[ID].astype("int64")
    cleaned[Y] = cleaned[Y].astype(int)
    return cleaned, quarantine, pd.DataFrame(audit)


def clean_behavior(
    behavior: pd.DataFrame, valid_ids: pd.Series | np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate synthetic monthly panel rows and enforce accounting identities."""
    cleaned = behavior.drop_duplicates().copy()
    for col in [ID, "month"] + MONTHLY:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )

    bad = (
        ~cleaned[ID].isin(valid_ids)
        | ~cleaned["month"].between(1 - CFG["months"], 0)
        | cleaned["month"].mod(1).ne(0)
        | cleaned.duplicated([ID, "month"], keep=False)
        | cleaned[MONTHLY].isna().any(axis=1)
    )
    bad |= cleaned[MONTHLY].lt(0).any(axis=1)
    bad |= cleaned[INT_MONTHLY].mod(1).ne(0).any(axis=1)
    bad |= (
        cleaned["mobile_txns"] + cleaned["atm_txns"] + cleaned["branch_txns"]
        != cleaned["txn_count"]
    )
    bad |= (
        (cleaned["failed_transactions"] > cleaned["txn_count"])
        | (cleaned["auto_debit_txns"] > cleaned["txn_count"])
        | (cleaned["failed_logins"] < 0)
        | (cleaned["unresolved_complaints"] > cleaned["complaints"])
        | (cleaned["complaints"] > cleaned["support_calls"])
        | (cleaned["last_txn_day"] > 30)
        | (
            (cleaned["txn_count"] == 0)
            & ((cleaned["txn_value"] != 0) | (cleaned["last_txn_day"] != 0))
        )
        | (
            (cleaned["txn_count"] > 0)
            & ((cleaned["last_txn_day"] <= 0) | (cleaned["txn_value"] <= 0))
        )
    )
    quarantine = cleaned[bad].copy()
    return cleaned[~bad].copy(), quarantine


def quality_profile(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Return column-level schema, missingness, and cardinality table."""
    return pd.DataFrame(
        {
            "table": table_name,
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "missing": df.isna().sum().values,
            "unique": df.nunique().values,
        }
    )


def run() -> None:
    """Execute Module 3 cleaning and persist audit artifacts."""
    raw_customers = raw()
    raw_behavior = pd.read_csv(GEN / "monthly_behavior.csv")

    customers_clean, customers_quarantine, audit_df = clean_customers(raw_customers)
    behavior_clean, behavior_quarantine = clean_behavior(raw_behavior, customers_clean[ID])

    out_dir = REP / "week03"
    out_dir.mkdir(parents=True, exist_ok=True)
    save(customers_clean, PROC / "customers_clean.csv")
    save(behavior_clean, PROC / "behavior_clean.csv")
    save(customers_quarantine, out_dir / "customers_quarantine.csv")
    save(behavior_quarantine, out_dir / "behavior_quarantine.csv")
    save(audit_df, out_dir / "cleaning_audit.csv")
    save(
        pd.concat(
            [
                quality_profile(raw_customers, "raw_customers"),
                quality_profile(raw_behavior, "raw_monthly"),
            ],
            ignore_index=True,
        ),
        out_dir / "quality_profile.csv",
    )

    month_counts = behavior_clean.groupby(ID)["month"].nunique()
    summary = {
        "customers_before": stats(raw_customers),
        "customers_after": stats(customers_clean),
        "behavior_before": stats(raw_behavior),
        "behavior_after": stats(behavior_clean),
        "duplicate_customer_ids_before": int(raw_customers[ID].duplicated().sum()),
        "duplicate_customer_months_before": int(
            raw_behavior.duplicated([ID, "month"]).sum()
        ),
        "customer_quarantined": int(len(customers_quarantine)),
        "behavior_quarantined": int(len(behavior_quarantine)),
        "incomplete_histories": int(
            (month_counts.reindex(customers_clean[ID], fill_value=0) != CFG["months"]).sum()
        ),
        "zero_balance_retained": int(customers_clean["balance"].eq(0).sum()),
        "predictor_missing_policy": "defer statistical imputation to training-fitted pipeline",
    }
    write_json(summary, out_dir / "before_after.json")
    print(f"W3 cleaned {len(customers_clean):,} profiles, {len(behavior_clean):,} monthly rows")


if __name__ == "__main__":
    run()
