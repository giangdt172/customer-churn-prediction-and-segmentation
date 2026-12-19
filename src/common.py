"""Shared project paths, schema constants, IO utilities, and scenario proxies."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/bank_customer_churn.csv"
GEN = ROOT / "data/generated"
PROC = ROOT / "data/processed"
ART = ROOT / "artifacts"
REP = ROOT / "reports"
CFG = json.loads((ROOT / "config/project.json").read_text(encoding="utf-8"))

ID = "customer_id"
Y = "churn"
NUM = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "products_number",
    "estimated_salary",
]
BIN = ["credit_card", "active_member"]
CAT = ["country", "gender"]
STATIC = NUM + BIN + CAT
REQUIRED = [ID] + STATIC + [Y]

RANGES: dict[str, tuple[float, float]] = {
    "credit_score": (300, 850),
    "age": (18, 100),
    "tenure": (0, 10),
    "balance": (0, np.inf),
    "products_number": (1, 4),
    "estimated_salary": (0, np.inf),
}
CATEGORIES: dict[str, set[str]] = {
    "country": {"France", "Germany", "Spain"},
    "gender": {"Female", "Male"},
}

MONTHLY = [
    "txn_count",
    "txn_value",
    "app_logins",
    "failed_logins",
    "complaints",
    "unresolved_complaints",
    "support_calls",
    "failed_transactions",
    "auto_debit_txns",
    "mobile_txns",
    "atm_txns",
    "branch_txns",
    "monthly_balance",
    "last_txn_day",
]
INT_MONTHLY = [col for col in MONTHLY if col not in {"txn_value", "monthly_balance"}]

# Brand palette shared across plots and deliverables
NAVY = "#183b4b"
TEAL = "#197b80"
CORAL = "#d96b43"
GOLD = "#d49a2a"
SLATE = "#526774"
LIGHT_BG = "#f4f7f8"

for _dir in (GEN, PROC, ART, REP):
    _dir.mkdir(parents=True, exist_ok=True)


def raw() -> pd.DataFrame:
    """Load the raw Kaggle snapshot and validate required columns."""
    df = pd.read_csv(RAW)
    df.columns = df.columns.str.strip().str.lower()
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")
    return df[REQUIRED].copy()


def save(df: pd.DataFrame, path: str | Path) -> None:
    """Persist a DataFrame as CSV, ensuring parent directories exist."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)


def write_json(obj: Any, path: str | Path) -> None:
    """Write strict JSON (disallowing NaN/Infinity) with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(obj, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def read_json(path: str | Path) -> Any:
    """Read a JSON file from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stats(df: pd.DataFrame) -> dict[str, int]:
    """Summarize row count, missing cell count, and exact duplicate count."""
    return {
        "rows": int(len(df)),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def fig_save(fig, path: str | Path) -> None:
    """Save a matplotlib figure cleanly and close it to free memory."""
    import matplotlib.pyplot as plt

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=140, bbox_inches="tight")
    plt.close(fig)


def margin_proxy(df: pd.DataFrame) -> pd.Series:
    """Legacy illustrative 12-month margin proxy (never uses churn)."""
    txn_mean = (
        pd.to_numeric(df["txn_mean_3m"], errors="coerce").fillna(0.0)
        if "txn_mean_3m" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    products = pd.to_numeric(df["products_number"], errors="coerce").fillna(0.0)
    return CFG["remaining_months"] * (
        CFG["monthly_margin_proxy_base"]
        + CFG["monthly_margin_per_product"] * products
        + CFG["margin_per_transaction"] * txn_mean
    )


def clv_proxy(df: pd.DataFrame) -> np.ndarray:
    """Illustrative customer-heterogeneous annual net value proxy.

    Combines a base account value, deposit balance spread, product breadth,
    and annualized simulated transaction value. Never reads the churn label.
    """
    params = CFG["clv_proxy"]
    balance = (
        pd.to_numeric(df["balance"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    products = (
        pd.to_numeric(df["products_number"], errors="coerce")
        .fillna(1.0)
        .clip(lower=1.0)
    )
    if "rfm_monetary_3m" in df.columns:
        txn_val_3m = (
            pd.to_numeric(df["rfm_monetary_3m"], errors="coerce")
            .fillna(0.0)
            .clip(lower=0.0)
        )
    else:
        txn_val_3m = pd.Series(0.0, index=df.index)

    annual_txn_val = txn_val_3m * 4.0
    value = (
        params["base_annual_value"]
        + params["balance_rate"] * balance
        + params["product_value"] * products
        + params["txn_value_rate"] * annual_txn_val
    )
    return value.clip(
        lower=params["min_value"],
        upper=params["max_value"],
    ).to_numpy(dtype=float)


def risk_tier(probability: float) -> str:
    """Map calibrated churn probability to a business risk tier."""
    tiers = CFG["risk_tiers"]
    if probability >= tiers["high"]:
        return "High"
    if probability >= tiers["medium"]:
        return "Medium"
    return "Low"
