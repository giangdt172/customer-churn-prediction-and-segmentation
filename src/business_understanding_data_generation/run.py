"""Module 1: Label-free monthly behavior simulation and realism audit.

Strict allowlist: only customer_id, active_member, products_number, balance,
and estimated_salary enter the generator. Churn, country, and gender are excluded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import (
    CFG,
    GEN,
    ID,
    MONTHLY,
    REP,
    Y,
    clv_proxy,
    margin_proxy,
    raw,
    save,
    write_json,
)

ALLOWLIST = [ID, "active_member", "products_number", "balance", "estimated_salary"]


def _numeric_array(
    df: pd.DataFrame, column: str, default: float, low: float, high: float
) -> np.ndarray:
    return (
        pd.to_numeric(df[column], errors="coerce")
        .fillna(default)
        .clip(low, high)
        .to_numpy(dtype=float)
    )


def generate(customers: pd.DataFrame, seed: int = CFG["seed"]) -> pd.DataFrame:
    """Generate 12 monthly behavioral records per customer without using churn."""
    base_df = customers[ALLOWLIST].copy()
    base_df[ID] = pd.to_numeric(base_df[ID], errors="coerce")
    base_df = (
        base_df[base_df[ID].notna() & (base_df[ID] > 0) & (base_df[ID] % 1 == 0)]
        .drop_duplicates(ID)
        .sort_values(ID)
    )

    rng = np.random.default_rng(seed)
    n = len(base_df)
    months = int(CFG["months"])

    active = _numeric_array(base_df, "active_member", 0.0, 0.0, 1.0)
    products = _numeric_array(base_df, "products_number", 1.0, 1.0, 4.0)
    balance = _numeric_array(base_df, "balance", 0.0, 0.0, 1e7)
    salary = _numeric_array(base_df, "estimated_salary", 50000.0, 0.0, 1e7)

    # Latent customer-level parameters
    engagement_base = np.clip(
        0.22 + 0.31 * active + 0.06 * products + rng.normal(0.0, 0.16, n),
        0.03,
        0.97,
    )
    digital_affinity = rng.beta(3.0, 2.0, n)
    finance = np.clip(
        0.25 + 0.20 * active + 0.15 * np.log1p(balance) / 12.0 + rng.normal(0.0, 0.17, n),
        0.02,
        1.0,
    )
    friction = rng.beta(1.5, 8.0, n)
    slope = rng.normal(0.0, CFG["trend_sd"], n)
    typical_ticket = np.exp(3.1 + 0.25 * np.log1p(salary / 10000.0) + rng.normal(0.0, 0.6, n))

    state = engagement_base.copy()
    noise = np.zeros(n)
    shock = np.zeros(n)
    prev_balance = balance.copy()

    channels = np.stack(
        [
            digital_affinity + 0.20,
            1.0 - digital_affinity + 0.15,
            0.25 * (1.0 - digital_affinity) + 0.05,
        ],
        axis=1,
    )
    channels /= channels.sum(axis=1, keepdims=True)

    customer_ids = base_df[ID].astype("int64").to_numpy()
    frames: list[pd.DataFrame] = []

    for t in range(months):
        noise = 0.45 * noise + rng.normal(0.0, CFG["noise_sd"], n)
        shock_event = rng.random(n) < CFG["shock_probability"]
        shock = 0.45 * shock + shock_event * rng.normal(0.0, CFG["shock_sd"], n)

        target_state = np.clip(engagement_base + slope * t, 0.02, 0.98)
        state = np.clip(
            CFG["persistence"] * state
            + (1.0 - CFG["persistence"]) * target_state
            + noise
            + shock,
            0.01,
            0.99,
        )
        season = 1.0 + CFG["season_amplitude"] * np.sin(2.0 * np.pi * t / months)
        finance = np.clip(
            0.85 * finance + 0.15 * state + rng.normal(0.0, 0.035, n),
            0.01,
            1.0,
        )
        friction = np.clip(
            0.80 * friction
            + 0.20 * 0.12
            + np.maximum(-shock, 0.0) * 0.30
            + rng.normal(0.0, 0.025, n),
            0.0,
            1.0,
        )

        def _neg_bin(mu: np.ndarray, dispersion: float) -> np.ndarray:
            prob = dispersion / (dispersion + np.maximum(mu, 0.001))
            return rng.negative_binomial(dispersion, prob)

        txn_count = _neg_bin((2.0 + 55.0 * state * finance) * season, 7.0)
        app_logins = _neg_bin(1.0 + 40.0 * state * digital_affinity, 9.0)
        failed_logins = rng.binomial(
            app_logins + 2,
            np.clip(0.02 + 0.18 * friction, 0.0, 0.80),
        )
        txn_value = txn_count * typical_ticket * rng.lognormal(0.0, 0.28, n)

        failed_txns = rng.binomial(txn_count, np.clip(0.006 + 0.07 * friction, 0.0, 1.0))
        complaints = rng.poisson(0.03 + 0.65 * friction + 0.08 * failed_txns)
        unresolved_complaints = rng.binomial(
            complaints,
            np.clip(0.10 + 0.45 * friction, 0.0, 0.90),
        )
        support_calls = complaints + rng.poisson(0.12 + 0.50 * friction)
        auto_debit_txns = rng.binomial(
            txn_count,
            np.clip(0.12 + 0.08 * products, 0.0, 0.65),
        )

        # Evolving channel preference; channel counts reconcile exactly to txn_count.
        channels = np.maximum(channels + rng.normal(0.0, 0.025, channels.shape), 0.01)
        channels /= channels.sum(axis=1, keepdims=True)
        mobile_txns = rng.binomial(txn_count, channels[:, 0])
        remaining = txn_count - mobile_txns
        atm_prob = np.clip(channels[:, 1] / np.maximum(1.0 - channels[:, 0], 1e-6), 0.0, 1.0)
        atm_txns = rng.binomial(remaining, atm_prob)
        branch_txns = remaining - atm_txns

        prev_balance = np.maximum(
            0.0,
            prev_balance
            + 0.28 * (balance - prev_balance)
            + rng.normal(0.0, 0.045 * np.maximum(balance, 100.0), n),
        )
        # Most recent transaction day inside each 30-day period (order statistic of uniforms).
        last_txn_day = np.where(
            txn_count > 0,
            np.ceil(30.0 * rng.random(n) ** (1.0 / np.maximum(txn_count, 1))).astype(int),
            0,
        )

        frames.append(
            pd.DataFrame(
                {
                    ID: customer_ids,
                    "month": t - months + 1,
                    "txn_count": txn_count,
                    "txn_value": np.round(txn_value, 2),
                    "app_logins": app_logins,
                    "failed_logins": failed_logins,
                    "complaints": complaints,
                    "unresolved_complaints": unresolved_complaints,
                    "support_calls": support_calls,
                    "failed_transactions": failed_txns,
                    "auto_debit_txns": auto_debit_txns,
                    "mobile_txns": mobile_txns,
                    "atm_txns": atm_txns,
                    "branch_txns": branch_txns,
                    "monthly_balance": np.round(prev_balance, 2),
                    "last_txn_day": last_txn_day,
                }
            )
        )

    return (
        pd.concat(frames, ignore_index=True)
        .sort_values([ID, "month"])
        .reset_index(drop=True)
    )


def build_realism_audit(customers: pd.DataFrame, behavior: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Check accounting identities and domain plausibility of generated panel data."""
    checks = {
        "channel_reconciliation_ok": bool(
            (behavior["mobile_txns"] + behavior["atm_txns"] + behavior["branch_txns"] == behavior["txn_count"]).all()
        ),
        "failed_txn_le_txn_ok": bool((behavior["failed_transactions"] <= behavior["txn_count"]).all()),
        "unresolved_le_complaints_le_support_ok": bool(
            (
                (behavior["unresolved_complaints"] <= behavior["complaints"])
                & (behavior["complaints"] <= behavior["support_calls"])
            ).all()
        ),
        "auto_debit_le_txn_ok": bool((behavior["auto_debit_txns"] <= behavior["txn_count"]).all()),
        "nonnegative_values_ok": bool((behavior[MONTHLY] >= 0).all().all()),
        "zero_txn_consistency_ok": bool(
            (
                behavior.loc[behavior["txn_count"] == 0, "txn_value"].eq(0).all()
                and behavior.loc[behavior["txn_count"] == 0, "last_txn_day"].eq(0).all()
                and behavior.loc[behavior["txn_count"] > 0, "last_txn_day"].gt(0).all()
            )
        ),
        "all_12_months_complete_ok": bool(
            behavior.groupby(ID)["month"].nunique().eq(CFG["months"]).all()
        ),
    }

    joined = behavior.merge(
        customers[[ID, "active_member"]],
        on=ID,
        how="left",
        validate="many_to_one",
    )
    active_summary = (
        joined.groupby("active_member")[
            ["txn_count", "app_logins", "failed_logins", "complaints", "auto_debit_txns"]
        ]
        .mean()
        .round(3)
        .to_dict(orient="index")
    )
    checks["all_passed"] = bool(all(checks.values()))
    checks["active_vs_inactive_monthly_means"] = {
        str(int(k)): {mk: float(mv) for mk, mv in v.items()}
        for k, v in active_summary.items()
    }

    audit_rows = []
    for col in MONTHLY:
        series = behavior[col]
        audit_rows.append(
            {
                "metric": col,
                "mean": float(series.mean()),
                "median": float(series.median()),
                "std": float(series.std(ddof=0)),
                "p95": float(series.quantile(0.95)),
                "max": float(series.max()),
                "zero_share": float(series.eq(0).mean()),
            }
        )
    return checks, pd.DataFrame(audit_rows)


def run() -> None:
    """Run Module 1 generation, KPI calculation, and realism audit."""
    customers = raw()
    behavior = generate(customers)
    save(behavior, GEN / "monthly_behavior.csv")

    recent_3m = behavior[behavior["month"] >= -2]
    recent_summary = recent_3m.groupby(ID).agg(
        txn_mean_3m=("txn_count", "mean"),
        rfm_monetary_3m=("txn_value", "sum"),
    )
    demo = customers[[ID, "products_number", "balance"]].merge(
        recent_summary, on=ID, how="left"
    )
    clv_values = clv_proxy(demo)

    valid_target = customers[Y].isin([0, 1])
    total_balance = float(customers["balance"].sum())
    churned_balance = float(customers.loc[customers[Y] == 1, "balance"].sum())

    out_dir = REP / "week01"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        {
            "customers": int(len(customers)),
            "monthly_rows": int(len(behavior)),
            "months": int(CFG["months"]),
            "observed_churn_rate": float(customers.loc[valid_target, Y].mean()),
            "retention_rate": float(1.0 - customers.loc[valid_target, Y].mean()),
            "total_balance": total_balance,
            "churned_balance_at_risk": churned_balance,
            "balance_at_risk_share": float(churned_balance / total_balance) if total_balance > 0 else 0.0,
            "mean_margin_proxy_units": float(margin_proxy(demo).mean()),
            "mean_clv_proxy_units": float(np.mean(clv_values)),
            "median_clv_proxy_units": float(np.median(clv_values)),
            "cost_for_100_contacts_units": float(100.0 * CFG["contact_cost"]),
            "target_excluded": True,
        },
        out_dir / "summary.json",
    )

    checks, audit_df = build_realism_audit(customers, behavior)
    write_json(checks, out_dir / "realism_checks.json")
    save(audit_df, out_dir / "realism_audit.csv")
    print(f"W1 generated {len(behavior):,} monthly observations; realism all_passed={checks['all_passed']}")


if __name__ == "__main__":
    run()
