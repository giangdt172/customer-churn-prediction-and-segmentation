"""Module 2: Training-only exploratory data analysis and Value-at-Risk insights."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import (
    ART,
    BIN,
    CAT,
    CORAL,
    GEN,
    ID,
    NAVY,
    NUM,
    REP,
    SLATE,
    TEAL,
    Y,
    fig_save,
    raw,
    save,
)
from src.feature_engineering.features import aggregate


def _compute_value_at_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Compute customer share, churn lift, and balance-at-risk share by segment."""
    overall_churn = float(df[Y].mean())
    total_churners = float(df[Y].sum())
    total_balance = float(df["balance"].sum())
    total_churned_balance = float(df.loc[df[Y] == 1, "balance"].sum())

    rows: list[dict] = []
    for var in ["country", "products_number", "age_band", "balance_band", "active_member"]:
        grouped = df.groupby(var, observed=True).agg(
            customers=(ID, "size"),
            churned=(Y, "sum"),
            churn_rate=(Y, "mean"),
            total_balance=("balance", "sum"),
            mean_balance=("balance", "mean"),
        )
        churned_bal = df[df[Y] == 1].groupby(var, observed=True)["balance"].sum()
        grouped["churned_balance"] = churned_bal.reindex(grouped.index, fill_value=0.0)
        for group_val, row in grouped.iterrows():
            rows.append(
                {
                    "variable": var,
                    "group": str(group_val),
                    "customers": int(row["customers"]),
                    "customer_share": float(row["customers"] / len(df)),
                    "churned": int(row["churned"]),
                    "churn_rate": float(row["churn_rate"]),
                    "churn_lift": float(row["churn_rate"] / overall_churn) if overall_churn > 0 else 0.0,
                    "churn_share": float(row["churned"] / total_churners) if total_churners > 0 else 0.0,
                    "total_balance": float(row["total_balance"]),
                    "balance_share": float(row["total_balance"] / total_balance) if total_balance > 0 else 0.0,
                    "mean_balance": float(row["mean_balance"]),
                    "churned_balance": float(row["churned_balance"]),
                    "balance_at_risk_share": (
                        float(row["churned_balance"] / total_churned_balance)
                        if total_churned_balance > 0
                        else 0.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def _plot_value_at_risk(var_df: pd.DataFrame, out_dir) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, variable, title in [
        (axes[0], "country", "Country: Churn Rate vs Balance-at-Risk Share"),
        (axes[1], "age_band", "Age Band: Churn Rate vs Balance-at-Risk Share"),
    ]:
        sub = var_df[var_df["variable"] == variable].copy()
        x = np.arange(len(sub))
        width = 0.36
        b1 = ax.bar(x - width / 2, sub["churn_rate"] * 100, width, color=NAVY, label="Churn Rate (%)")
        b2 = ax.bar(
            x + width / 2,
            sub["balance_at_risk_share"] * 100,
            width,
            color=CORAL,
            label="Balance-at-Risk Share (%)",
        )
        ax.set_xticks(x, sub["group"], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("Percent (%)")
        ax.set_title(title, fontsize=10.5, color=NAVY, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.8,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=SLATE,
                )
    fig_save(fig, out_dir / "value_at_risk.png")


def _compute_and_plot_interactions(df: pd.DataFrame, out_dir) -> pd.DataFrame:
    specs = [
        ("age_band", "active_member", "Age Band × Active Member"),
        ("country", "products_number", "Country × Products Number"),
        ("country", "balance_band", "Country × Balance Band"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    records: list[dict] = []

    for ax, (row_col, col_col, title) in zip(axes, specs):
        rate_pivot = df.pivot_table(
            index=row_col, columns=col_col, values=Y, aggfunc="mean", observed=True
        )
        count_pivot = df.pivot_table(
            index=row_col, columns=col_col, values=Y, aggfunc="size", observed=True
        )
        for r_idx in rate_pivot.index:
            for c_idx in rate_pivot.columns:
                rate_val = rate_pivot.loc[r_idx, c_idx]
                cnt_val = count_pivot.loc[r_idx, c_idx]
                if pd.notna(rate_val):
                    records.append(
                        {
                            "pair": title,
                            "row_dim": str(r_idx),
                            "col_dim": str(c_idx),
                            "customers": int(cnt_val),
                            "churn_rate": float(rate_val),
                        }
                    )

        vals = rate_pivot.to_numpy(dtype=float)
        im = ax.imshow(vals, vmin=0.0, vmax=1.0, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(rate_pivot.columns)), [str(c) for c in rate_pivot.columns], rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(len(rate_pivot.index)), [str(r) for r in rate_pivot.index], fontsize=8)
        ax.set_title(title, fontsize=10, color=NAVY, fontweight="bold")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if np.isfinite(vals[i, j]):
                    color = "white" if vals[i, j] > 0.55 else NAVY
                    ax.text(
                        j,
                        i,
                        f"{vals[i, j]:.0%}\n(n={int(count_pivot.iloc[i, j])})",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color=color,
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig_save(fig, out_dir / "interaction_heatmaps.png")
    return pd.DataFrame(records)


def _compute_paradox_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Quantify the 3-4 products churn spike and zero-balance distribution (non-causal)."""
    rows: list[dict] = []
    for prod, grp in df.groupby("products_number", observed=True):
        rows.append(
            {
                "analysis": "products_churn_spike",
                "country": "All",
                "segment": f"{int(prod)} product(s)",
                "customers": int(len(grp)),
                "churn_rate": float(grp[Y].mean()),
                "zero_balance_share": float(grp["balance"].eq(0).mean()),
                "mean_balance": float(grp["balance"].mean()),
            }
        )
    for (country, prod), grp in df.groupby(["country", "products_number"], observed=True):
        rows.append(
            {
                "analysis": "zero_balance_by_country_product",
                "country": str(country),
                "segment": f"{int(prod)} product(s)",
                "customers": int(len(grp)),
                "churn_rate": float(grp[Y].mean()),
                "zero_balance_share": float(grp["balance"].eq(0).mean()),
                "mean_balance": float(grp["balance"].mean()),
            }
        )
    return pd.DataFrame(rows)


def run() -> None:
    """Run training-only EDA and export tables and publication charts."""
    train_ids = pd.read_csv(ART / "splits.csv").query("split == 'train'")[ID]
    customers = raw()
    customers = customers[customers[ID].isin(train_ids)].copy()
    behavior = pd.read_csv(GEN / "monthly_behavior.csv")
    behavior = behavior[behavior[ID].isin(train_ids)].copy()
    agg_df = aggregate(behavior)
    df = customers.merge(agg_df, on=ID, how="left")

    out_dir = REP / "week02"
    out_dir.mkdir(parents=True, exist_ok=True)

    df.describe(include="all").T.to_csv(out_dir / "descriptive.csv")
    df.drop(columns=[ID]).select_dtypes("number").corr().to_csv(out_dir / "correlations.csv")

    df["age_band"] = pd.cut(df["age"], [17, 29, 39, 49, 59, 69, 100])
    df["balance_band"] = pd.cut(df["balance"], [-1, 0, 50000, 100000, 150000, np.inf])

    group_tables = []
    for col in CAT + BIN + ["age_band", "balance_band", "products_number"]:
        grouped = (
            df.groupby(col, observed=True)[Y]
            .agg(n="count", churned="sum", churn_rate="mean")
            .reset_index()
            .rename(columns={col: "group"})
        )
        grouped.insert(0, "variable", col)
        group_tables.append(grouped)
    save(pd.concat(group_tables, ignore_index=True), out_dir / "group_churn.csv")

    iqr_rows = []
    for col in NUM:
        q1, q3 = df[col].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        flagged = int(((df[col] < low) | (df[col] > high)).sum())
        iqr_rows.append({"feature": col, "lower": float(low), "upper": float(high), "flagged": flagged})
    save(pd.DataFrame(iqr_rows), out_dir / "iqr_review.csv")

    # Business Analytics deep dives
    var_df = _compute_value_at_risk(df)
    save(var_df, out_dir / "value_at_risk.csv")
    _plot_value_at_risk(var_df, out_dir)

    interactions_df = _compute_and_plot_interactions(df, out_dir)
    save(interactions_df, out_dir / "cohort_interactions.csv")

    paradox_df = _compute_paradox_analysis(df)
    save(paradox_df, out_dir / "paradox_analysis.csv")

    # Classic EDA visuals with clean palette
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[Y].value_counts().sort_index()
    bars = ax.bar(["Retained (0)", "Churned (1)"], counts.values, color=[TEAL, CORAL])
    ax.set(title="Observed Churn Labels (Training Split, n=6,000)", ylabel="Customers")
    ax.grid(axis="y", alpha=0.25)
    for bar, cnt in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 80,
            f"{cnt:,}\n({cnt / len(df):.1%})",
            ha="center",
            fontsize=8.5,
            color=NAVY,
        )
    fig_save(fig, out_dir / "churn.png")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for col, ax in zip(NUM, axes.flat):
        ax.hist(df[col].dropna(), bins=25, color=TEAL, edgecolor="white", alpha=0.9)
        ax.set_title(col, color=NAVY, fontsize=10)
        ax.grid(axis="y", alpha=0.2)
    fig_save(fig, out_dir / "distributions.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for col, ax in zip(["country", "products_number", "active_member"], axes):
        rates = df.groupby(col)[Y].mean()
        bars = ax.bar(rates.index.astype(str), rates.values * 100, color=NAVY)
        ax.set(title=col, ylabel="Observed churn rate (%)", ylim=(0, 100))
        ax.grid(axis="y", alpha=0.25)
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=8)
    fig_save(fig, out_dir / "group_churn.png")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sample_ids = behavior[ID].drop_duplicates().sample(12, random_state=42)
    for _, grp in behavior[behavior[ID].isin(sample_ids)].groupby(ID):
        ax.plot(grp["month"], grp["txn_count"], alpha=0.65)
    ax.set(
        title="Illustrative Synthetic Customer Trajectories (12 Sampled Profiles)",
        xlabel="Relative month",
        ylabel="Transactions / month",
    )
    ax.grid(alpha=0.25)
    fig_save(fig, out_dir / "trajectories.png")

    monthly_label = (
        behavior.merge(df[[ID, Y]].drop_duplicates(ID), on=ID, validate="many_to_one")
        .groupby(["month", Y])[["txn_count", "app_logins", "complaints", "failed_logins"]]
        .mean()
        .reset_index()
    )
    save(monthly_label, out_dir / "monthly_by_label.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for col, ax in zip(["txn_count", "app_logins", "complaints"], axes):
        for label, grp in monthly_label.groupby(Y):
            ax.plot(
                grp["month"],
                grp[col],
                marker="o",
                markersize=4,
                color=CORAL if label == 1 else TEAL,
                label=f"churn={label}",
            )
        ax.set(title=col, xlabel="Relative month")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig_save(fig, out_dir / "temporal_by_churn.png")

    rfm_cols = [
        "rfm_recency",
        "rfm_frequency_3m",
        "rfm_monetary_3m",
        "txn_slope_6m",
        "login_slope_6m",
        "complaints_6m",
        "failed_logins_6m",
        "auto_debit_share_3m",
    ]
    behavior_summary = (
        df.groupby(Y)[rfm_cols]
        .agg(["mean", "median"])
        .stack(level=0, future_stack=True)
        .reset_index()
    )
    save(behavior_summary, out_dir / "behavior_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for col, ax in zip(rfm_cols[:3], axes):
        ax.boxplot(
            [df.loc[df[Y].eq(y), col].dropna() for y in [0, 1]],
            tick_labels=["Retained", "Churned"],
            showfliers=False,
        )
        ax.set_title(col, color=NAVY)
        ax.grid(axis="y", alpha=0.25)
    fig_save(fig, out_dir / "rfm.png")

    corr_cols = NUM + BIN + [
        "txn_mean_3m",
        "login_mean_3m",
        "txn_slope_6m",
        "rfm_recency",
        "rfm_monetary_3m",
        "failed_logins_6m",
        "auto_debit_share_3m",
        Y,
    ]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr_cols)), corr_cols, fontsize=8)
    fig.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title("Static and Behavioral Correlations (Training Split)", color=NAVY, fontweight="bold")
    fig_save(fig, out_dir / "correlations.png")

    print(f"W2 completed training-only EDA on {len(df):,} customers (with Value-at-Risk & heatmaps)")


if __name__ == "__main__":
    run()
