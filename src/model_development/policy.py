"""Business decision layer: uniform EV, heterogeneous CLV, persona costing, and budget frontier."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import (
    CFG,
    CORAL,
    GOLD,
    ID,
    NAVY,
    REP,
    TEAL,
    Y,
    clv_proxy,
    fig_save,
    save,
)
from src.model_development.modeling import score
from src.model_development.segments import PLAYBOOK


def expected(
    probs: np.ndarray, value: float = 500.0, success: float = 0.2, cost: float = 10.0
) -> np.ndarray:
    """Expected net value under uniform customer value and contact cost."""
    return np.asarray(probs, dtype=float) * value * success - cost


def capped(
    probs: np.ndarray,
    ids: np.ndarray,
    value: float = 500.0,
    success: float = 0.2,
    cost: float = 10.0,
    budget: float = 3000.0,
) -> np.ndarray:
    """Select positive-EV customers under a fixed budget (uniform cost)."""
    ev = expected(probs, value, success, cost)
    order = np.lexsort((np.asarray(ids), -ev))
    chosen = np.zeros(len(ev), dtype=bool)
    eligible = order[ev[order] > 0]
    limit = int(budget // cost) if cost > 0 else len(eligible)
    chosen[eligible[:limit]] = True
    return chosen


def expected_heterogeneous(
    probs: np.ndarray,
    values: np.ndarray,
    success: float = 0.2,
    costs: np.ndarray | float = 10.0,
) -> np.ndarray:
    """Expected net value with customer-specific CLV proxy and offer cost."""
    return np.asarray(probs, dtype=float) * np.asarray(values, dtype=float) * success - np.asarray(
        costs, dtype=float
    )


def capped_heterogeneous(
    probs: np.ndarray,
    ids: np.ndarray,
    values: np.ndarray,
    success: float = 0.2,
    costs: np.ndarray | float = 10.0,
    budget: float = 3000.0,
) -> np.ndarray:
    """Greedy knapsack selection ranking positive-EV customers by EV_i / cost_i."""
    p_arr = np.asarray(probs, dtype=float)
    id_arr = np.asarray(ids)
    v_arr = np.asarray(values, dtype=float)
    c_arr = np.broadcast_to(np.asarray(costs, dtype=float), p_arr.shape).copy()
    ev = expected_heterogeneous(p_arr, v_arr, success, c_arr)

    chosen = np.zeros(len(ev), dtype=bool)
    eligible = np.flatnonzero(ev > 0)
    if len(eligible) == 0:
        return chosen

    # If cost == 0 and ev > 0, select immediately with zero budget spent
    free_idx = eligible[c_arr[eligible] <= 0]
    chosen[free_idx] = True

    paid_idx = eligible[c_arr[eligible] > 0]
    if len(paid_idx) == 0 or budget <= 0:
        return chosen

    ratio = ev[paid_idx] / c_arr[paid_idx]
    order = paid_idx[np.lexsort((id_arr[paid_idx], -ev[paid_idx], -ratio))]

    spent = 0.0
    for idx in order:
        c = float(c_arr[idx])
        if spent + c <= budget + 1e-9:
            chosen[idx] = True
            spent += c
    return chosen


def policy_metrics(
    y_true: np.ndarray, selected: np.ndarray, value: float, q: float, cost: float
) -> dict:
    """Evaluate realized scenario economics on held-out labels (uniform assumptions)."""
    y_arr = np.asarray(y_true, dtype=int)
    mask = np.asarray(selected, dtype=bool)
    tp = int(y_arr[mask].sum())
    n_contacts = int(mask.sum())
    total_pos = int(y_arr.sum())
    campaign_cost = float(n_contacts * cost)
    benefit = float(tp * q * value)
    return {
        "contacts": n_contacts,
        "tp": tp,
        "fp": n_contacts - tp,
        "fn": total_pos - tp,
        "precision": float(tp / n_contacts) if n_contacts else 0.0,
        "recall": float(tp / total_pos) if total_pos else 0.0,
        "campaign_cost": campaign_cost,
        "expected_benefit": benefit,
        "expected_net": benefit - campaign_cost,
    }


def _heterogeneous_metrics(
    y_true: np.ndarray,
    balance: np.ndarray,
    selected: np.ndarray,
    values: np.ndarray,
    q: float,
    costs: np.ndarray,
) -> dict:
    y_arr = np.asarray(y_true, dtype=int)
    mask = np.asarray(selected, dtype=bool)
    tp_mask = mask & (y_arr == 1)
    n_contacts = int(mask.sum())
    campaign_cost = float(costs[mask].sum())
    benefit_clv = float((values[tp_mask] * q).sum())
    net_clv = benefit_clv - campaign_cost
    roi_pct = float((net_clv / campaign_cost) * 100.0) if campaign_cost > 0 else 0.0
    bal_saved = float((balance[tp_mask] * q).sum())
    return {
        "contacts": n_contacts,
        "tp": int(tp_mask.sum()),
        "precision": float(tp_mask.sum() / n_contacts) if n_contacts else 0.0,
        "recall": float(tp_mask.sum() / max(int(y_arr.sum()), 1)),
        "campaign_cost": campaign_cost,
        "expected_benefit_clv": benefit_clv,
        "expected_net_clv": net_clv,
        "roi_pct": roi_pct,
        "balance_at_risk_saved_expected": bal_saved,
    }


def evaluate(bundle: dict, test_df: pd.DataFrame) -> None:
    """Export uniform policy sensitivity, heterogeneous CLV policies, and budget frontier."""
    probs = score(bundle, test_df)
    ids = test_df[ID].to_numpy()
    y_true = test_df[Y].to_numpy(dtype=int)
    balance = test_df["balance"].to_numpy(dtype=float)

    cost = float(CFG["contact_cost"])
    value = float(CFG["customer_value"])
    budget = float(CFG["campaign_budget"])
    base_q = float(CFG["base_success"])

    # 1. Uniform policy comparison across success-rate sensitivity
    uniform_rows = []
    for q in [0.05, 0.2, 0.6]:
        policies = {
            "none": np.zeros(len(test_df), dtype=bool),
            "all_unconstrained": np.ones(len(test_df), dtype=bool),
            "f1": probs >= bundle["threshold"],
            "high_recall": probs >= bundle["recall_threshold"],
            "value_threshold": probs >= bundle["value_thresholds"][str(q)],
            "value_budget": capped(probs, ids, value, q, cost, budget),
        }
        order = np.lexsort((ids, -probs))
        risk_mask = np.zeros(len(test_df), dtype=bool)
        risk_mask[order[: int(budget // cost)]] = True
        policies["risk_budget"] = risk_mask

        for name, mask in policies.items():
            uniform_rows.append({"success": q, "policy": name, **policy_metrics(y_true, mask, value, q, cost)})
    save(pd.DataFrame(uniform_rows), REP / "policy_results.csv")

    # 2. Customer-heterogeneous CLV & persona-costed policy comparison
    clv_values = clv_proxy(test_df)
    uniform_costs = np.full(len(test_df), cost, dtype=float)
    if "persona" in test_df.columns:
        persona_costs = (
            test_df["persona"]
            .map(lambda p: PLAYBOOK.get(str(p), PLAYBOOK["Passive Multi-Product"])["offer_cost"])
            .to_numpy(dtype=float)
        )
    else:
        persona_costs = uniform_costs.copy()

    order_risk = np.lexsort((ids, -probs))
    risk_mask_base = np.zeros(len(test_df), dtype=bool)
    risk_mask_base[order_risk[: int(budget // cost)]] = True

    het_policies = [
        ("risk_budget", risk_mask_base, uniform_costs),
        ("uniform_value_budget", capped(probs, ids, value, base_q, cost, budget), uniform_costs),
        ("clv_value_budget", capped_heterogeneous(probs, ids, clv_values, base_q, uniform_costs, budget), uniform_costs),
        ("persona_playbook_budget", capped_heterogeneous(probs, ids, clv_values, base_q, persona_costs, budget), persona_costs),
    ]
    het_rows = []
    for name, mask, c_vec in het_policies:
        het_rows.append(
            {
                "policy": name,
                "budget": budget,
                "success": base_q,
                **_heterogeneous_metrics(y_true, balance, mask, clv_values, base_q, c_vec),
            }
        )
    save(pd.DataFrame(het_rows), REP / "policy_heterogeneous.csv")

    # 3. Budget Frontier curve
    frontier_rows = []
    for b_amt in CFG["budget_frontier"]:
        b_amt_f = float(b_amt)
        n_risk = int(b_amt_f // cost) if cost > 0 else len(test_df)
        r_mask = np.zeros(len(test_df), dtype=bool)
        r_mask[order_risk[:n_risk]] = True
        c_mask = capped_heterogeneous(probs, ids, clv_values, base_q, uniform_costs, b_amt_f)

        frontier_rows.append(
            {
                "budget": b_amt_f,
                "policy": "risk_budget",
                **_heterogeneous_metrics(y_true, balance, r_mask, clv_values, base_q, uniform_costs),
            }
        )
        frontier_rows.append(
            {
                "budget": b_amt_f,
                "policy": "clv_value_budget",
                **_heterogeneous_metrics(y_true, balance, c_mask, clv_values, base_q, uniform_costs),
            }
        )

    frontier_df = pd.DataFrame(frontier_rows)
    save(frontier_df, REP / "budget_frontier.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for policy, color, label in [
        ("risk_budget", NAVY, "Risk-Only Top-N"),
        ("clv_value_budget", TEAL, "CLV-Weighted Value (EV/cost)"),
    ]:
        sub = frontier_df[frontier_df["policy"] == policy]
        axes[0].plot(sub["budget"], sub["expected_net_clv"], marker="o", color=color, linewidth=2, label=label)
        roi_sub = sub[sub["campaign_cost"] > 0]
        axes[1].plot(roi_sub["budget"], roi_sub["roi_pct"], marker="o", color=color, linewidth=2, label=label)

    axes[0].axvline(budget, linestyle="--", color=CORAL, alpha=0.7, label=f"Default budget ({budget:,.0f})")
    axes[0].set(title="Budget Frontier: Expected Net CLV Value", xlabel="Campaign Budget (units)", ylabel="Expected Net Value (units)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].axvline(budget, linestyle="--", color=CORAL, alpha=0.7, label=f"Default budget ({budget:,.0f})")
    axes[1].set(title="Budget Frontier: Scenario ROI (%)", xlabel="Campaign Budget (units)", ylabel="Expected ROI (%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig_save(fig, REP / "budget_frontier.png")
