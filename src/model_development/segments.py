"""Module 5B: Multi-algorithm customer segmentation, A/B/C/D ablation, and Risk×Persona matrix."""
from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.common import (
    ART,
    CFG,
    CORAL,
    GOLD,
    ID,
    NAVY,
    REP,
    SLATE,
    TEAL,
    Y,
    fig_save,
    risk_tier,
    save,
    write_json,
)

ORIGINAL_NUMERIC = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "products_number",
    "credit_card",
    "active_member",
    "estimated_salary",
]
ORIGINAL_CATEGORICAL = ["country", "gender"]
ORIGINAL_FEATURES = ORIGINAL_NUMERIC + ORIGINAL_CATEGORICAL

BEHAVIORAL_FEATURES = [
    "rfm_recency",
    "rfm_frequency_3m",
    "rfm_monetary_3m",
    "login_mean_3m",
    "txn_change_3m",
    "mobile_share_3m",
    "complaints_6m",
    "failed_logins_6m",
    "auto_debit_share_3m",
]
# Keep legacy 7-feature RFM list for the statistical behavioral benchmark
RFM_COLS = [
    "rfm_recency",
    "rfm_frequency_3m",
    "rfm_monetary_3m",
    "login_mean_3m",
    "txn_change_3m",
    "mobile_share_3m",
    "complaints_6m",
]
SKEWED_BEHAVIORAL = [
    "rfm_recency",
    "rfm_frequency_3m",
    "rfm_monetary_3m",
    "login_mean_3m",
    "complaints_6m",
    "failed_logins_6m",
]

PLAYBOOK: dict[str, dict] = {
    "Affluent Dormant Savers": {
        "channel": "Dedicated RM call + personalized email",
        "offer_cost": 30.0,
        "recommended_action": "Proactive relationship review, rate match, re-activation offer",
        "strategy": "High-value deposit protection via targeted human outreach.",
    },
    "Affluent Active Savers": {
        "channel": "In-app relationship banner + email",
        "offer_cost": 20.0,
        "recommended_action": "Loyalty bundle, savings renewal perks, wealth advisory prompt",
        "strategy": "Protect continuity and reward depth without unnecessary discounting.",
    },
    "Passive Multi-Product": {
        "channel": "Low-cost SMS / email campaign",
        "offer_cost": 10.0,
        "recommended_action": "Re-activation survey, auto-debit check-in, onboarding nudge",
        "strategy": "Diagnose unmet needs with cost-controlled automated outreach.",
    },
    "Engaged Digital Core": {
        "channel": "In-app nudge + push notification",
        "offer_cost": 8.0,
        "recommended_action": "Automated digital tips, cashback milestone, frictionless support",
        "strategy": "Low-cost digital reinforcement to sustain healthy engagement.",
    },
}


def _signed_log1p(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.sign(arr) * np.log1p(np.abs(arr))


def _make_group_transformer(
    numeric: list[str],
    categorical: list[str] | None = None,
    log_numeric: bool = True,
) -> ColumnTransformer:
    steps = []
    if numeric:
        num_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if log_numeric:
            num_steps.append(("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")))
        num_steps.append(("scale", StandardScaler()))
        steps.append(("numeric", Pipeline(num_steps), list(numeric)))
    if categorical:
        steps.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                list(categorical),
            )
        )
    return ColumnTransformer(steps, remainder="drop", sparse_threshold=0.0)


class BalancedFeatureSpace(BaseEstimator, TransformerMixin):
    """Group-weighted unsupervised preprocessing for clustering (never uses churn)."""

    def __init__(
        self,
        original_weight: float = 0.5,
        use_original: bool = True,
        use_behavioral: bool = True,
        behavioral_cols: list[str] | None = None,
    ):
        self.original_weight = original_weight
        self.use_original = use_original
        self.use_behavioral = use_behavioral
        self.behavioral_cols = behavioral_cols

    def fit(self, X: pd.DataFrame, y=None):
        if y is not None:
            raise ValueError("Clustering feature transformer must never receive churn labels")
        beh_cols = self.behavioral_cols or BEHAVIORAL_FEATURES
        self.beh_cols_ = list(beh_cols)
        self.original_ = None
        self.behavior_ = None
        self.orig_scale_ = 1.0
        self.beh_scale_ = 1.0

        if self.use_original:
            self.original_ = _make_group_transformer(ORIGINAL_NUMERIC, ORIGINAL_CATEGORICAL, log_numeric=True).fit(X)
            a = np.asarray(self.original_.transform(X), dtype=float)
            var_a = float(a.var(axis=0).sum())
            self.orig_scale_ = float(np.sqrt(self.original_weight / max(var_a, 1e-8)))

        if self.use_behavioral:
            self.behavior_ = _make_group_transformer(self.beh_cols_, log_numeric=True).fit(X)
            b = np.asarray(self.behavior_.transform(X), dtype=float)
            var_b = float(b.var(axis=0).sum())
            beh_weight = 1.0 - self.original_weight if self.use_original else 1.0
            self.beh_scale_ = float(np.sqrt(beh_weight / max(var_b, 1e-8)))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.use_original and self.original_ is not None:
            parts.append(np.asarray(self.original_.transform(X), dtype=float) * self.orig_scale_)
        if self.use_behavioral and self.behavior_ is not None:
            parts.append(np.asarray(self.behavior_.transform(X), dtype=float) * self.beh_scale_)
        return np.hstack(parts)


def _behavioral_log_transform(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df[cols].copy()
    for col in cols:
        if col in SKEWED_BEHAVIORAL:
            out[col] = np.log1p(np.maximum(pd.to_numeric(out[col], errors="coerce"), 0.0))
    return out


def _fit_simple_beh_prep(df: pd.DataFrame, cols: list[str]):
    transformed = _behavioral_log_transform(df, cols)
    imputer = SimpleImputer(strategy="median").fit(transformed)
    scaler = StandardScaler().fit(imputer.transform(transformed))
    return imputer, scaler


def transform(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    """Transform a dataframe into the primary actionable segmentation feature space."""
    if "actionable" in bundle:
        return bundle["actionable"]["transformer"].transform(df)
    return bundle["scaler"].transform(
        bundle["imputer"].transform(_behavioral_log_transform(df, bundle["features"]))
    )


def assign_all(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Assign actionable persona, behavioral K-Means, and Ward surrogate labels."""
    act = bundle["actionable"]
    X_act = act["transformer"].transform(df)
    act_labels = act["model"].predict(X_act)
    act_dists = np.linalg.norm(X_act - act["model"].cluster_centers_[act_labels], axis=1)
    personas = pd.Series(act_labels, index=df.index).map(act["names"])

    beh = bundle["behavioral"]
    X_beh = beh["scaler"].transform(beh["imputer"].transform(_behavioral_log_transform(df, beh["features"])))
    beh_labels = beh["model"].predict(X_beh)

    ward = bundle["ward"]
    ward_dists = cdist(X_act, ward["centroids"])
    ward_labels = np.argmin(ward_dists, axis=1)

    return pd.DataFrame(
        {
            "persona": personas.to_numpy(),
            "actionable_cluster": act_labels.astype(int),
            "actionable_distance": act_dists.astype(float),
            "behavioral_cluster": beh_labels.astype(int),
            "hierarchical_cluster": ward_labels.astype(int),
        },
        index=df.index,
    )


def assign(bundle: dict, df: pd.DataFrame) -> pd.Series:
    """Return actionable business persona name per row."""
    return assign_all(bundle, df)["persona"]


def _churn_separation(labels: np.ndarray, y_true: np.ndarray) -> float:
    """Customer-weighted between-cluster churn variance divided by total binary variance."""
    y_arr = np.asarray(y_true, dtype=float)
    overall = y_arr.mean()
    total_var = overall * (1.0 - overall)
    if total_var <= 0:
        return 0.0
    between = 0.0
    for cid in np.unique(labels):
        mask = labels == cid
        share = mask.mean()
        rate = y_arr[mask].mean()
        between += share * (rate - overall) ** 2
    return float(between / total_var)


def _name_actionable_personas(train_df: pd.DataFrame, labels: np.ndarray) -> tuple[dict[int, str], pd.DataFrame]:
    """Deterministically assign 4 unique business persona names from training centroids only."""
    profile_cols = [
        "balance",
        "age",
        "products_number",
        "active_member",
        "rfm_recency",
        "rfm_frequency_3m",
        "rfm_monetary_3m",
        "login_mean_3m",
        "mobile_share_3m",
        "complaints_6m",
        "failed_logins_6m",
        "auto_debit_share_3m",
    ]
    tmp = train_df[profile_cols].copy()
    tmp["cluster"] = labels
    profile = tmp.groupby("cluster")[profile_cols].mean()
    profile["n"] = np.bincount(labels)
    profile["share"] = profile["n"] / len(labels)

    # Compute standardized scores across the 4 cluster means (never uses churn!)
    z = (profile[profile_cols] - profile[profile_cols].mean()) / profile[profile_cols].std(ddof=0).replace(0, 1.0)

    # Assign 4 unique personas via a transparent 2×2 Balance × Engagement matrix (never uses churn!)
    names: dict[int, str] = {}
    activity_score = z["active_member"] + z["rfm_frequency_3m"] + z["login_mean_3m"]
    by_balance = sorted(profile.index, key=lambda i: (-profile.loc[i, "balance"], i))
    high_bal = by_balance[:2]
    low_bal = by_balance[2:]

    # High-balance pair: active vs dormant
    high_bal_sorted = sorted(high_bal, key=lambda i: (-activity_score.loc[i], i))
    names[int(high_bal_sorted[0])] = "Affluent Active Savers"
    names[int(high_bal_sorted[1])] = "Affluent Dormant Savers"

    # Lower-balance pair: engaged digital core vs passive multi-product
    low_bal_sorted = sorted(low_bal, key=lambda i: (-activity_score.loc[i], i))
    names[int(low_bal_sorted[0])] = "Engaged Digital Core"
    names[int(low_bal_sorted[1])] = "Passive Multi-Product"

    profile["persona"] = profile.index.map(names)
    return names, profile


def _run_behavioral_kmeans(train_df: pd.DataFrame, val_df: pd.DataFrame) -> tuple[dict, dict, pd.DataFrame]:
    cfg_cl = CFG["clustering"]
    imputer, scaler = _fit_simple_beh_prep(train_df, RFM_COLS)
    X_tr = scaler.transform(imputer.transform(_behavioral_log_transform(train_df, RFM_COLS)))
    X_va = scaler.transform(imputer.transform(_behavioral_log_transform(val_df, RFM_COLS)))

    rng = np.random.default_rng(42)
    resamples = [rng.integers(0, len(train_df), len(train_df)) for _ in range(cfg_cl["n_bootstrap"])]

    rows = []
    models = {}
    for k in range(cfg_cl["k_min"], cfg_cl["k_max"] + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_tr)
        val_lab = km.predict(X_va)
        aris = []
        for i, idx in enumerate(resamples):
            bt = train_df.iloc[idx]
            bi, bs = _fit_simple_beh_prep(bt, RFM_COLS)
            X_bt = bs.transform(bi.transform(_behavioral_log_transform(bt, RFM_COLS)))
            X_bv = bs.transform(bi.transform(_behavioral_log_transform(val_df, RFM_COLS)))
            bm = KMeans(n_clusters=k, n_init=10, random_state=100 + i).fit(X_bt)
            aris.append(adjusted_rand_score(val_lab, bm.predict(X_bv)))

        rows.append(
            {
                "k": int(k),
                "silhouette": float(silhouette_score(X_va, val_lab)),
                "davies_bouldin": float(davies_bouldin_score(X_va, val_lab)),
                "min_share": float(np.bincount(val_lab, minlength=k).min() / len(val_lab)),
                "median_ari": float(np.median(aris)),
            }
        )
        models[k] = km

    good = [r for r in rows if r["min_share"] >= cfg_cl["min_share"] and r["median_ari"] >= cfg_cl["min_ari"]]
    selected = max(good or rows, key=lambda r: r["silhouette"])
    sel_df = pd.DataFrame(rows)
    save(sel_df, REP / "cluster_selection.csv")
    beh_bundle = {
        "imputer": imputer,
        "scaler": scaler,
        "model": models[selected["k"]],
        "features": RFM_COLS,
        "k": int(selected["k"]),
    }
    return beh_bundle, {**selected, "validation_gate_passed": bool(good)}, sel_df


def _run_ward_hierarchical(
    X_tr: np.ndarray, X_va: np.ndarray, actionable_k: int
) -> tuple[dict, pd.DataFrame]:
    cfg_cl = CFG["clustering"]
    limit = min(int(cfg_cl["ward_fit_limit"]), len(X_tr))
    rng = np.random.default_rng(42)
    subset_idx = np.sort(rng.choice(len(X_tr), size=limit, replace=False))
    X_sub = X_tr[subset_idx]
    Z = linkage(X_sub, method="ward")

    rows = []
    centroids_by_k = {}
    for k in range(cfg_cl["k_min"], cfg_cl["k_max"] + 1):
        sub_labels = fcluster(Z, t=k, criterion="maxclust") - 1
        centroids = np.vstack([X_sub[sub_labels == c].mean(axis=0) for c in range(k)])
        val_labels = np.argmin(cdist(X_va, centroids), axis=1)
        rows.append(
            {
                "k": int(k),
                "silhouette": float(silhouette_score(X_va, val_labels)),
                "davies_bouldin": float(davies_bouldin_score(X_va, val_labels)),
                "min_share": float(np.bincount(val_labels, minlength=k).min() / len(val_labels)),
                "fit_subset_n": int(limit),
                "assignment_method": "ward_nearest_centroid_surrogate",
            }
        )
        centroids_by_k[k] = centroids

    hier_df = pd.DataFrame(rows)
    save(hier_df, REP / "hierarchical_selection.csv")

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    dendrogram(Z, truncate_mode="lastp", p=24, leaf_rotation=45, leaf_font_size=8, show_contracted=True, ax=ax)
    ax.set(
        title=f"Ward Hierarchical Dendrogram (Truncated, n={limit} Training Subset)",
        xlabel="Cluster size (in parentheses)",
        ylabel="Ward merge distance",
    )
    fig_save(fig, REP / "dendrogram.png")

    ward_bundle = {
        "k": int(actionable_k),
        "centroids": centroids_by_k[actionable_k],
        "fit_subset_n": int(limit),
        "assignment_method": "ward_nearest_centroid_surrogate",
    }
    return ward_bundle, hier_df


def _run_abcd_ablation(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> pd.DataFrame:
    """Compare Original (A), Behavioral (B), Combined Balanced (C), and Permutation Control (D)."""
    cfg_cl = CFG["clustering"]
    k_eval = int(cfg_cl["actionable_k"])
    ablation_rows = []

    experiments = [
        ("A_original_only", True, False, None),
        ("B_behavioral_only", False, True, None),
        ("C_combined_balanced", True, True, None),
    ]
    for exp_name, use_orig, use_beh, _ in experiments:
        trans = BalancedFeatureSpace(0.5, use_orig, use_beh, BEHAVIORAL_FEATURES).fit(train_df)
        X_tr, X_va, X_te = trans.transform(train_df), trans.transform(val_df), trans.transform(test_df)

        best_row = None
        for k in range(2, 6):
            km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_tr)
            va_lab = km.predict(X_va)
            te_lab = km.predict(X_te)
            row = {
                "experiment": exp_name,
                "k": int(k),
                "val_silhouette": float(silhouette_score(X_va, va_lab)),
                "val_davies_bouldin": float(davies_bouldin_score(X_va, va_lab)),
                "test_churn_separation": _churn_separation(te_lab, test_df[Y].to_numpy()),
                "min_share_val": float(np.bincount(va_lab, minlength=k).min() / len(va_lab)),
            }
            if best_row is None or row["val_silhouette"] > best_row["val_silhouette"]:
                best_row = row
            if k == k_eval:
                ablation_rows.append({**row, "eval_mode": f"common_k={k_eval}"})
        if best_row is not None:
            ablation_rows.append({**best_row, "eval_mode": "best_silhouette_k"})

    # Experiment D: Permutation control (shuffle behavioral rows within each split)
    perm_common = []
    perm_best = []
    for seed in cfg_cl["permutation_seeds"]:
        rng = np.random.default_rng(seed)

        def _shuffle_beh(frame: pd.DataFrame) -> pd.DataFrame:
            copy = frame.copy()
            perm_idx = rng.permutation(len(copy))
            for col in BEHAVIORAL_FEATURES:
                copy[col] = frame[col].to_numpy()[perm_idx]
            return copy

        tr_p, va_p, te_p = _shuffle_beh(train_df), _shuffle_beh(val_df), _shuffle_beh(test_df)
        trans = BalancedFeatureSpace(0.5, True, True, BEHAVIORAL_FEATURES).fit(tr_p)
        X_tr, X_va, X_te = trans.transform(tr_p), trans.transform(va_p), trans.transform(te_p)

        best_p = None
        for k in range(2, 6):
            km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_tr)
            va_lab = km.predict(X_va)
            te_lab = km.predict(X_te)
            row = {
                "experiment": "D_permutation_control",
                "k": int(k),
                "val_silhouette": float(silhouette_score(X_va, va_lab)),
                "val_davies_bouldin": float(davies_bouldin_score(X_va, va_lab)),
                "test_churn_separation": _churn_separation(te_lab, te_p[Y].to_numpy()),
                "min_share_val": float(np.bincount(va_lab, minlength=k).min() / len(va_lab)),
            }
            if best_p is None or row["val_silhouette"] > best_p["val_silhouette"]:
                best_p = row
            if k == k_eval:
                perm_common.append(row)
        if best_p is not None:
            perm_best.append(best_p)

    for rows_list, mode in [(perm_common, f"common_k={k_eval}"), (perm_best, "best_silhouette_k")]:
        ablation_rows.append(
            {
                "experiment": "D_permutation_control",
                "k": int(round(np.mean([r["k"] for r in rows_list]))),
                "val_silhouette": float(np.mean([r["val_silhouette"] for r in rows_list])),
                "val_davies_bouldin": float(np.mean([r["val_davies_bouldin"] for r in rows_list])),
                "test_churn_separation": float(np.mean([r["test_churn_separation"] for r in rows_list])),
                "min_share_val": float(np.mean([r["min_share_val"] for r in rows_list])),
                "eval_mode": mode,
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    save(ablation_df, REP / "cluster_ablation.csv")

    common_df = ablation_df[ablation_df["eval_mode"] == f"common_k={k_eval}"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].bar(common_df["experiment"], common_df["val_silhouette"], color=[NAVY, TEAL, GOLD, SLATE])
    axes[0].set(title=f"Validation Silhouette (k={k_eval}, Space-Specific)", ylabel="Silhouette")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    bars = axes[1].bar(common_df["experiment"], common_df["test_churn_separation"], color=[NAVY, TEAL, CORAL, SLATE])
    axes[1].set(
        title=f"Held-Out Churn Separation (k={k_eval})",
        ylabel="Between-cluster / total churn variance",
    )
    axes[1].tick_params(axis="x", rotation=20, labelsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    for bar in bars:
        val = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.001, f"{val:.4f}", ha="center", fontsize=7.5)
    fig_save(fig, REP / "cluster_ablation.png")
    return ablation_df


def fit_segments(data: pd.DataFrame) -> dict:
    """Fit behavioral K-Means, actionable k=4 Combined K-Means, Ward surrogate, and A/B/C/D ablation."""
    train_df = data.query("split == 'train'")
    val_df = data.query("split == 'validation'")
    test_df = data.query("split == 'test'")
    actionable_k = int(CFG["clustering"]["actionable_k"])

    beh_bundle, beh_summary, _ = _run_behavioral_kmeans(train_df, val_df)

    # Combined 50/50 balanced feature space for actionable k=4 personas & Ward surrogate
    comb_trans = BalancedFeatureSpace(0.5, True, True, BEHAVIORAL_FEATURES).fit(train_df)
    X_tr = comb_trans.transform(train_df)
    X_va = comb_trans.transform(val_df)
    X_te = comb_trans.transform(test_df)

    act_km = KMeans(n_clusters=actionable_k, n_init=15, random_state=42).fit(X_tr)
    persona_names, train_profiles = _name_actionable_personas(train_df, act_km.labels_)
    train_profiles.to_csv(REP / "training_personas.csv")

    # Save standardized persona profile heatmap
    heat_cols = [
        "balance",
        "products_number",
        "active_member",
        "rfm_frequency_3m",
        "login_mean_3m",
        "complaints_6m",
        "failed_logins_6m",
        "auto_debit_share_3m",
    ]
    z_heat = (train_profiles[heat_cols] - train_profiles[heat_cols].mean()) / (
        train_profiles[heat_cols].std(ddof=0).replace(0, 1.0)
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    im = ax.imshow(z_heat.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
    ax.set_xticks(range(len(heat_cols)), heat_cols, rotation=25, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(train_profiles)), train_profiles["persona"].tolist(), fontsize=9)
    for i in range(z_heat.shape[0]):
        for j in range(z_heat.shape[1]):
            ax.text(j, i, f"{z_heat.iloc[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=NAVY)
    fig.colorbar(im, ax=ax, label="Relative z-score vs persona means")
    ax.set_title("Actionable Personas — Training Centroid Profiles (Label-Free)", color=NAVY, fontweight="bold")
    fig_save(fig, REP / "persona_heatmap.png")

    ward_bundle, hier_df = _run_ward_hierarchical(X_tr, X_va, actionable_k)
    ablation_df = _run_abcd_ablation(train_df, val_df, test_df)

    # Reference stats for Module 7 clustering monitoring
    tr_dists = np.linalg.norm(X_tr - act_km.cluster_centers_[act_km.labels_], axis=1)
    va_labels = act_km.predict(X_va)
    te_labels = act_km.predict(X_te)
    ref_shares = (
        pd.Series(act_km.labels_).map(persona_names).value_counts(normalize=True).to_dict()
    )

    bundle = {
        "features": RFM_COLS,
        "original_features": ORIGINAL_FEATURES,
        "behavioral_features": BEHAVIORAL_FEATURES,
        "behavioral": beh_bundle,
        "actionable": {
            "transformer": comb_trans,
            "model": act_km,
            "names": persona_names,
            "k": actionable_k,
        },
        "ward": ward_bundle,
        "ref_stats": {
            "shares": {str(k): float(v) for k, v in ref_shares.items()},
            "p95_distance": float(np.quantile(tr_dists, 0.95)),
        },
        "playbook": PLAYBOOK,
    }
    joblib.dump(bundle, ART / "segmentation.joblib")

    ward_k4 = hier_df[hier_df["k"] == actionable_k].iloc[0]
    seg_summary = {
        **beh_summary,
        "actionable_k": actionable_k,
        "actionable_val_silhouette": float(silhouette_score(X_va, va_labels)),
        "actionable_test_silhouette": float(silhouette_score(X_te, te_labels)),
        "actionable_min_test_share": float(np.bincount(te_labels, minlength=actionable_k).min() / len(te_labels)),
        "ward_k4_val_silhouette": float(ward_k4["silhouette"]),
        "ward_assignment_method": ward_bundle["assignment_method"],
        "personas": list(persona_names.values()),
        "ablation_rows": int(len(ablation_df)),
    }
    write_json(seg_summary, REP / "segmentation.json")
    return bundle


def build_risk_persona_matrix(test_df: pd.DataFrame) -> pd.DataFrame:
    """Create the Risk Tier × Actionable Persona decision matrix on held-out test data."""
    work = test_df.copy()
    work["risk_tier"] = work["score"].map(risk_tier)
    total_churners = max(float(work[Y].sum()), 1.0)
    overall_churn = float(work[Y].mean())
    total_balance = max(float(work["balance"].sum()), 1.0)

    # Rich segment integration table
    seg_rows = []
    for persona, grp in work.groupby("persona", observed=True):
        bal_risk = float(grp.loc[grp[Y] == 1, "balance"].sum())
        seg_rows.append(
            {
                "persona": str(persona),
                "customers": int(len(grp)),
                "customer_share": float(len(grp) / len(work)),
                "churners": int(grp[Y].sum()),
                "churn_rate": float(grp[Y].mean()),
                "churn_lift": float(grp[Y].mean() / overall_churn) if overall_churn > 0 else 0.0,
                "churn_share": float(grp[Y].sum() / total_churners),
                "total_balance": float(grp["balance"].sum()),
                "balance_share": float(grp["balance"].sum() / total_balance),
                "balance_at_risk": bal_risk,
                "mean_risk": float(grp["score"].mean()),
                "f1_alerts": int(grp["flag"].sum()),
                "budget_contacts": int(grp["value_budget"].sum()),
            }
        )
    seg_df = pd.DataFrame(seg_rows).sort_values("churn_rate", ascending=False)
    save(seg_df, REP / "segment_integration.csv")

    # Risk Tier × Persona matrix
    tier_order = ["High", "Medium", "Low"]
    priority_map = {
        ("High", True): "P1 - Immediate",
        ("High", False): "P2 - High",
        ("Medium", True): "P2 - High",
        ("Medium", False): "P3 - Standard",
        ("Low", True): "P4 - Monitor",
        ("Low", False): "P4 - Monitor",
    }
    matrix_rows = []
    for tier in tier_order:
        for persona in sorted(work["persona"].unique()):
            grp = work[(work["risk_tier"] == tier) & (work["persona"] == persona)]
            pb = PLAYBOOK.get(str(persona), PLAYBOOK["Passive Multi-Product"])
            is_high_value = "Affluent" in str(persona)
            matrix_rows.append(
                {
                    "risk_tier": tier,
                    "persona": str(persona),
                    "customers": int(len(grp)),
                    "churners": int(grp[Y].sum()) if len(grp) else 0,
                    "churn_rate": float(grp[Y].mean()) if len(grp) else 0.0,
                    "mean_risk": float(grp["score"].mean()) if len(grp) else 0.0,
                    "balance_at_risk": float(grp.loc[grp[Y] == 1, "balance"].sum()) if len(grp) else 0.0,
                    "recommended_channel": pb["channel"],
                    "offer_cost": float(pb["offer_cost"]),
                    "recommended_action": pb["recommended_action"],
                    "priority": priority_map[(tier, is_high_value)],
                }
            )
    matrix_df = pd.DataFrame(matrix_rows)
    save(matrix_df, REP / "risk_persona_matrix.csv")

    # Heatmap of Balance-at-Risk & Customer count across Risk Tier × Persona
    piv_cnt = matrix_df.pivot(index="persona", columns="risk_tier", values="customers")[tier_order]
    piv_bal = matrix_df.pivot(index="persona", columns="risk_tier", values="balance_at_risk")[tier_order]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for ax, piv, title, fmt in [
        (axes[0], piv_cnt, "Customers: Persona × Risk Tier", "{:,.0f}"),
        (axes[1], piv_bal / 1e6, "Balance-at-Risk (M units)", "{:.2f}M"),
    ]:
        vals = piv.to_numpy(dtype=float)
        im = ax.imshow(vals, cmap="YlGnBu" if "Customers" in title else "OrRd", aspect="auto")
        ax.set_xticks(range(len(tier_order)), tier_order, fontsize=9)
        ax.set_yticks(range(len(piv.index)), piv.index.tolist(), fontsize=8.5)
        ax.set_title(title, color=NAVY, fontweight="bold", fontsize=10)
        vmax = max(vals.max(), 1e-6)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                color = "white" if vals[i, j] > 0.55 * vmax else NAVY
                ax.text(j, i, fmt.format(vals[i, j]), ha="center", va="center", fontsize=8.5, color=color)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig_save(fig, REP / "risk_persona_matrix.png")
    return matrix_df
