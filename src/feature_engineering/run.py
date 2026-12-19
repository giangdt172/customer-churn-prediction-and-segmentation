"""Module 4: Feature assembly, stratified 4-way split, and train-only selection."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common import ART, BIN, CAT, CFG, ID, PROC, REP, STATIC, Y, save, write_json
from src.feature_engineering.features import (
    STATIC_DOMAIN,
    add_static_domain_features,
    aggregate,
)


def preprocessor(features: list[str]) -> ColumnTransformer:
    """Build a leakage-safe preprocessing pipeline (fit on training split only)."""
    numeric = [col for col in features if col not in CAT + BIN]
    binary = [col for col in features if col in BIN]
    categorical = [col for col in features if col in CAT]

    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if binary:
        transformers.append(
            (
                "binary",
                SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                binary,
            )
        )
    if categorical:
        transformers.append(
            (
                "category",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def select_temporal(
    train: pd.DataFrame, temporal: list[str]
) -> tuple[list[str], pd.DataFrame]:
    """Select top non-redundant temporal features using training-only MI & correlation."""
    train = train.sort_values(ID).reset_index(drop=True)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    matrix = pd.DataFrame(
        imputer.fit_transform(train[temporal]),
        columns=temporal,
        index=train.index,
    )
    mi_scores = mutual_info_classif(matrix, train[Y], random_state=CFG["seed"])
    order = sorted(zip(temporal, mi_scores), key=lambda pair: (-pair[1], pair[0]))
    abs_corr = matrix.corr().abs()

    chosen: list[str] = []
    records: list[dict] = []
    for col, score in order:
        if matrix[col].nunique() <= 1:
            decision = "constant"
        elif any(abs_corr.loc[col, kept] > CFG["correlation_cutoff"] for kept in chosen):
            decision = "redundant"
        elif len(chosen) >= CFG["max_selected_temporal"]:
            decision = "limit"
        else:
            decision = "selected"
            chosen.append(col)
        records.append(
            {
                "feature": col,
                "mutual_information": float(score),
                "decision": decision,
            }
        )
    return chosen, pd.DataFrame(records)


def run() -> None:
    """Assemble modeling table, create 60/10/15/15 split, and freeze feature sets."""
    customers = pd.read_csv(PROC / "customers_clean.csv")
    behavior = pd.read_csv(PROC / "behavior_clean.csv")
    temporal_df = aggregate(behavior)

    model_table = customers.merge(temporal_df, on=ID, how="left", validate="one_to_one")
    model_table = add_static_domain_features(model_table)
    save(model_table, PROC / "model_table.csv")

    # Stratified partition: 60% train, 10% calibration, 15% validation, 15% test
    train, rest = train_test_split(
        model_table,
        test_size=0.40,
        stratify=model_table[Y],
        random_state=CFG["split_seed"],
    )
    calibration, rest = train_test_split(
        rest,
        train_size=0.25,
        stratify=rest[Y],
        random_state=CFG["split_seed"],
    )
    validation, test = train_test_split(
        rest,
        test_size=0.50,
        stratify=rest[Y],
        random_state=CFG["split_seed"],
    )

    splits = pd.concat(
        [
            frame[[ID]].assign(split=name)
            for name, frame in [
                ("train", train),
                ("calibration", calibration),
                ("validation", validation),
                ("test", test),
            ]
        ],
        ignore_index=True,
    )
    save(splits, ART / "splits.csv")

    temporal_cols = [col for col in temporal_df.columns if col != ID]
    serialized = pd.read_csv(PROC / "model_table.csv")
    train_view = serialized[serialized[ID].isin(train[ID])]
    selected_temporal, ranking = select_temporal(train_view, temporal_cols)

    out_dir = REP / "week04"
    out_dir.mkdir(parents=True, exist_ok=True)
    save(ranking, out_dir / "feature_selection.csv")

    feature_sets = {
        "static": STATIC,
        "static_engineered": STATIC + STATIC_DOMAIN,
        "augmented": STATIC + temporal_cols,
        "selected": STATIC + selected_temporal,
    }
    write_json(feature_sets, ART / "feature_sets.json")

    split_summary = (
        splits.merge(model_table[[ID, Y]], on=ID)
        .groupby("split")[Y]
        .agg(rows="size", positives="sum", churn_rate="mean")
        .reset_index()
    )
    save(split_summary, out_dir / "split_summary.csv")

    # Preview training-fitted transformation only; estimators fit their own identical pipeline.
    preview_pipe = preprocessor(feature_sets["selected"])
    transformed = preview_pipe.fit_transform(train[feature_sets["selected"]])
    preview_df = pd.DataFrame(
        transformed,
        columns=preview_pipe.get_feature_names_out(),
    ).assign(customer_id=train[ID].to_numpy(), churn=train[Y].to_numpy())
    save(preview_df, out_dir / "train_transformed_preview.csv")

    write_json(
        {
            "static_features": len(STATIC),
            "static_domain_features": len(STATIC_DOMAIN),
            "features_total": len(temporal_cols),
            "selected_temporal": selected_temporal,
            "feature_set_sizes": {k: len(v) for k, v in feature_sets.items()},
            "training_class_ratio": float((train[Y] == 0).sum() / (train[Y] == 1).sum()),
            "imbalance_strategy": "class-weighted static and static_engineered controls, training only; no SMOTE",
        },
        out_dir / "summary.json",
    )
    print(
        f"W4 {len(temporal_cols)} temporal + {len(STATIC_DOMAIN)} static-domain features; "
        f"{len(selected_temporal)} temporal selected"
    )


if __name__ == "__main__":
    run()
