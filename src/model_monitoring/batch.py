"""Run four-pillar drift and delayed-label monitoring on an incoming feature CSV."""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from src.common import ART, ID, REP, Y, read_json, save, write_json
from src.model_development.modeling import score
from src.model_monitoring.monitoring import evaluate_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate drift and optional delayed labels on a batch CSV.")
    parser.add_argument("features", help="Path to incoming feature CSV containing customer_id.")
    parser.add_argument("--labels", help="Optional separate CSV with unique customer_id and churn.")
    parser.add_argument("--output", default="reports/incoming", help="Output path prefix.")
    args = parser.parse_args()

    ref_df = pd.read_csv(ART / "monitor_reference.csv")
    new_df = pd.read_csv(args.features)
    if not new_df[ID].is_unique:
        raise ValueError("Incoming customer_id values must be unique")
    if not set(ref_df.columns) <= set(new_df.columns):
        missing = sorted(set(ref_df.columns) - set(new_df.columns))
        raise ValueError(f"Missing required monitoring columns: {missing}")
    if Y in new_df.columns:
        raise ValueError("Incoming features CSV must not contain the churn label column")

    labels = None
    if args.labels:
        lab_df = pd.read_csv(args.labels)
        if not (lab_df[ID].is_unique and lab_df[Y].isin([0, 1]).all()):
            raise ValueError("Labels CSV must have unique customer_id and binary churn values")
        joined = new_df[[ID]].merge(lab_df[[ID, Y]], on=ID, how="left", validate="one_to_one")
        if joined[Y].isna().any():
            raise ValueError("Labels CSV does not cover all incoming customer_id values")
        labels = joined[Y]

    classifier = joblib.load(ART / "classifier.joblib")
    classifier["validation_f1"] = read_json(REP / "selection.json")["validation"]["f1"]
    seg_bundle = joblib.load(ART / "segmentation.joblib")
    ref_scores = score(classifier, ref_df)

    drift_df, summary = evaluate_batch(
        ref_df,
        new_df,
        classifier,
        labels=labels,
        seg_bundle=seg_bundle,
        ref_scores=ref_scores,
        ref_cluster_stats=seg_bundle.get("ref_stats", {}),
    )
    cluster_rows = summary.pop("_cluster_rows", [])
    save(drift_df, f"{args.output}_drift.csv")
    if cluster_rows:
        save(pd.DataFrame(cluster_rows), f"{args.output}_clusters.csv")
    write_json(summary, f"{args.output}_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
